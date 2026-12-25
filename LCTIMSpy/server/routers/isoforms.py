"""Sequence -> isomers: preview the Asn/Asp family's peaks in the project's runs, then add them.

``POST /isoforms/preview`` runs in a worker (every form x charge x run is a trace read)
and writes its result to scratch; ``GET /isoforms/previews/{id}`` serves it. ``POST
/isoforms/add`` inserts the chosen peaks as groups and peak sets in one undo step and
integrates them.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ..app import AppState, get_state, not_found
from ..schemas import JobOut

router = APIRouter(tags=["isoforms"])

_ID = re.compile(r"^[0-9a-f]{12}$")


class IsoformOverrides(BaseModel):
    ppm: float | None = Field(None, gt=0, le=100)
    n_isotopes: int | None = Field(None, ge=1, le=6)
    min_snr: float | None = Field(None, gt=0)
    min_rel_area: float | None = Field(None, ge=0, le=1)
    max_peaks: int | None = Field(None, ge=1, le=12)
    rt_merge: float | None = Field(None, gt=0, le=5)
    im_merge_rel: float | None = Field(None, gt=0, lt=0.2)


class IsoformPreviewIn(BaseModel):
    text: str = Field(min_length=1, description="one sequence per line, e.g. 'VYPNGAGVK 2+ 3+'")
    charges: list[int] = Field(default=[2], min_length=1)
    include_family: bool = True
    replicate_ids: list[str] | None = Field(None, description="project replicates to search (default: all not excluded)")
    overrides: IsoformOverrides = IsoformOverrides()


class IsoformAddIn(BaseModel):
    base_rev: int
    preview_id: str
    # "<sequence index>/<group key>" -> preview peak ids to add; groups not named keep
    # the preview's defaults (``kept``). An empty list leaves the group out.
    selection: dict[str, list[str]] = {}


def _folder(state: AppState) -> Path:
    folder = Path(state.settings.scratch_dir) / "isoforms"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _load(state: AppState, preview_id: str) -> dict:
    if not _ID.match(preview_id):
        raise not_found("isoform preview", preview_id)
    path = _folder(state) / f"{preview_id}.json"
    if not path.is_file():
        raise not_found("isoform preview", preview_id)
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/isoforms/preview", response_model=JobOut, status_code=202)
def start_preview(body: IsoformPreviewIn, state: AppState = Depends(get_state)):
    """Find each sequence's family and every peak of it in the project's runs (a job)."""
    project = state.projects.require()
    reps = [r for r in project.replicates
            if (r.id in body.replicate_ids if body.replicate_ids else not r.excluded)]
    runs = []
    for r in reps:
        ds = state.registry.get(r.dataset_id)
        entry = state.registry.cache_entry(ds) if ds else None
        if entry is not None:
            runs.append([r.dataset_id, entry.key])
    if not runs:
        raise HTTPException(409, detail={"error": "no_runs", "message":
                                         "add extracted DDA-PASEF runs to the project as replicates first"})
    tag = uuid.uuid4().hex[:12]
    spec = {"kind": "isoforms", "cache_dir": str(state.cache.root), "runs": runs,
            "lines": body.text.splitlines(), "charges": sorted(set(body.charges)),
            "overrides": {**body.overrides.model_dump(exclude_none=True),
                          "include_family": body.include_family,
                          "mobility": dict(project.settings.mobility)},
            "out": str(_folder(state) / f"{tag}.json"), "preview_id": tag}
    return state.jobs.submit("isoforms", spec).snapshot()


@router.get("/isoforms/previews/{preview_id}")
def get_preview(preview_id: str, state: AppState = Depends(get_state)):
    return _load(state, preview_id)


@router.post("/isoforms/add")
def add_isoforms(body: IsoformAddIn, state: AppState = Depends(get_state)):
    """Insert the chosen peaks as isomer groups with their peak sets (one undo step), then
    integrate them."""
    from ...core.quant.isoforms import build_groups

    prev = _load(state, body.preview_id)
    project = state.projects.require()
    replicates = {r.dataset_id: r.id for r in project.replicates}
    groups, peaksets = [], {}
    for i, item in enumerate(prev["sequences"]):
        chosen = []
        for g in item["groups"]:
            pick = body.selection.get(f"{i}/{g['key']}")
            peaks = [{**p, "kept": p["kept"] if pick is None else p["id"] in pick} for p in g["peaks"]]
            chosen.append({**g, "peaks": peaks})
        new, sets, _ = build_groups(item["sequence"] or item["input"], chosen, replicates)
        groups += new
        peaksets.update(sets)
    if not groups:
        raise HTTPException(422, detail={"error": "nothing_chosen", "message": "no peak chosen to add"})
    ops = [{"op": "insert", "kind": "group", "value": g} for g in groups]
    ops += [{"op": "set_peaks", "key": k, "peaks": v} for k, v in peaksets.items()]
    out = state.projects.apply(body.base_rev, ops, f"Add sequence isoforms ({len(groups)} groups)")
    from .quant import MAX_INLINE

    keys = list(peaksets)
    integrated = state.projects.quantify(keys, pick=False)["integrated"] if len(keys) <= MAX_INLINE else 0
    return {**state.projects.status(), "ops": out["ops"],
            "group_ids": [g["id"] for g in groups], "integrated": integrated,
            "deferred": 0 if len(keys) <= MAX_INLINE else len(keys)}


# ---- site analyses: MS/MS similarity, isomer site, mass-shift site (core.quant.sites) ----------

class SitesRunIn(BaseModel):
    group_ids: list[str] | None = Field(None, description="default: every group added from a sequence")
    mode: Literal["auto", "isoasp", "epimer", "any"] = "auto"
    references: dict[str, str] = Field({}, description="group id -> reference molecule id")
    fragment_ppm: float | None = Field(None, gt=0, le=100)
    precursor_ppm: float | None = Field(None, gt=0, le=100)


@router.post("/sites/compute", response_model=JobOut, status_code=202)
def start_sites(body: SitesRunIn, state: AppState = Depends(get_state)):
    """Compare the MS/MS of each group's peaks and localise the site (a worker job)."""
    from ...core.project.model import to_dict
    from ...core.quant.sites import SiteConfig

    copy, rev = state.projects.working_copy()
    ids = body.group_ids or [g.id for g in copy.groups if g.origin]
    known = {g.id: g for g in copy.groups}
    missing = [i for i in ids if i not in known]
    if missing:
        raise not_found("group", missing[0])
    if not ids:
        raise HTTPException(422, detail={"error": "no_groups", "message":
                                         "no group to analyse: add sequences first"})
    cfgs = {}
    for gid in ids:
        ref = body.references.get(gid)
        if ref is not None and ref not in {m.id for m in known[gid].molecules}:
            raise HTTPException(422, detail={"error": "bad_reference", "message":
                                             f"{ref} is not a molecule of group {gid}"})
        cfg = SiteConfig(mode=body.mode, reference=ref).with_overrides(
            {k: v for k, v in {"fragment_ppm": body.fragment_ppm,
                               "precursor_ppm": body.precursor_ppm}.items() if v is not None})
        cfgs[gid] = asdict(cfg)
    entries = {}
    for r in copy.replicates:
        for ds_id in (r.dataset_id, r.cid_dataset_id):
            ds = state.registry.get(ds_id) if ds_id else None
            entry = state.registry.cache_entry(ds) if ds else None
            if entry is not None:
                entries[ds_id] = entry.key
    tag = uuid.uuid4().hex[:12]
    payload = _folder(state) / f"{tag}.sites.payload.json"
    payload.write_text(json.dumps({"project": to_dict(copy), "groups": cfgs, "entries": entries,
                                   "rev": rev}), encoding="utf-8")
    spec = {"kind": "sites", "cache_dir": str(state.cache.root), "payload": str(payload),
            "out": str(_folder(state) / f"{tag}.sites.json")}
    return state.jobs.submit("sites", spec).snapshot()


def finish_sites_job(projects, bus, job) -> None:
    """Merge a finished sites job into the open document (called by the job manager)."""
    from ...core.project.model import ProjectError

    payload = Path(job.spec["payload"])
    out = Path(job.spec["out"])
    try:
        if job.state != "done" or projects.project is None:
            return
        results = json.loads(out.read_text(encoding="utf-8"))["results"]
        kept = projects.merge_sites(results)
        job.result = {**(job.result or {}), "merged": kept}
    except (OSError, ValueError, KeyError, ProjectError) as exc:
        job.log_tail.append(f"merging site results failed: {exc!r}")
    finally:
        payload.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        bus.publish("job", job.snapshot())


@router.get("/sites")
def list_sites(state: AppState = Depends(get_state)):
    """Per group with a result: its state and the headline (site, confidence, similarity)."""
    project = state.projects.require()
    out = []
    for g in project.groups:
        res = state.projects.site_result(g.id)
        if res is None:
            continue
        cmp_ = [c["localization"] for c in res.get("comparisons", []) if c.get("localization")]
        out.append({"group_id": g.id, "label": g.label, "stale": res["stale"],
                    "computed": res.get("computed"), "mode": res.get("mode"),
                    "reference": res.get("reference"),
                    "sites": [{"label": (loc.get("bracket") or {}).get("label"),
                               "residues": loc.get("residues"), "confidence": loc.get("confidence")}
                              for loc in cmp_],
                    "shift_site": {mid: {"best": s.get("best"), "posterior": s.get("posterior")}
                                   for mid, s in (res.get("shift_site") or {}).items()},
                    "distinct": [p.get("distinct") for p in (res.get("similarity") or {}).get("pairs", [])]})
    return out


@router.get("/sites/{group_id}")
def get_sites(group_id: str, state: AppState = Depends(get_state)):
    project = state.projects.require()
    if not any(g.id == group_id for g in project.groups):
        raise not_found("group", group_id)
    res = state.projects.site_result(group_id)
    if res is None:
        raise not_found("site analysis of group", group_id)
    return res
