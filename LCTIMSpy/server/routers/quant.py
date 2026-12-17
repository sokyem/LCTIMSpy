"""Quantification of the open project: traces per precursor, auto-pick, integration,
results tables, statistics and export.

Trace endpoints return every replicate of one precursor in one call (the
chromatogram tiles draw them together). ``/quant/autopick`` and
``/quant/integrate`` run in this process and suit a few peak sets (after an
edit); ``/jobs/integrate`` runs the whole project in a worker and merges what
still matches the document when it finishes.
"""

from __future__ import annotations

import io
import json
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ...core.project.model import ProjectError, peakset_key
from ...core.quant import keys_for, load_peakset, precursor_table
from ...core.quant.integrate import (
    ms1_transitions,
    ms2_transitions,
    ms2_window_for,
    quant_transitions,
)
from ...core.transforms import lttb_downsample
from ..app import AppState, get_state, not_found
from ..schemas import JobOut, json_safe, records

router = APIRouter(tags=["quant"])


class Scope(BaseModel):
    """Which peak sets: all of the project's unless narrowed (ids of groups,
    molecules or precursors, and of replicates)."""
    group_ids: list[str] | None = None
    precursor_ids: list[str] | None = None
    replicate_ids: list[str] | None = None
    keys: list[str] | None = None      # explicit peak set keys (instead of the above)


class QuantRunIn(BaseModel):
    scope: Scope = Scope()
    # Only the peak sets whose results no longer match their peaks (after an edit).
    stale_only: bool = False


class IntegrateJobIn(BaseModel):
    scope: Scope = Scope()
    pick: bool = False


class TracesIn(BaseModel):
    replicate_ids: list[str] | None = None
    rt_range: tuple[float, float] | None = None
    max_points: int = Field(800, ge=50, le=20000)
    im_box: bool = False          # restrict each trace to its isomer's 1/K0 box
    # ms1: isotopes and CID-TIMS fragments; ms2: diaPASEF / prm-PASEF fragments, each
    # replicate's in the isolation window its peak is integrated in.
    level: Literal["ms1", "ms2"] = "ms1"


class MobilogramsQIn(BaseModel):
    replicate_ids: list[str] | None = None
    peak_id: str | None = None


class RtImMapQIn(BaseModel):
    replicate_id: str
    rt_range: tuple[float, float] | None = None
    im_range: tuple[float, float] | None = None
    rt_bins: int = Field(150, ge=10, le=1000)
    im_bins: int = Field(120, ge=10, le=1000)


class StatsGroupsIn(BaseModel):
    metric: Literal["normalized_area", "total_area", "apex_rt", "mean_im", "ccs"] = "normalized_area"
    control_id: str | None = None


class StatsReplicatesIn(BaseModel):
    metrics: list[str] = ["total_area", "apex_rt", "mean_im", "ccs"]
    by_condition: bool = True


class ExportResultsIn(BaseModel):
    table: Literal["precursors", "transitions", "replicates", "groups", "isomers"] = "precursors"
    format: Literal["csv", "tsv"] = "csv"
    pivot: bool = False
    metric: Literal["total_area", "normalized_area", "height", "apex_rt", "fwhm", "mean_im",
                    "apex_im", "ccs", "idotp", "ppm_error"] = "total_area"
    control_id: str | None = None      # groups: the condition to compare against


# ---- helpers ------------------------------------------------------------------------------

def _find_precursor(project, precursor_id: str):
    for g, m, p in project.precursors():
        if p.id == precursor_id:
            return g, m, p
    raise not_found("precursor", precursor_id)


def _replicates(state: AppState, project, ids):
    reps = [r for r in project.replicates if not ids or r.id in ids]
    out = []
    for r in reps:
        ds = state.registry.get(r.dataset_id)
        entry = state.registry.cache_entry(ds) if ds else None
        out.append((r, entry))
    return out


def _keys(project, scope: Scope) -> list[str]:
    if scope.keys is not None:
        return [k for k in dict.fromkeys(scope.keys) if k in project.peaksets]
    return keys_for(project, scope.group_ids, scope.precursor_ids, scope.replicate_ids)


# Peak sets integrated in the request itself; more go to a worker job (/jobs/integrate).
MAX_INLINE = 400


PIVOT_INDEX = ["group", "molecule", "isomer_label", "precursor_id", "charge", "adduct", "mz"]


def _pivot(df, metric: str):
    """One row per precursor (document order) and a column per replicate with ``metric``."""
    import pandas as pd

    if metric not in df.columns:
        raise HTTPException(422, detail=f"unknown metric {metric!r}")
    rows = []
    for _, sub in df.groupby("precursor_id", sort=False):
        row = {k: sub.iloc[0][k] for k in PIVOT_INDEX}
        row.update(zip(sub["replicate"], sub[metric]))
        rows.append(row)
    return pd.DataFrame(rows)


def _table(state: AppState):
    project = state.projects.require()
    return project, precursor_table(project, state.projects.fresh_results())


# ---- traces -------------------------------------------------------------------------------

@router.post("/quant/{precursor_id}/chromatograms")
def quant_chromatograms(precursor_id: str, body: TracesIn, state: AppState = Depends(get_state)):
    """Each transition's XIC in every replicate, with the peak set's peaks and results.

    At ``level`` ms2 each replicate's traces come from one isolation window (``window``;
    None with a ``note`` when there is none), on that window's own RT axis.
    """
    project = state.projects.require()
    g, m, p = _find_precursor(project, precursor_id)
    fresh = state.projects.fresh_results()
    transitions = ms2_transitions(p) if body.level == "ms2" else ms1_transitions(p)
    out = []
    for r, entry in _replicates(state, project, body.replicate_ids):
        key = peakset_key(g.id, p.adduct_key, r.id)
        peaks = project.peaksets.get(key, [])
        rep = {"replicate_id": r.id, "name": r.name, "condition_id": r.condition_id,
               "excluded": r.excluded, "extracted": entry is not None, "key": key,
               "peaks": [asdict(k) for k in peaks], "traces": [], "results": []}
        res = fresh.get(key)
        mine = [x for x in res["precursors"] if x["precursor_id"] == p.id] if res else []
        rep["results"] = json_safe(mine)
        if entry is not None:
            data = load_peakset(state.cache, entry, project, key)
            peak = next((k for k in peaks if k.molecule_id == m.id), None)
            box = (peak.im_start, peak.im_end) if body.im_box and peak and peak.im_start is not None else None
            pts = data
            if body.level == "ms2":
                pts = None
                if data.ms2 is None:
                    rep["note"] = "no diaPASEF / prm-PASEF extraction" if transitions else "no MS2 transitions"
                else:
                    measured = next((x["mean_im"] for x in mine if peak and x["peak_id"] == peak.id), None)
                    w = ms2_window_for(data, p, peak, measured)
                    if w is None:
                        rep["note"] = "no isolation window covers this precursor"
                    else:
                        pts = data.ms2.window(w)
                        rep["window"] = data.ms2.info(w)
            if pts is not None:
                rt = pts.rt_axis
                keep = np.ones(len(rt), dtype=bool)
                if body.rt_range:
                    keep = (rt >= body.rt_range[0]) & (rt <= body.rt_range[1])
                for t in transitions:
                    x, y = lttb_downsample(rt[keep], pts.xic(t.mz, box)[keep], body.max_points)
                    rep["traces"].append({"transition_id": t.id, "label": t.label, "slot": t.slot,
                                          "kind": t.kind, "level": t.level, "mz": t.mz,
                                          "quantitative": t.quantitative,
                                          "rt": x.tolist(), "intensity": y.tolist()})
        out.append(rep)
    return {"precursor_id": p.id, "molecule_id": m.id, "group_id": g.id, "mz": p.mz,
            "charge": p.charge, "level": body.level, "replicates": out}


@router.post("/quant/{precursor_id}/mobilograms")
def quant_mobilograms(precursor_id: str, body: MobilogramsQIn, state: AppState = Depends(get_state)):
    """The summed mobilogram inside each peak's RT bounds (not clipped to its 1/K0 box,
    so the box can be drawn over it)."""
    project = state.projects.require()
    g, m, p = _find_precursor(project, precursor_id)
    mzs = [t.mz for t in quant_transitions(p)]
    out = []
    for r, entry in _replicates(state, project, body.replicate_ids):
        if entry is None:
            continue
        key = peakset_key(g.id, p.adduct_key, r.id)
        data = None
        for k in project.peaksets.get(key, []):
            if body.peak_id and k.id != body.peak_id:
                continue
            data = data or load_peakset(state.cache, entry, project, key)
            x, y = data.mobilogram(mzs, (k.rt_start, k.rt_end))
            out.append({"replicate_id": r.id, "peak_id": k.id, "molecule_id": k.molecule_id,
                        "im_box": [k.im_start, k.im_end] if k.im_start is not None else None,
                        "mobility": x.tolist(), "intensity": y.tolist()})
    return {"precursor_id": p.id, "series": out}


@router.post("/quant/{precursor_id}/rt-im-map")
def quant_rt_im_map(precursor_id: str, body: RtImMapQIn, state: AppState = Depends(get_state)):
    """RT x 1/K0 intensity of the precursor's summed transitions in one replicate."""
    project = state.projects.require()
    g, m, p = _find_precursor(project, precursor_id)
    rep, entry = next(((r, e) for r, e in _replicates(state, project, [body.replicate_id])), (None, None))
    if rep is None:
        raise not_found("replicate", body.replicate_id)
    if entry is None:
        raise HTTPException(409, detail={"error": "not_extracted", "message": "extract this replicate first"})
    key = peakset_key(g.id, p.adduct_key, rep.id)
    peaks = project.peaksets.get(key, [])
    data = load_peakset(state.cache, entry, project, key)
    pts = data.points([t.mz for t in quant_transitions(p)])
    pts = pts[np.isfinite(pts["mobility"])]
    if body.rt_range:
        rt_range = body.rt_range
    elif peaks:
        lo, hi = min(k.rt_start for k in peaks), max(k.rt_end for k in peaks)
        pad = max(hi - lo, 0.2) * 0.5
        rt_range = (lo - pad, hi + pad)
    else:
        rt_range = (float(data.rt_axis.min()), float(data.rt_axis.max())) if len(data.rt_axis) else (0.0, 1.0)
    pts = pts[(pts["retention_time"] >= rt_range[0]) & (pts["retention_time"] <= rt_range[1])]
    if body.im_range:
        im_range = body.im_range
    elif len(pts):
        im_range = (float(pts["mobility"].min()), float(pts["mobility"].max()))
    else:
        im_range = (0.6, 1.6)
    if im_range[1] <= im_range[0]:
        im_range = (im_range[0] - 0.01, im_range[1] + 0.01)
    z, rt_edges, im_edges = np.histogram2d(pts["retention_time"], pts["mobility"],
                                           bins=[body.rt_bins, body.im_bins],
                                           range=[rt_range, im_range], weights=pts["intensity"])
    return {"precursor_id": p.id, "replicate_id": rep.id,
            "rt": ((rt_edges[:-1] + rt_edges[1:]) / 2).tolist(),
            "mobility": ((im_edges[:-1] + im_edges[1:]) / 2).tolist(),
            "z": z.T.tolist(), "peaks": [asdict(k) for k in peaks]}


@router.post("/quant/{precursor_id}/isotopes")
def quant_isotopes(precursor_id: str, body: MobilogramsQIn, state: AppState = Depends(get_state)):
    """Measured isotope areas per replicate (from current results) and the expected pattern."""
    from ...core.project.model import expected_isotopes

    project = state.projects.require()
    g, m, p = _find_precursor(project, precursor_id)
    iso = sorted((t for t in p.transitions if t.kind == "isotope"), key=lambda t: t.isotope or 0)
    n = (max((t.isotope or 0) for t in iso) + 1) if iso else 1
    expected = [float(v) for v in expected_isotopes(m, p, n)]
    fresh = state.projects.fresh_results()
    out = []
    for r in project.replicates:
        if body.replicate_ids and r.id not in body.replicate_ids:
            continue
        res = fresh.get(peakset_key(g.id, p.adduct_key, r.id))
        if not res:
            continue
        for pr in res["precursors"]:
            if pr["precursor_id"] != p.id:
                continue
            areas = {x["transition_id"]: json_safe(x["area"]) for x in res["transitions"] if x["peak_id"] == pr["peak_id"]}
            out.append({"replicate_id": r.id, "peak_id": pr["peak_id"], "idotp": json_safe(pr["idotp"]),
                        "observed": [{"isotope": t.isotope, "transition_id": t.id, "area": areas.get(t.id)}
                                     for t in iso]})
    return {"precursor_id": p.id, "labels": [t.label for t in iso], "expected": expected[:len(iso)],
            "replicates": out}


# ---- picking and integration -----------------------------------------------------------------

@router.post("/quant/autopick")
def quant_autopick(body: QuantRunIn, state: AppState = Depends(get_state)):
    """Pick peaks (manual ones are kept) and integrate, in this process: one undo step."""
    project = state.projects.require()
    return state.projects.quantify(_keys(project, body.scope), pick=True)


@router.post("/quant/integrate")
def quant_integrate(body: QuantRunIn, state: AppState = Depends(get_state)):
    """Integrate the current peaks of a few peak sets in this process.

    With ``stale_only`` only those whose results are missing or out of date
    (the client sends the peak sets an edit, undo or redo touched).
    """
    project = state.projects.require()
    keys = _keys(project, body.scope)
    if body.stale_only:
        keys = state.projects.stale_keys(keys)
    if len(keys) > MAX_INLINE:
        return {"rev": state.projects.rev, "picked": 0, "integrated": 0, "skipped": [],
                "ops": [], "deferred": len(keys)}
    if not keys:
        return {"rev": state.projects.rev, "picked": 0, "integrated": 0, "skipped": [], "ops": []}
    return state.projects.quantify(keys, pick=False)


@router.post("/jobs/integrate", response_model=JobOut, status_code=202)
def start_integrate(body: IntegrateJobIn, state: AppState = Depends(get_state)):
    """Auto-pick and/or integrate in a worker; results merge when it finishes."""
    from ...core.project.model import to_dict

    copy, rev = state.projects.working_copy()
    keys = _keys(copy, body.scope)
    entries = {}
    for r, entry in _replicates(state, copy, None):
        if entry is not None:
            entries[r.dataset_id] = entry.key
    folder = Path(state.settings.scratch_dir) / "integrate"
    folder.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:10]
    payload = folder / f"{tag}.payload.json"
    payload.write_text(json.dumps({"project": to_dict(copy), "keys": keys, "entries": entries,
                                   "pick": body.pick, "rev": rev}), encoding="utf-8")
    spec = {"kind": "integrate", "cache_dir": str(state.cache.root), "payload": str(payload),
            "out": str(folder / f"{tag}.result.json")}
    return state.jobs.submit("integrate", spec).snapshot()


def finish_integrate_job(projects, bus, job) -> None:
    """Merge a finished integrate job into the open document (called by the job manager)."""
    payload = Path(job.spec["payload"])
    out = Path(job.spec["out"])
    try:
        if job.state != "done" or projects.project is None:
            return
        sent = json.loads(payload.read_text(encoding="utf-8"))
        run = json.loads(out.read_text(encoding="utf-8"))
        base = {k: sent["project"]["peaksets"].get(k) for k in run["picked"]}
        applied = projects.apply_picked(run["picked"], base) if run["picked"] else None
        kept = projects.merge_results(run["results"])
        job.result = {**(job.result or {}), "merged": kept,
                      "applied_rev": applied["rev"] if applied else None}
    except (OSError, ValueError, ProjectError) as exc:
        job.log_tail.append(f"merging results failed: {exc!r}")
    finally:
        payload.unlink(missing_ok=True)
        out.unlink(missing_ok=True)
        bus.publish("job", job.snapshot())


# ---- results, statistics, export -----------------------------------------------------------

@router.get("/results/precursors")
def results_precursors(pivot: bool = False, metric: str = "total_area",
                       state: AppState = Depends(get_state)):
    """One row per (precursor, replicate); with ``pivot``, one row per precursor and a
    column per replicate holding ``metric``."""
    project, df = _table(state)
    if not pivot:
        return {"rows": records(df)}
    return {"replicates": [r.name for r in project.replicates], "rows": records(_pivot(df, metric))}


@router.get("/results/transitions")
def results_transitions(state: AppState = Depends(get_state)):
    from ...core.quant import transition_table

    project = state.projects.require()
    return {"rows": records(transition_table(project, state.projects.fresh_results()))}


@router.post("/stats/replicates")
def stats_replicates(body: StatsReplicatesIn, state: AppState = Depends(get_state)):
    from ...core.quant import replicate_summary

    _, df = _table(state)
    return {"rows": records(replicate_summary(df, tuple(body.metrics), body.by_condition))}


@router.post("/stats/groups")
def stats_groups(body: StatsGroupsIn, state: AppState = Depends(get_state)):
    from ...core.quant import group_comparison

    project, df = _table(state)
    return {"rows": records(group_comparison(df, project, body.metric, body.control_id))}


@router.post("/stats/isomers")
def stats_isomers(state: AppState = Depends(get_state)):
    from ...core.quant import isomer_comparison

    _, df = _table(state)
    return {"rows": records(isomer_comparison(df))}


@router.post("/results/export")
def results_export(body: ExportResultsIn, state: AppState = Depends(get_state)):
    from ...core.quant import (
        group_comparison,
        isomer_comparison,
        replicate_summary,
        transition_table,
    )

    project, df = _table(state)
    if body.table == "precursors":
        table = _pivot(df, body.metric) if body.pivot else df
    elif body.table == "transitions":
        table = transition_table(project, state.projects.fresh_results())
    elif body.table == "replicates":
        table = replicate_summary(df)
    elif body.table == "groups":
        table = group_comparison(df, project, body.metric, body.control_id)
    else:
        table = isomer_comparison(df)
    buf = io.StringIO()
    table.to_csv(buf, index=False, sep="," if body.format == "csv" else "\t")
    name = f"lctimspy_{project.name}_{body.table}.{body.format}".replace(" ", "_")
    media = "text/csv" if body.format == "csv" else "text/tab-separated-values"
    return Response(buf.getvalue(), media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
