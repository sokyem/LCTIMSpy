"""Untargeted isomer discovery: run, list, inspect candidates, export reports."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..app import AppState, get_state, not_found
from ..schemas import JobOut

router = APIRouter(tags=["discovery"])

Engine = Literal["peaks", "msfragger", "maxquant", "mzidentml", "mztab"]
DenovoEngine = Literal["peaks", "casanovo"]
LocalizationMode = Literal["auto", "isoasp", "epimer", "any"]


class DiscoveryOverrides(BaseModel):
    mass_ppm: float | None = Field(None, gt=0, le=100)
    rt_min_delta: float | None = Field(None, ge=0)
    rt_min_resolution: float | None = Field(None, ge=0)
    mobility_min_rel_pct: float | None = Field(None, ge=0)
    mobility_precision_rel: float | None = Field(None, gt=0, lt=0.5)
    similarity_threshold: float | None = Field(None, ge=0, le=1)
    min_annotated_fraction: float | None = Field(None, ge=0, le=1)
    min_snr: float | None = Field(None, gt=0)
    isotope_min_cosine: float | None = Field(None, ge=0, le=1)
    localization_mode: LocalizationMode | None = None
    denovo_min_score: float | None = Field(None, ge=0, le=1)
    cid_min_rel_mobility_diff: float | None = Field(None, gt=0, lt=0.5)


class DiscoveryRunIn(BaseModel):
    dataset_id: str
    psm_path: str | None = None
    psm_engine: Engine | None = None
    denovo_path: str | None = None
    denovo_engine: DenovoEngine | None = None
    cid_dataset_id: str | None = None
    overrides: DiscoveryOverrides = DiscoveryOverrides()


class CidAttachIn(BaseModel):
    dataset_id: str
    min_rel_mobility_diff: float | None = Field(None, gt=0, lt=0.5)


class DenovoPreviewIn(BaseModel):
    path: str = Field(min_length=1)
    engine: DenovoEngine | None = None


class PsmPreviewIn(BaseModel):
    path: str = Field(min_length=1)
    engine: Engine | None = None


def _store(state: AppState):
    from ...discovery.store import DiscoveryStore

    return DiscoveryStore(state.settings.state_dir / "discovery")


@router.post("/discovery/psm-preview")
def psm_preview(body: PsmPreviewIn):
    from ...discovery.psms import read_psms

    df = read_psms(body.path, body.engine)
    runs = df["run"].fillna("").astype(str).value_counts()
    return {"engine": df.attrs.get("engine"), "total": len(df),
            "with_mobility": int(df["mobility"].notna().sum()),
            "decoys": int(df["is_decoy"].sum()),
            "runs": [{"run": r, "psms": int(n)} for r, n in runs.items()]}


@router.post("/discovery/denovo-preview")
def denovo_preview(body: DenovoPreviewIn):
    from ...discovery.denovo_import import DenovoFormatError, read_denovo

    try:
        df = read_denovo(body.path, body.engine)
    except (DenovoFormatError, OSError, ValueError) as exc:
        raise HTTPException(422, detail={"error": "bad_denovo_file", "message": str(exc)}) from exc
    return {"engine": df.attrs.get("engine"), "total": len(df),
            "with_scan": int(df["scan"].notna().sum()),
            "above_default_score": int((df["score"] >= 0.5).sum())}


def _extracted(state: AppState, dataset_id: str):
    ds = state.registry.get(dataset_id)
    if ds is None:
        raise not_found("dataset", dataset_id)
    entry = state.registry.cache_entry(ds)
    if entry is None:
        raise HTTPException(409, detail={"error": "not_extracted", "dataset_ids": [ds.id],
                                         "message": f"extract {ds.name} first"})
    return ds, entry


@router.post("/discovery/runs", response_model=JobOut, status_code=202)
def start_run(body: DiscoveryRunIn, state: AppState = Depends(get_state)):
    from ...discovery.pipeline import new_run_id

    ds, entry = _extracted(state, body.dataset_id)
    cid_key = None
    if body.cid_dataset_id:
        if body.cid_dataset_id == body.dataset_id:
            raise HTTPException(422, detail={"error": "same_dataset", "message":
                                             "the CID-TIMS run must be a different dataset"})
        cid_key = _extracted(state, body.cid_dataset_id)[1].key
    spec = {"kind": "discover", "cache_dir": str(state.cache.root), "cache_key": entry.key,
            "out_dir": str(_store(state).root / new_run_id()), "psm_path": body.psm_path,
            "psm_engine": body.psm_engine, "dataset_name": ds.name,
            "denovo_path": body.denovo_path, "denovo_engine": body.denovo_engine,
            "cid_cache_key": cid_key, "cid_dataset_id": body.cid_dataset_id,
            "overrides": body.overrides.model_dump(exclude_none=True)}
    return state.jobs.submit("discover", spec, ds.id).snapshot()


@router.post("/discovery/runs/{run_id}/cid", response_model=JobOut, status_code=202)
def attach_cid_run(run_id: str, body: CidAttachIn, state: AppState = Depends(get_state)):
    """Confirm a saved run's localisations with a CID-TIMS dataset (a background job)."""
    store = _store(state)
    meta = store.meta(run_id)
    if meta is None:
        raise not_found("discovery run", run_id)
    ds, entry = _extracted(state, body.dataset_id)
    if entry.key == meta.get("cache_key"):
        raise HTTPException(422, detail={"error": "same_dataset", "message":
                                         "the CID-TIMS run must be a different dataset"})
    overrides = {}
    if body.min_rel_mobility_diff is not None:
        overrides["cid_min_rel_mobility_diff"] = body.min_rel_mobility_diff
    spec = {"kind": "discover-cid", "cache_dir": str(state.cache.root),
            "cid_cache_key": entry.key, "cid_dataset_id": ds.id, "run_dir": str(store.path(run_id)),
            "overrides": overrides}
    return state.jobs.submit("discover-cid", spec, ds.id).snapshot()


@router.get("/discovery/runs")
def list_runs(state: AppState = Depends(get_state)):
    return _store(state).list()


def _summary(c: dict) -> dict:
    """The candidate without its MS/MS detail, plus a one-line site summary for tables."""
    out = {k: v for k, v in c.items() if k != "msms"}
    loc = (c.get("msms") or {}).get("localization")
    out["site"] = None if not loc else {
        "confidence": loc.get("confidence"), "mode": loc.get("mode"),
        "residues": loc.get("residues") or [],
        "label": (loc.get("bracket") or {}).get("label"),
        "ladder": (loc.get("ladder") or {}).get("sequence")}
    return out


@router.get("/discovery/runs/{run_id}")
def get_run(run_id: str, state: AppState = Depends(get_state)):
    store = _store(state)
    meta = store.meta(run_id)
    if meta is None:
        raise not_found("discovery run", run_id)
    return {"id": run_id, "meta": meta, "candidates": [_summary(c) for c in store.candidates(run_id)]}


@router.get("/discovery/runs/{run_id}/candidates/{candidate_id}")
def get_candidate(run_id: str, candidate_id: int, state: AppState = Depends(get_state)):
    from ...discovery.viewer import candidate_detail

    store = _store(state)
    meta = store.meta(run_id)
    c = store.candidate(run_id, candidate_id) if meta else None
    if c is None:
        raise not_found("candidate", f"{run_id}/{candidate_id}")
    from ...discovery.cid_confirm import fragment_mobilograms
    from ...discovery.viewer import species_annotations

    entry = state.cache.get(meta["cache_key"], touch=False)
    detail = candidate_detail(state.cache, entry, c) if entry is not None else None
    figure = species_annotations(state.cache, entry, c) if entry is not None else None
    cid = c.get("cid_tims") or None
    cid_key = (meta.get("cid_tims") or {}).get("cache_key")
    cid_entry = state.cache.get(cid_key, touch=False) if cid and cid_key else None
    msms = c.get("msms") or {}
    return {"candidate": _summary(c), "msms": {k: v for k, v in msms.items() if k != "mirror"},
            "detail": detail, "figure": figure,
            "cid_mobilograms": fragment_mobilograms(state.cache, cid_entry, cid)
            if cid_entry is not None else None,
            "note": None if entry is not None else
            "the dataset's extraction is no longer cached; traces cannot be shown"}


@router.get("/discovery/runs/{run_id}/report")
def report(run_id: str, format: Literal["csv", "html", "json"] = "html",
           state: AppState = Depends(get_state)):
    import json

    from ...discovery.report import to_csv, to_html

    store = _store(state)
    meta = store.meta(run_id)
    if meta is None:
        raise not_found("discovery run", run_id)
    records = store.candidates(run_id)
    name = (meta.get("dataset") or {}).get("name", run_id)
    if format == "csv":
        body, media = to_csv(records), "text/csv"
    elif format == "html":
        body, media = to_html(meta, records), "text/html"
    else:
        body, media = json.dumps({"meta": meta, "candidates": records}), "application/json"
    return Response(body, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="lctimspy_discovery_{name}.{format}"'})


@router.delete("/discovery/runs/{run_id}", status_code=204)
def delete_run(run_id: str, state: AppState = Depends(get_state)):
    if not _store(state).delete(run_id):
        raise not_found("discovery run", run_id)
