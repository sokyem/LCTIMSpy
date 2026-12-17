"""Peptide targets, signals, mobility differences, statistics, and export.

Everything here reads the cache, so it works without the SDK. Endpoints are
plain ``def``: FastAPI runs them in its thread pool, keeping the event loop (and
the SSE stream) responsive during a query.
"""

from __future__ import annotations

import io
import json
import threading
from collections import OrderedDict

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from pydantic import ValidationError

from ...core.chrom import chromatograms, find_rt_peaks, summed_chromatogram, target_windows
from ...core.config import RtWindow
from ...core.fragments import calculate_precursor_mz, target_list
from ...core.mobil import mobilograms
from ...core.mobility_diff import mobility_difference
from ...core.smoothing import smooth
from ...core.spectra import mobility_bins_for, mz_mobility_map, spectrum
from ...core.stats import compare_targets
from ...core.transforms import lttb_downsample
from ..app import AppState, get_state, not_found
from ..schemas import (
    ChromatogramsIn,
    ChromatogramsOut,
    CompareIn,
    CompareOut,
    ExportIn,
    FragmentsIn,
    FragmentsOut,
    MobilityDiffIn,
    MobilityDiffOut,
    MobilogramsIn,
    MobilogramsOut,
    MzMobilityMapIn,
    MzMobilityMapsOut,
    PeaksIn,
    PeaksOut,
    RtMobilityMapIn,
    RtMobilityMapOut,
    SpectraOut,
    SpectrumIn,
    records,
)

router = APIRouter(tags=["analysis"])


def _entries(state: AppState, dataset_ids: list[str]) -> dict:
    """dataset_id -> CacheEntry; 404 for unknown ids, 409 if any is not extracted."""
    entries, missing = {}, []
    for ds_id in dict.fromkeys(dataset_ids):
        ds = state.registry.get(ds_id)
        if ds is None:
            raise not_found("dataset", ds_id)
        entry = state.registry.cache_entry(ds)
        if entry is None:
            missing.append(ds_id)
        else:
            entries[ds_id] = entry
    if missing:
        raise HTTPException(409, detail={"error": "not_extracted", "dataset_ids": missing,
                                         "message": "extract these datasets first"})
    return entries


def _names(state: AppState, ids) -> dict[str, str]:
    return {i: state.registry.get(i).name for i in ids}


@router.post("/peptides/fragments", response_model=FragmentsOut)
def fragments(body: FragmentsIn):
    try:
        targets = target_list(body.peptide, tuple(body.charges), body.ions)
        precursors = calculate_precursor_mz(body.peptide, tuple(body.charges))
    except Exception as exc:          # pyteomics raises PyteomicsError for bad residues
        raise HTTPException(422, detail=f"cannot compute fragments for {body.peptide!r}: {exc}")
    return {"targets": [{"label": label, "mz": mz} for label, mz in targets],
            "precursors": precursors}


def _chromatograms(state: AppState, body: ChromatogramsIn):
    entries = _entries(state, body.dataset_ids)
    mzs = [t.mz for t in body.targets]
    labels = [t.label for t in body.targets]
    out = []
    for ds_id, entry in entries.items():
        for s in chromatograms(state.cache, entry, mzs, body.tolerance.core(), labels):
            x, y = s.retention_time, s.intensity
            sm = body.smoothing
            if sm.method != "none":
                y = smooth(y, sm.method, sm.points, sm.sigma)
            if body.max_points:
                x, y = lttb_downsample(x, y, body.max_points)
            out.append({"dataset_id": ds_id, "target_mz": s.target_mz, "label": s.label,
                        "x": x.tolist(), "y": y.tolist()})
    return out


@router.post("/signals/chromatograms", response_model=ChromatogramsOut)
def signal_chromatograms(body: ChromatogramsIn, state: AppState = Depends(get_state)):
    return {"series": _chromatograms(state, body)}


@router.post("/chromatograms/peaks", response_model=PeaksOut)
def chromatogram_peaks(body: PeaksIn, state: AppState = Depends(get_state)):
    entry = _entries(state, [body.dataset_id])[body.dataset_id]
    series = chromatograms(state.cache, entry, [t.mz for t in body.targets], body.tolerance.core())
    peaks = find_rt_peaks(summed_chromatogram(series), n=body.n)
    return {"peaks": [p.__dict__ for p in peaks]}


@router.post("/signals/rt-mobility-map", response_model=RtMobilityMapOut)
def signal_rt_mobility_map(body: RtMobilityMapIn, state: AppState = Depends(get_state)):
    """Summed target intensity binned on retention time x mobility (an LC-IMS heat map)."""
    import numpy as np

    entry = _entries(state, [body.dataset_id])[body.dataset_id]
    tol = body.tolerance.core()
    mzs = [t.mz for t in body.targets]
    pts = state.cache.load_mz_window(entry, target_windows(mzs, tol),
                                     columns=("mz", "intensity", "mobility", "frame"))
    mz = pts["mz"].to_numpy(float)
    near = np.zeros(len(pts), dtype=bool)
    for t in mzs:
        near |= np.abs(mz - t) <= tol.half_width(t)
    pts = pts[near & np.isfinite(pts["mobility"].to_numpy(float))]
    if pts.empty:
        return {"rt": [], "mobility": [], "z": []}
    rt = pts["retention_time"].to_numpy(float)
    mob = pts["mobility"].to_numpy(float)
    rt_lo, rt_hi = body.rt_range or (float(rt.min()), float(rt.max()))
    m_lo, m_hi = body.mobility_range or (float(mob.min()), float(mob.max()))
    if rt_hi <= rt_lo or m_hi <= m_lo:
        return {"rt": [], "mobility": [], "z": []}
    # Never more bins than measured values in range (MS1 frames, mobility bins):
    # finer bins only add empty stripes between real scans.
    inside = (rt >= rt_lo) & (rt <= rt_hi) & (mob >= m_lo) & (mob <= m_hi)
    n_rt = max(2, min(body.rt_bins, len(np.unique(rt[inside]))))
    n_mob = max(2, min(body.mobility_bins, len(np.unique(mob[inside]))))
    h, xe, ye = np.histogram2d(rt, mob, bins=[n_rt, n_mob],
                               range=[[rt_lo, rt_hi], [m_lo, m_hi]],
                               weights=pts["intensity"].to_numpy(float))
    return {"rt": ((xe[:-1] + xe[1:]) / 2).tolist(),
            "mobility": ((ye[:-1] + ye[1:]) / 2).tolist(), "z": h.T.tolist()}


# Recent RT slices: the spectrum and the m/z x mobility map of the same window
# read the same points, and a zoom re-bins without re-reading. Small on purpose:
# a slice of a real run can be millions of points.
_SLICES: OrderedDict = OrderedDict()
_SLICES_MAX = 4
_SLICES_LOCK = threading.Lock()


def _rt_slice(state: AppState, entry, rt_start: float, rt_end: float):
    # created: a forced re-extraction keeps the key but must not serve old points.
    key = (entry.key, entry.created, round(rt_start, 6), round(rt_end, 6))
    with _SLICES_LOCK:
        if key in _SLICES:
            _SLICES.move_to_end(key)
            return _SLICES[key]
    pts = state.cache.load_rt_window(entry, rt_start, rt_end)
    with _SLICES_LOCK:
        _SLICES[key] = pts
        while len(_SLICES) > _SLICES_MAX:
            _SLICES.popitem(last=False)
    return pts


def _n_frames(state: AppState, entry, rt_start: float, rt_end: float) -> int:
    rts = state.cache.frame_index(entry)["retention_time"].to_numpy()
    return int(((rts >= rt_start) & (rts <= rt_end)).sum())


@router.post("/signals/spectrum", response_model=SpectraOut)
def signal_spectrum(body: SpectrumIn, state: AppState = Depends(get_state)):
    """Summed MS1 spectrum of each RT window (optionally only a 1/K0 range)."""
    entry = _entries(state, [body.dataset_id])[body.dataset_id]
    out = []
    for w in body.rt_ranges:
        pts = _rt_slice(state, entry, w.start, w.end)
        x, y = spectrum(pts, body.bin_width, body.max_points,
                        tuple(body.mz_range) if body.mz_range else None,
                        tuple(body.mobility_range) if body.mobility_range else None)
        out.append({"rt_start": w.start, "rt_end": w.end,
                    "n_frames": _n_frames(state, entry, w.start, w.end),
                    "mz": x.tolist(), "intensity": y.tolist()})
    return {"spectra": out}


@router.post("/signals/mz-mobility-map", response_model=MzMobilityMapsOut)
def signal_mz_mobility_map(body: MzMobilityMapIn, state: AppState = Depends(get_state)):
    """m/z x 1/K0 intensity map of each RT window: with RT, the run's 4D view.

    Every window shares one m/z and one mobility range, so maps compare cell by cell.
    """
    import numpy as np

    entry = _entries(state, [body.dataset_id])[body.dataset_id]
    slices = [_rt_slice(state, entry, w.start, w.end) for w in body.rt_ranges]
    mz_range = tuple(body.mz_range) if body.mz_range else None
    mob_range = tuple(body.mobility_range) if body.mobility_range else None
    if mz_range is not None:
        slices = [p[(p["mz"] >= mz_range[0]) & (p["mz"] <= mz_range[1])] for p in slices]
    # Shared ranges (from the points in view), so the windows' maps line up cell by cell.
    nonempty = [p for p in slices if len(p)]
    if nonempty and (mz_range is None or mob_range is None):
        mz_all = np.concatenate([p["mz"].to_numpy(float) for p in nonempty])
        mob_all = np.concatenate([p["mobility"].to_numpy(float) for p in nonempty])
        mob_all = mob_all[np.isfinite(mob_all)]
        mz_range = mz_range or (float(mz_all.min()), float(mz_all.max()))
        if mob_range is None and len(mob_all):
            mob_range = (float(mob_all.min()), float(mob_all.max()))
    width = entry.config.mobility_bin_width if entry.mobility.get("binned", True) else None
    n_mob = (mobility_bins_for(mob_range, body.mobility_bins, width) if mob_range
             else body.mobility_bins)
    maps = []
    for w, pts in zip(body.rt_ranges, slices):
        m = mz_mobility_map(pts, body.mz_bins, n_mob, mz_range, mob_range)
        maps.append({"rt_start": w.start, "rt_end": w.end, **m})
    return {"maps": maps}


def _mobilograms(state: AppState, body: MobilogramsIn):
    entries = _entries(state, body.dataset_ids)
    labels = {t.mz: t.label for t in body.targets}
    out = []
    for ds_id, entry in entries.items():
        shift = body.rt_offsets.get(ds_id, 0.0)
        windows = [RtWindow(w.start + shift, w.end + shift) for w in body.windows]
        for s in mobilograms(state.cache, entry, list(labels), windows, body.query.core()):
            out.append({"dataset_id": ds_id, "target_mz": s.target_mz,
                        "label": labels.get(s.target_mz), "x": s.mobility.tolist(),
                        "y": s.intensity.tolist(), "window": s.window, "rt_start": s.rt_start,
                        "rt_end": s.rt_end, "max_intensity_raw": s.max_intensity_raw})
    return out


@router.post("/signals/mobilograms", response_model=MobilogramsOut)
def signal_mobilograms(body: MobilogramsIn, state: AppState = Depends(get_state)):
    return {"series": _mobilograms(state, body)}


def _mobility_difference(state: AppState, body: MobilityDiffIn):
    entries = _entries(state, body.dataset_ids)
    result = mobility_difference(state.cache, entries, [t.mz for t in body.targets],
                                 [w.core() for w in body.windows], body.query.core(),
                                 rt_offsets=body.rt_offsets)
    result = _apply_manual_exclusions(result, body.exclude)
    names = _names(state, entries)
    labels = {t.mz: t.label for t in body.targets}
    for df in (result.per_window, result.differences, result.excluded):
        df.insert(1, "sample_name", df["sample_id"].map(names))
        df.insert(3, "label", df["target_mz"].map(labels))
    return result


def _apply_manual_exclusions(result, exclude):
    """Move hand-excluded (sample, target) measurements out of the differences.

    They stay visible: each is listed in ``excluded`` with the reason, and its
    per-window rows are marked ``included = False``.
    """
    if not exclude:
        return result
    from dataclasses import replace

    import pandas as pd

    keys = {(e.dataset_id, round(e.target_mz, 6)) for e in exclude}

    def hit(df):
        return [(sid, round(mz, 6)) in keys for sid, mz in zip(df["sample_id"], df["target_mz"])]

    d = result.differences
    gone = d[hit(d)][["sample_id", "target_mz"]].drop_duplicates()
    if gone.empty:
        return result
    pw = result.per_window.copy()
    pw.loc[hit(pw), "included"] = False
    return replace(
        result,
        per_window=pw,
        differences=d[[not h for h in hit(d)]].reset_index(drop=True),
        excluded=pd.concat([result.excluded, gone.assign(reason="excluded manually")],
                           ignore_index=True),
    )


def _diff_out(result) -> dict:
    return {"per_window": records(result.per_window),
            "differences": records(result.differences),
            "excluded": records(result.excluded)}


@router.post("/analysis/mobility-difference", response_model=MobilityDiffOut)
def analysis_mobility_difference(body: MobilityDiffIn, state: AppState = Depends(get_state)):
    return _diff_out(_mobility_difference(state, body))


def _compare(state: AppState, body: CompareIn):
    result = _mobility_difference(state, body)
    stats = compare_targets(result.differences, body.stats.core())
    return result, stats


@router.post("/analysis/compare", response_model=CompareOut)
def analysis_compare(body: CompareIn, state: AppState = Depends(get_state)):
    result, stats = _compare(state, body)
    figure = None
    if body.include_figure:
        from ...core.figures import mobility_difference_figure

        figure = json.loads(mobility_difference_figure(stats.data, stats.metric, stats).to_json())
    return {"differences": _diff_out(result), "pairs": records(stats.pairs),
            "data": records(stats.data), "figure": figure}


# ---- export -------------------------------------------------------------------

_MEDIA = {"csv": "text/csv", "html": "text/html", "json": "application/json"}


def _parse(model, data: dict):
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        raise HTTPException(422, detail=json.loads(exc.json())) from exc


@router.post("/export")
def export(body: ExportIn, state: AppState = Depends(get_state)):
    """Return the requested table or figure as a file download."""
    import pandas as pd

    from ...core import figures

    fmt, kind = body.format, body.kind
    table, fig = None, None
    if kind == "chromatograms":
        req = _parse(ChromatogramsIn, body.request)
        series = _chromatograms(state, req)
        table = pd.DataFrame([{"dataset_id": s["dataset_id"], "target_mz": s["target_mz"],
                               "label": s["label"], "retention_time": x, "intensity": y}
                              for s in series for x, y in zip(s["x"], s["y"])])
        if fmt != "csv":
            fig = figures.go.Figure()
            for s in series:
                fig.add_scatter(x=s["x"], y=s["y"], mode="lines",
                                name=f"{s['dataset_id']} · {s['label'] or s['target_mz']}")
            fig.update_layout(xaxis_title="Retention time (min)", yaxis_title="Intensity")
    elif kind == "mobilograms":
        req = _parse(MobilogramsIn, body.request)
        series = _mobilograms(state, req)
        table = pd.DataFrame([{"dataset_id": s["dataset_id"], "target_mz": s["target_mz"],
                               "label": s["label"], "window": s["window"], "mobility": x,
                               "intensity": y} for s in series for x, y in zip(s["x"], s["y"])])
        if fmt != "csv":
            fig = figures.go.Figure()
            for s in series:
                fig.add_scatter(x=s["x"], y=s["y"], mode="lines",
                                name=f"{s['dataset_id']} · {s['target_mz']:.4f} · W{s['window'] + 1}")
            fig.update_layout(xaxis_title="Mobility 1/K0", yaxis_title="Intensity")
    elif kind == "mobility-difference":
        table = _mobility_difference(state, _parse(MobilityDiffIn, body.request)).differences
        if fmt != "csv":
            raise HTTPException(422, detail="mobility-difference exports as csv; "
                                            "use kind=compare for the figure")
    else:
        result, stats = _compare(state, _parse(CompareIn, body.request))
        table = stats.pairs
        fig = figures.mobility_difference_figure(stats.data, stats.metric, stats)

    if fmt == "csv":
        buf = io.StringIO()
        table.to_csv(buf, index=False)
        content = buf.getvalue()
    elif fmt == "html":
        content = fig.to_html(include_plotlyjs=True, full_html=True)
    else:
        content = fig.to_json()
    filename = f"lctimspy_{kind}.{fmt}"
    return Response(content, media_type=_MEDIA[fmt],
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})
