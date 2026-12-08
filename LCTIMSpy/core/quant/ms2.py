"""MS2 fragment traces from diaPASEF / prm-PASEF isolation windows (``core.io.ms2``).

A precursor's ``level == "ms2"`` transitions are read in *one* isolation window
per run: among the windows whose m/z range contains the precursor, the one whose
1/K0 range contains the precursor's mobility (the peak's 1/K0 box centre, else the
mobility measured in MS1, else ``Precursor.expected_im``). With no mobility to go
by, the window with the most fragment signal inside the peak is used. A known
mobility that no window covers means the precursor was not fragmented: no window.

Each window has its own RT axis -- the frames that acquired it -- so MS2 traces
are integrated on that axis, never on the MS1 one.
"""

from __future__ import annotations

import math

import numpy as np

from ..chrom import target_windows
from ..config import MzTolerance
from ..io.ms2 import windows_for
from .points import TracePoints

# Slack on a window's 1/K0 range when matching a precursor's mobility to it: the
# window edges come from one frame's calibration and the mobility is binned.
IM_SLACK = 0.003


class Ms2Data:
    """The points of the windows isolating a set of precursors, in one run."""

    def __init__(self, cache, entry, targets: list[tuple[float, list[float]]], tol: MzTolerance):
        self.tol = tol
        self.windows = cache.load_ms2_windows(entry)
        frames = cache.load_ms2_frames(entry)
        need: dict[int, set[float]] = {}
        for precursor_mz, frag_mzs in targets:
            for w in windows_for(self.windows, precursor_mz)["window"]:
                need.setdefault(int(w), set()).update(round(float(m), 7) for m in frag_mzs)
        self._points: dict[int, TracePoints] = {}
        for w, mzs in need.items():
            fr = frames[frames["window"] == w]
            rt_of = dict(zip(fr["frame"].astype(int), fr["retention_time"].astype(float)))
            axis = np.sort(fr["retention_time"].to_numpy(float))
            df = cache.load_ms2(entry, w, target_windows(sorted(mzs), tol))
            rt = np.array([rt_of.get(int(f), np.nan) for f in df["frame"]], dtype=float)
            self._points[w] = TracePoints(df["mz"], df["intensity"], df["mobility"], rt, axis, tol)

    def window(self, w: int) -> TracePoints:
        return self._points[w]

    def info(self, w: int) -> dict:
        row = self.windows[self.windows["window"] == w].iloc[0]
        out = {"window": int(w), "kind": row["kind"],
               "isolation_mz": float(row["isolation_mz"]), "isolation_width": float(row["isolation_width"]),
               "mobility_low": _num(row.get("mobility_low")), "mobility_high": _num(row.get("mobility_high")),
               "collision_energy": _num(row.get("collision_energy"))}
        if row["kind"] == "prm":
            out["target"] = row.get("target_name") if isinstance(row.get("target_name"), str) else None
        return out

    def choose(self, precursor_mz: float, frag_mzs, im: float | None = None,
               rt_range=None) -> int | None:
        """The window to read the precursor's fragments in (module docstring)."""
        cands = [int(w) for w in windows_for(self.windows, precursor_mz)["window"] if int(w) in self._points]
        if not cands:
            return None
        rows = self.windows.set_index("window").loc[cands]
        if im is not None and math.isfinite(im):
            lo, hi = rows["mobility_low"].to_numpy(float), rows["mobility_high"].to_numpy(float)
            inside = [w for w, a, b in zip(cands, lo, hi) if a - IM_SLACK <= im <= b + IM_SLACK]
            if not inside:
                return None
            if len(inside) == 1:
                return inside[0]
            # Overlapping windows: the one the mobility sits most centrally in.
            centre = {w: abs(im - (a + b) / 2) for w, a, b in zip(cands, lo, hi)}
            return min(inside, key=lambda w: centre[w])
        totals = {w: self._points[w].total(frag_mzs, rt_range) for w in cands}
        best = max(cands, key=lambda w: totals[w])
        if totals[best] > 0:
            return best
        mid = rows["isolation_mz"].to_numpy(float)
        return cands[int(np.argmin(np.abs(mid - precursor_mz)))]


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def reference_mobility(peak_box, measured_im: float | None, expected_im: float | None) -> float | None:
    """The 1/K0 a precursor's MS2 window is chosen by: box centre, else measured, else expected."""
    if peak_box is not None and peak_box[0] is not None:
        return (peak_box[0] + peak_box[1]) / 2
    for v in (measured_im, expected_im):
        if v is not None and math.isfinite(v):
            return float(v)
    return None
