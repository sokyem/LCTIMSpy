"""MS1 spectra and m/z x mobility maps over a retention-time window.

Together with the RT axis these are the "4D" view of a timsTOF run (RT, m/z,
1/K0, intensity): pick an RT window (an isomer's elution window, or a cursor
on the chromatogram) and see its spectrum and its m/z x mobility map.

Both reduce many points to a fixed screen budget. Spectra keep the maximum of
each bucket rather than averaging, so peaks are never flattened by zooming out;
the caller re-queries a narrower m/z range to see full resolution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _mobility_filter(points: pd.DataFrame, mobility_range) -> pd.DataFrame:
    if mobility_range is None:
        return points
    mob = points["mobility"].to_numpy(float)
    return points[(mob >= mobility_range[0]) & (mob <= mobility_range[1])]


def spectrum(points: pd.DataFrame, bin_width: float = 0.01, max_points: int = 4000,
             mz_range: tuple[float, float] | None = None,
             mobility_range: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Summed intensity per m/z bin (only bins with signal), at most ``max_points``.

    When there are more non-empty bins than ``max_points``, the m/z range is cut
    into ``max_points`` buckets and each keeps its most intense bin.
    """
    pts = _mobility_filter(points, mobility_range)
    if mz_range is not None:
        m = pts["mz"].to_numpy(float)
        pts = pts[(m >= mz_range[0]) & (m <= mz_range[1])]
    if pts.empty:
        return np.empty(0), np.empty(0)
    mz = pts["mz"].to_numpy(float)
    lo = float(mz.min()) if mz_range is None else float(mz_range[0])
    idx = np.floor((mz - lo) / bin_width).astype(np.int64)
    summed = np.bincount(idx, weights=pts["intensity"].to_numpy(float))
    keep = np.flatnonzero(summed > 0)
    x = lo + (keep + 0.5) * bin_width
    y = summed[keep]
    if len(x) > max_points:
        bucket = np.floor((x - x[0]) / ((x[-1] - x[0]) / max_points + 1e-12)).astype(np.int64)
        order = np.lexsort((-y, bucket))              # by bucket, most intense first
        first = order[np.r_[True, bucket[order][1:] != bucket[order][:-1]]]
        first.sort()
        x, y = x[first], y[first]
    return x, y


def mz_mobility_map(points: pd.DataFrame, mz_bins: int = 400, mobility_bins: int = 150,
                    mz_range: tuple[float, float] | None = None,
                    mobility_range: tuple[float, float] | None = None) -> dict:
    """Intensity binned on m/z x 1/K0; ``z[i][j]`` is mobility bin i, m/z bin j.

    Without ranges, each spans the points' own extent. Maps meant to be compared
    cell by cell must be given the same ranges and bin counts.
    """
    pts = points[np.isfinite(points["mobility"].to_numpy(float))]
    if pts.empty:
        return {"mz": [], "mobility": [], "z": []}
    mz = pts["mz"].to_numpy(float)
    mob = pts["mobility"].to_numpy(float)
    mz_lo, mz_hi = mz_range or (float(mz.min()), float(mz.max()))
    m_lo, m_hi = mobility_range or (float(mob.min()), float(mob.max()))
    if mz_hi <= mz_lo or m_hi <= m_lo:
        return {"mz": [], "mobility": [], "z": []}
    inside = (mz >= mz_lo) & (mz <= mz_hi) & (mob >= m_lo) & (mob <= m_hi)
    h, xe, ye = np.histogram2d(mz[inside], mob[inside], bins=[mz_bins, mobility_bins],
                               range=[[mz_lo, mz_hi], [m_lo, m_hi]],
                               weights=pts["intensity"].to_numpy(float)[inside])
    return {"mz": ((xe[:-1] + xe[1:]) / 2).tolist(),
            "mobility": ((ye[:-1] + ye[1:]) / 2).tolist(), "z": h.T.tolist()}


def mobility_bins_for(mobility_range: tuple[float, float], requested: int,
                      bin_width: float | None) -> int:
    """``requested``, but no finer than the cache's mobility binning: finer bins
    only add empty stripes between the values the extractor kept."""
    if not bin_width:
        return requested
    steps = int(np.ceil((mobility_range[1] - mobility_range[0]) / bin_width)) + 1
    return max(2, min(requested, steps))
