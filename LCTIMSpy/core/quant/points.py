"""Points of a few m/z windows, indexed for fast traces (XICs, mobilograms, mean m/z).

Shared by MS1 peak sets (``integrate.PeaksetData``) and MS2 isolation windows
(``ms2.Ms2Data``): only where the points come from and the RT axis differ.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import MzTolerance


class TracePoints:
    """Points sorted by m/z, so a window is a slice found by binary search; RT,
    1/K0 and box filters then run on that slice only.

    ``rt_axis`` is the retention time of every frame that could hold signal
    (zero-filled where there is none), so traces from different m/z share it.
    """

    def __init__(self, mz, intensity, mobility, rt, rt_axis: np.ndarray, tol: MzTolerance):
        self.tol = tol
        self.rt_axis = np.asarray(rt_axis, dtype=float)
        mz = np.asarray(mz, dtype=float)
        order = np.argsort(mz, kind="stable")
        self._mz = mz[order]
        self._int = np.asarray(intensity, dtype=float)[order]
        self._mob = (np.asarray(mobility, dtype=float)[order] if mobility is not None
                     else np.full(len(order), np.nan))
        self._rt = np.asarray(rt, dtype=float)[order]
        self._rt_idx = np.clip(np.searchsorted(self.rt_axis, self._rt), 0,
                               max(len(self.rt_axis) - 1, 0))

    def __len__(self) -> int:
        return len(self._mz)

    def _idx(self, mz: float, im_box=None, rt_range=None) -> np.ndarray:
        hw = self.tol.half_width(mz)
        lo = np.searchsorted(self._mz, mz - hw, side="left")
        hi = np.searchsorted(self._mz, mz + hw, side="right")
        idx = np.arange(lo, hi)
        if im_box is not None and im_box[0] is not None:
            mob = self._mob[idx]
            idx = idx[(mob >= im_box[0]) & (mob <= im_box[1])]
        if rt_range is not None:
            rt = self._rt[idx]
            idx = idx[(rt >= rt_range[0]) & (rt <= rt_range[1])]
        return idx

    def _union(self, mzs, im_box=None, rt_range=None) -> np.ndarray:
        parts = [self._idx(mz, im_box, rt_range) for mz in mzs]
        return np.unique(np.concatenate(parts)) if parts else np.array([], dtype=np.int64)

    def xic(self, mz: float, im_box=None) -> np.ndarray:
        """Intensity on ``rt_axis`` (zero where there is no signal)."""
        i = self._idx(mz, im_box)
        return np.bincount(self._rt_idx[i], weights=self._int[i], minlength=len(self.rt_axis))

    def total(self, mzs, rt_range=None, im_box=None) -> float:
        """Summed intensity of ``mzs`` (inside the RT range and box)."""
        return float(self._int[self._union(mzs, im_box, rt_range)].sum())

    def mobilogram(self, mzs, rt_range, im_box=None) -> tuple[np.ndarray, np.ndarray]:
        """Summed intensity per 1/K0 bin of ``mzs`` inside ``rt_range`` (and the box)."""
        i = self._union(mzs, im_box, rt_range)
        i = i[np.isfinite(self._mob[i])]
        if not len(i):
            return np.array([]), np.array([])
        x, inv = np.unique(self._mob[i], return_inverse=True)
        return x, np.bincount(inv, weights=self._int[i], minlength=len(x))

    def mean_mz(self, mz: float, rt_range, im_box=None) -> float:
        i = self._idx(mz, im_box, rt_range)
        w = self._int[i]
        return float(np.average(self._mz[i], weights=w)) if w.sum() > 0 else float("nan")

    def points(self, mzs, rt_range=None, im_box=None) -> pd.DataFrame:
        i = self._union(mzs, im_box, rt_range)
        return pd.DataFrame({"mz": self._mz[i], "intensity": self._int[i],
                             "mobility": self._mob[i], "retention_time": self._rt[i]})
