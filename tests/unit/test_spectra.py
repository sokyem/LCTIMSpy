"""MS1 spectra and m/z x mobility maps over an RT window (the workspace's 4D view)."""

import numpy as np
import pandas as pd

from LCTIMSpy.core.spectra import mz_mobility_map, spectrum


def points(rows):
    return pd.DataFrame(rows, columns=["mz", "intensity", "mobility"])


def test_spectrum_sums_bins_and_keeps_only_signal():
    pts = points([(500.001, 10, 0.9), (500.004, 5, 0.9), (700.2, 7, 1.0)])
    x, y = spectrum(pts, bin_width=0.01)
    assert len(x) == 2
    assert y.tolist() == [15, 7]
    assert abs(x[0] - 500.0) < 0.01 and abs(x[1] - 700.2) < 0.01


def test_downsampling_keeps_every_peak_maximum():
    rng = np.random.default_rng(0)
    mz = np.linspace(100, 1100, 50_000)
    inten = rng.uniform(1, 2, mz.size)
    peaks = [250.0, 612.34, 1001.5]
    for p in peaks:
        inten[np.argmin(np.abs(mz - p))] = 1000.0
    x, y = spectrum(pd.DataFrame({"mz": mz, "intensity": inten, "mobility": 1.0}), 0.005, max_points=500)
    assert len(x) <= 501
    for p in peaks:                       # a zoomed-out spectrum never loses a peak
        assert np.any((np.abs(x - p) < 0.01) & (y == 1000.0))


def test_spectrum_filters_on_mz_and_mobility():
    pts = points([(500.0, 10, 0.9), (500.0, 20, 1.2), (900.0, 5, 0.9)])
    x, y = spectrum(pts, 0.01, mz_range=(400, 600), mobility_range=(0.8, 1.0))
    assert y.tolist() == [10]


def test_mz_mobility_map_shape_and_mass():
    pts = points([(500.0, 10, 0.9), (700.0, 20, 1.1), (600.0, 5, float("nan"))])
    m = mz_mobility_map(pts, mz_bins=20, mobility_bins=10)
    assert len(m["z"]) == len(m["mobility"]) and len(m["z"][0]) == 20
    assert sum(map(sum, m["z"])) == 30                     # NaN mobility is dropped
    assert mz_mobility_map(points([]))["z"] == []
