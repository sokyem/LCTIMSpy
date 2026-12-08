"""Peak integration and automatic peak picking for a project's peak sets.

A *peak set* is the peaks of one isomer group, at one charge + adduct, in one
replicate (``Project.peaksets[key]``). Every peak belongs to one isomer
(``Peak.molecule_id``) and is integrated against that molecule's precursor:

* per transition: area (trapezoid between the peak bounds, minus background),
  height, apex RT, FWHM, mean and apex 1/K0, CCS, mass error, points, truncation;
* per precursor: the summed area, idotp (measured isotope areas vs the expected
  pattern), mass error, apex RT, FWHM, 1/K0 and CCS of the summed signal, and the
  peak's rank in its peak set.

All the m/z windows a peak set needs are read with one pushdown read
(:class:`PeaksetData`). An optional 1/K0 box on a peak restricts every trace to
that mobility range, which is how co-eluting isomers are integrated apart.

Transitions with ``level == "ms2"`` (diaPASEF / prm-PASEF fragments) are read
from the run's MS2 isolation windows instead (``ms2.Ms2Data``): each is
integrated between the same bounds, on its window's own RT axis. They are
reported per transition; the precursor's area stays the MS1 one.

``autopick`` finds peaks on the summed isotope chromatogram with
``discovery.peaks.detect_rt_peaks`` and assigns them to isomers by expected RT
(or in order); when there are fewer RT peaks than isomers it tries to split the
largest peak in mobility (``detect_mobility_populations``). Manual peaks are
never changed.

``peakset_hash`` fingerprints everything a peak set's results depend on, so a
result computed before an edit is recognised as stale.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter

from ..ccs import ccs_from_inv_k0
from ..chrom import target_windows
from ..config import MzTolerance
from ..isotopes import idotp
from ..project.model import (
    IsomerGroup,
    Molecule,
    Peak,
    Precursor,
    Project,
    ProjectError,
    QuantSettings,
    Transition,
    expected_isotopes,
    new_id,
    split_peakset_key,
)
from .ms2 import Ms2Data, reference_mobility
from .points import TracePoints

# Auto-picking keeps the N largest peaks (N = isomers), so it needs no S/N bar --
# which on sparse XICs (zero between peaks) would be set by the peaks themselves.
# The outer boundary is where the signal falls to 1% of the apex: wider than the
# discovery default (5%), because integration should keep the tails.
AUTOPICK_DEFAULTS = {"boundary_fraction": 0.01, "min_snr": 0.0}
TRUNCATED_EDGE_FRACTION = 0.10     # an edge above this fraction of the apex: truncated


@dataclass
class TransitionResult:
    transition_id: str
    replicate_id: str
    peak_id: str
    area: float
    height: float
    background: float              # background area subtracted
    apex_rt: float
    fwhm: float
    mean_im: float
    apex_im: float
    ccs: float
    ppm_error: float
    n_points: int
    truncated: bool


@dataclass
class PrecursorResult:
    precursor_id: str
    replicate_id: str
    peak_id: str
    molecule_id: str | None
    total_area: float
    height: float
    idotp: float
    ppm_error: float
    apex_rt: float
    fwhm: float
    mean_im: float
    apex_im: float
    ccs: float
    rank: int
    truncated: bool
    n_transitions: int


@dataclass
class PeaksetResult:
    key: str
    hash: str
    precursors: list[PrecursorResult] = field(default_factory=list)
    transitions: list[TransitionResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"key": self.key, "hash": self.hash,
                "precursors": [asdict(r) for r in self.precursors],
                "transitions": [asdict(r) for r in self.transitions]}


# ---- what a peak set needs ------------------------------------------------------------

def tolerance(settings: QuantSettings) -> MzTolerance:
    return MzTolerance(settings.tolerance_value, settings.tolerance_unit)


def peakset_members(project: Project, key: str) -> tuple[IsomerGroup, dict[str, Precursor]]:
    """The group of a peak set and its precursors at that charge+adduct, by molecule id."""
    gid, akey, _ = split_peakset_key(key)
    group = next((g for g in project.groups if g.id == gid), None)
    if group is None:
        raise ProjectError(f"peak set {key}: unknown group")
    precs = {m.id: p for m in group.molecules for p in m.precursors if p.adduct_key == akey}
    if not precs:
        raise ProjectError(f"peak set {key}: no precursor {akey}")
    return group, precs


def ms1_transitions(p: Precursor) -> list[Transition]:
    """Transitions read from MS1 data (precursor isotopes and CID-TIMS fragments)."""
    return [t for t in p.transitions if t.level == "ms1"]


def ms2_transitions(p: Precursor) -> list[Transition]:
    """Fragments read from diaPASEF / prm-PASEF MS2 windows."""
    return [t for t in p.transitions if t.level == "ms2"]


def quant_transitions(p: Precursor) -> list[Transition]:
    """The transitions summed into the precursor area: the quantitative isotopes, or,
    for a precursor with none, its quantitative MS1 fragments."""
    ms1 = [t for t in ms1_transitions(p) if t.quantitative]
    iso = [t for t in ms1 if t.kind == "isotope"]
    return iso or ms1


def peakset_hash(project: Project, key: str, entry_key: str) -> str:
    """Fingerprint of every input of the peak set's results (not exclusions or notes)."""
    group, precs = peakset_members(project, key)
    s = project.settings
    doc = {
        "entry": entry_key,
        "peaks": [[k.id, k.molecule_id, k.rt_start, k.rt_end, k.im_start, k.im_end]
                  for k in project.peaksets.get(key, [])],
        "molecules": [[m.id, m.kind, m.sequence, m.formula, m.neutral_mass]
                      for m in group.molecules],
        "precursors": [[mid, p.id, p.charge, p.adduct, round(p.mz, 7),
                        [[t.id, t.kind, t.isotope, round(t.mz, 7), t.level, t.quantitative]
                         for t in p.transitions]]
                       for mid, p in precs.items()],
        "settings": [s.tolerance_value, s.tolerance_unit, s.background, s.smoothing,
                     s.ccs_gas_mass, s.ccs_temp_k],
    }
    return hashlib.sha1(json.dumps(doc, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---- reading --------------------------------------------------------------------------

READ_CHUNK_MZ = 10.0     # widest m/z span read at once (bounds memory on large runs)


def _read_windows(cache, entry, windows) -> pd.DataFrame:
    """Points inside any of ``windows``.

    Many windows OR-ed into one Parquet filter make it test every predicate on
    every row read; instead nearby windows are read as one contiguous m/z span
    (row groups pruned by statistics as before) and cut with binary search.
    """
    from ..io.cache import _merge_ranges

    merged = _merge_ranges(windows)
    cols = ("mz", "intensity", "mobility", "frame")
    if not merged:
        return cache.load_mz_window(entry, [], columns=cols)
    chunks, cur = [], [merged[0]]
    for w in merged[1:]:
        if w[1] - cur[0][0] > READ_CHUNK_MZ:
            chunks.append(cur)
            cur = [w]
        else:
            cur.append(w)
    chunks.append(cur)
    parts = []
    for chunk in chunks:
        df = cache.load_mz_window(entry, [(chunk[0][0], chunk[-1][1])], columns=cols)
        if len(chunk) > 1 and len(df):
            lo = np.array([w[0] for w in chunk])
            hi = np.array([w[1] for w in chunk])
            mz = df["mz"].to_numpy(float)
            k = np.searchsorted(lo, mz, side="right") - 1
            df = df[(k >= 0) & (mz <= hi[np.clip(k, 0, None)])]
        parts.append(df)
    return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]


class PeaksetData(TracePoints):
    """The MS1 points of a set of m/z windows in one run, read once, and traces from
    them; ``ms2`` holds the MS2 windows of the precursors with ms2 transitions (None
    when there are none, or the run has no MS2 extraction)."""

    def __init__(self, cache, entry, mzs, tol: MzTolerance,
                 ms2_targets: list[tuple[float, list[float]]] | None = None):
        mzs = sorted({round(float(m), 7) for m in mzs})
        pts = _read_windows(cache, entry, target_windows(mzs, tol))
        rt_axis = np.unique(cache.frame_index(entry)["retention_time"].to_numpy(float))
        super().__init__(pts["mz"], pts["intensity"], pts["mobility"] if "mobility" in pts else None,
                         pts["retention_time"], rt_axis, tol)
        self.has_mobility = bool(entry.mobility.get("present", True))
        self.ms2: Ms2Data | None = None
        if ms2_targets and cache.has_ms2(entry):
            self.ms2 = Ms2Data(cache, entry, ms2_targets, tol)


def peakset_mzs(project: Project, key: str) -> list[float]:
    _, precs = peakset_members(project, key)
    return [t.mz for p in precs.values() for t in ms1_transitions(p)]


def peakset_ms2_targets(project: Project, key: str) -> list[tuple[float, list[float]]]:
    """(precursor m/z, fragment m/zs) of the peak set's precursors with ms2 transitions."""
    _, precs = peakset_members(project, key)
    return [(p.mz, [t.mz for t in ms2_transitions(p)]) for p in precs.values() if ms2_transitions(p)]


def load_peakset(cache, entry, project: Project, key: str) -> PeaksetData:
    return PeaksetData(cache, entry, peakset_mzs(project, key), tolerance(project.settings),
                       peakset_ms2_targets(project, key))


def load_peaksets(cache, entry, project: Project, keys: list[str]) -> PeaksetData:
    """One read serving several peak sets of the same replicate."""
    mzs = [mz for k in keys for mz in peakset_mzs(project, k)]
    targets = [t for k in keys for t in peakset_ms2_targets(project, k)]
    return PeaksetData(cache, entry, mzs, tolerance(project.settings), targets)


# ---- integration ----------------------------------------------------------------------

def _smooth(y: np.ndarray, points: int = 5) -> np.ndarray:
    """Savitzky-Golay (order 2) for locating apexes; edges padded with the nearest value."""
    w = max(3, int(points) | 1)
    if len(y) < w:
        return y
    return savgol_filter(y, w, 2, mode="nearest")


def _segment(rt: np.ndarray, y: np.ndarray, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """The trace between a and b, with values interpolated at the two bounds."""
    inside = (rt > a) & (rt < b)
    xs = np.concatenate([[a], rt[inside], [b]])
    ys = np.concatenate([[np.interp(a, rt, y)], y[inside], [np.interp(b, rt, y)]])
    return xs, ys


def _background(xs: np.ndarray, ys: np.ndarray, method: str) -> np.ndarray:
    """Background level at each point of the segment."""
    if method == "edge_min":
        return np.full(len(xs), min(ys[0], ys[-1]))
    if method == "linear":
        return np.interp(xs, [xs[0], xs[-1]], [ys[0], ys[-1]])
    return np.zeros(len(xs))


def _fwhm(xs: np.ndarray, ys: np.ndarray, apex: int, half: float) -> tuple[float, bool]:
    """Full width at ``half`` around ``apex``; True if it runs into a bound."""
    hit_edge = False
    i = apex
    while i > 0 and ys[i] > half:
        i -= 1
    if ys[i] > half:
        left, hit_edge = xs[0], True
    else:
        left = np.interp(half, [ys[i], ys[i + 1]], [xs[i], xs[i + 1]])
    j = apex
    while j < len(ys) - 1 and ys[j] > half:
        j += 1
    if ys[j] > half:
        right, hit_edge = xs[-1], True
    else:
        right = np.interp(half, [ys[j], ys[j - 1]], [xs[j], xs[j - 1]])
    return float(right - left), hit_edge


@dataclass
class _Trace:
    area: float
    height: float
    background: float
    apex_rt: float
    fwhm: float
    n_points: int
    truncated: bool


def integrate_trace(rt: np.ndarray, y: np.ndarray, a: float, b: float,
                    background: str = "edge_min", smoothing: dict | None = None) -> _Trace:
    """Area, height, apex and FWHM of the trace ``y(rt)`` between ``a`` and ``b``.

    The area is the raw signal's (trapezoid, bounds interpolated); apex and FWHM
    are read from the smoothed trace so one noisy point cannot move them.
    """
    xs, ys = _segment(rt, y, a, b)
    bg = _background(xs, ys, background)
    area = float(np.trapezoid(ys, xs))
    bg_area = float(np.trapezoid(bg, xs))
    net = ys - bg
    sm = net
    if smoothing and smoothing.get("method") == "savgol" and len(net) >= 5:
        sm = np.clip(_smooth(net, int(smoothing.get("points", 5))), 0, None)
    apex = int(np.argmax(sm)) if len(sm) else 0
    height = float(net[int(np.argmax(net))]) if len(net) else 0.0
    if height <= 0:
        return _Trace(0.0, 0.0, bg_area, float("nan"), float("nan"), 0, False)
    fwhm, _ = _fwhm(xs, sm, apex, sm[apex] / 2)
    apex_raw = float(ys.max())
    truncated = bool(max(ys[0], ys[-1]) > TRUNCATED_EDGE_FRACTION * apex_raw)
    return _Trace(max(area - bg_area, 0.0), height, bg_area, float(xs[apex]), fwhm,
                  int(np.count_nonzero(ys[1:-1] > 0)), truncated)


def _mobility_stats(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) == 0 or y.sum() <= 0:
        return float("nan"), float("nan")
    mean = float(np.average(x, weights=y))
    ys = _smooth(y, 5)
    return mean, float(x[int(np.argmax(ys))])


def _ppm(observed: float, theoretical: float) -> float:
    return (observed - theoretical) / theoretical * 1e6 if math.isfinite(observed) else float("nan")


def _ccs(inv_k0: float, mz: float, charge: int, s: QuantSettings) -> float:
    if not math.isfinite(inv_k0):
        return float("nan")
    return float(ccs_from_inv_k0(inv_k0, mz, charge, s.ccs_gas_mass, s.ccs_temp_k))


def integrate_peak(data: PeaksetData, molecule: Molecule, precursor: Precursor, peak: Peak,
                   replicate_id: str, settings: QuantSettings
                   ) -> tuple[PrecursorResult, list[TransitionResult]]:
    box = (peak.im_start, peak.im_end) if peak.im_start is not None else None
    a, b = peak.rt_start, peak.rt_end
    rt = data.rt_axis
    t_rows: list[TransitionResult] = []
    xic_by_id: dict[str, np.ndarray] = {}
    for t in ms1_transitions(precursor):
        y = data.xic(t.mz, box)
        xic_by_id[t.id] = y
        tr = integrate_trace(rt, y, a, b, settings.background, settings.smoothing)
        mean_im, apex_im = _mobility_stats(*data.mobilogram([t.mz], (a, b), box))
        z = int(t.ion["charge"]) if t.kind == "fragment" and t.ion else precursor.charge
        t_rows.append(TransitionResult(
            t.id, replicate_id, peak.id, tr.area, tr.height, tr.background, tr.apex_rt, tr.fwhm,
            mean_im, apex_im, _ccs(mean_im, t.mz, z, settings),
            _ppm(data.mean_mz(t.mz, (a, b), box), t.mz), tr.n_points, tr.truncated))

    quant = quant_transitions(precursor)
    by_id = {r.transition_id: r for r in t_rows}
    total = sum(by_id[t.id].area for t in quant)
    summed = np.sum([xic_by_id[t.id] for t in quant], axis=0) if quant else np.zeros(len(rt))
    s = integrate_trace(rt, summed, a, b, settings.background, settings.smoothing)
    mean_im, apex_im = _mobility_stats(*data.mobilogram([t.mz for t in quant], (a, b), box))

    iso = sorted((t for t in quant if t.kind == "isotope"), key=lambda t: t.isotope or 0)
    dotp = float("nan")
    if len(iso) >= 2 and total > 0:
        n = max(t.isotope or 0 for t in iso) + 1
        expected = expected_isotopes(molecule, precursor, n)
        dotp = idotp([by_id[t.id].area for t in iso], [expected[t.isotope or 0] for t in iso])
    errs = [(by_id[t.id].ppm_error, by_id[t.id].area) for t in quant
            if math.isfinite(by_id[t.id].ppm_error) and by_id[t.id].area > 0]
    ppm = (float(np.average([e for e, _ in errs], weights=[w for _, w in errs]))
           if errs else float("nan"))
    p_row = PrecursorResult(
        precursor.id, replicate_id, peak.id, molecule.id, total, s.height, dotp, ppm,
        s.apex_rt, s.fwhm, mean_im, apex_im, _ccs(mean_im, precursor.mz, precursor.charge, settings),
        0, s.truncated, len(quant))
    t_rows += _integrate_ms2(data, precursor, peak, replicate_id, settings, box, mean_im)
    return p_row, t_rows


def ms2_window_for(data: PeaksetData, precursor: Precursor, peak: Peak | None,
                   measured_im: float | None) -> int | None:
    """The MS2 window the precursor's fragments are read in for this peak (``ms2``)."""
    frags = ms2_transitions(precursor)
    if data.ms2 is None or not frags:
        return None
    box = (peak.im_start, peak.im_end) if peak is not None and peak.im_start is not None else None
    im = reference_mobility(box, measured_im, precursor.expected_im)
    rt_range = (peak.rt_start, peak.rt_end) if peak is not None else None
    return data.ms2.choose(precursor.mz, [t.mz for t in frags], im, rt_range)


def _integrate_ms2(data: PeaksetData, precursor: Precursor, peak: Peak, replicate_id: str,
                   settings: QuantSettings, box, measured_im: float) -> list[TransitionResult]:
    w = ms2_window_for(data, precursor, peak, measured_im)
    if w is None:
        return []
    pts = data.ms2.window(w)
    a, b = peak.rt_start, peak.rt_end
    rows = []
    for t in ms2_transitions(precursor):
        tr = integrate_trace(pts.rt_axis, pts.xic(t.mz, box), a, b, settings.background, settings.smoothing)
        mean_im, apex_im = _mobility_stats(*pts.mobilogram([t.mz], (a, b), box))
        # Fragments leave the TIMS as their precursor: the mobility (and CCS) is the precursor's.
        rows.append(TransitionResult(
            t.id, replicate_id, peak.id, tr.area, tr.height, tr.background, tr.apex_rt, tr.fwhm,
            mean_im, apex_im, _ccs(mean_im, precursor.mz, precursor.charge, settings),
            _ppm(pts.mean_mz(t.mz, (a, b), box), t.mz), tr.n_points, tr.truncated))
    return rows


def integrate_peakset(project: Project, key: str, data: PeaksetData, entry_key: str
                      ) -> PeaksetResult:
    """Results of every peak of the peak set (see the module docstring)."""
    group, precs = peakset_members(project, key)
    _, _, rid = split_peakset_key(key)
    mols = {m.id: m for m in group.molecules}
    out = PeaksetResult(key, peakset_hash(project, key, entry_key))
    for pk in project.peaksets.get(key, []):
        mid = pk.molecule_id if pk.molecule_id in precs else next(iter(precs))
        p_row, t_rows = integrate_peak(data, mols[mid], precs[mid], pk, rid, project.settings)
        out.precursors.append(p_row)
        out.transitions += t_rows
    for rank, r in enumerate(sorted(out.precursors, key=lambda r: -r.total_area), start=1):
        r.rank = rank
    return out


# ---- automatic peak picking -------------------------------------------------------------

@dataclass
class _Candidate:
    rt_start: float
    rt_end: float
    apex_rt: float
    area: float
    im_box: tuple[float, float] | None = None
    im_centre: float | None = None


def _assign(cands: list[_Candidate], mols: list[Molecule], precs: dict[str, Precursor]
            ) -> list[tuple[_Candidate, Molecule]]:
    """Pair candidates with isomers: nearest expected RT (or 1/K0 for a mobility
    split) when every isomer gives one, else in order."""
    split = all(c.im_box is not None for c in cands)
    if split and all(precs[m.id].expected_im is not None for m in mols):
        ref = {m.id: precs[m.id].expected_im for m in mols}
        dist = lambda c, m: abs(c.im_centre - ref[m.id])        # noqa: E731
    elif not split and all(m.expected_rt is not None for m in mols):
        dist = lambda c, m: abs(c.apex_rt - m.expected_rt)      # noqa: E731
    else:
        order = sorted(cands, key=lambda c: (c.im_centre or 0.0) if split else c.apex_rt)
        return list(zip(order, mols))
    pairs = sorted(((dist(c, m), i, j) for i, c in enumerate(cands) for j, m in enumerate(mols)))
    used_c, used_m, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_c and j not in used_m:
            used_c.add(i)
            used_m.add(j)
            out.append((cands[i], mols[j]))
    return out


def _mobility_split(data: PeaksetData, mzs, c: _Candidate, cfg) -> list[_Candidate] | None:
    from ...discovery.peaks import detect_mobility_populations

    x, y = data.mobilogram(mzs, (c.rt_start, c.rt_end))
    ana = detect_mobility_populations(x, y, cfg)
    if ana.n_populations != 2:
        return None
    lo, hi = ana.populations
    # The boundary divides the gap in proportion to the two widths.
    cut = lo.centre + (hi.centre - lo.centre) * lo.fwhm / (lo.fwhm + hi.fwhm)
    left = (round(max(float(x.min()), lo.centre - 2 * lo.fwhm), 4), round(cut, 4))
    right = (round(cut, 4), round(min(float(x.max()), hi.centre + 2 * hi.fwhm), 4))
    return [_Candidate(c.rt_start, c.rt_end, c.apex_rt, c.area * lo.fraction, left, lo.centre),
            _Candidate(c.rt_start, c.rt_end, c.apex_rt, c.area * hi.fraction, right, hi.centre)]


def autopick(project: Project, key: str, data: PeaksetData) -> list[Peak]:
    """The peak set's new peaks: its manual peaks kept, auto peaks found afresh."""
    from ...discovery.peaks import MobilityConfig, RtPeakConfig, detect_rt_peaks

    group, precs = peakset_members(project, key)
    existing = project.peaksets.get(key, [])
    manual = [k for k in existing if k.source == "manual"]
    taken = {k.molecule_id for k in manual}
    need = [m for m in group.molecules if m.id in precs and m.id not in taken]
    if not need:
        return list(manual)
    ref = precs[need[0].id]
    mzs = [t.mz for t in quant_transitions(ref)] or [ref.mz]
    y = np.sum([data.xic(mz) for mz in mzs], axis=0)
    cfg_fields = RtPeakConfig.__dataclass_fields__
    cfg = RtPeakConfig(**{k: v for k, v in {**AUTOPICK_DEFAULTS, **project.settings.autopick}.items()
                          if k in cfg_fields})
    found = [p for p in detect_rt_peaks(data.rt_axis, y, cfg) if p.kind == "peak"]
    found = [p for p in found if not any(m.rt_start <= p.apex_rt <= m.rt_end for m in manual)]
    cands = [_Candidate(round(p.start_rt, 4), round(p.end_rt, 4), p.apex_rt, p.area)
             for p in sorted(found, key=lambda p: -p.area)[:len(need)]]
    if len(need) > 1 and len(cands) < len(need) and cands and data.has_mobility:
        mob_cfg = MobilityConfig(**{k: v for k, v in project.settings.mobility.items()
                                    if k in MobilityConfig.__dataclass_fields__})
        split = _mobility_split(data, mzs, cands[0], mob_cfg)
        if split:
            cands = split if len(need) == 2 else split + cands[1:len(need) - 1]
    if any(c.im_box is not None for c in cands) and not all(c.im_box is not None for c in cands):
        cands = [c for c in cands if c.im_box is not None]
    auto = [Peak(new_id("k"), c.rt_start, c.rt_end, m.id,
                 im_start=c.im_box[0] if c.im_box else None,
                 im_end=c.im_box[1] if c.im_box else None, source="auto")
            for c, m in _assign(cands, need, precs)]
    return sorted(manual + auto, key=lambda k: (k.rt_start, k.im_start or 0.0))
