"""diaPASEF / prm-PASEF MS2 extraction (per isolation window) and MS2 fragment
integration, on synthetic runs with known truth."""

import math

import numpy as np
import pytest

from LCTIMSpy.core import chem
from LCTIMSpy.core.config import ExtractionConfig
from LCTIMSpy.core.io.cache import Cache, cache_key
from LCTIMSpy.core.io.extract import default_config, extract_to_cache, find_entry
from LCTIMSpy.core.io.ms2 import has_ms2_frames, read_ms2_windows
from LCTIMSpy.core.project.model import (
    IsomerGroup,
    Molecule,
    Peak,
    Project,
    Replicate,
    fragment_transitions,
    make_precursor,
    new_id,
    peakset_key,
)
from LCTIMSpy.core.quant import integrate_peakset, load_peakset
from LCTIMSpy.core.quant.integrate import ms2_window_for
from LCTIMSpy.discovery.synthetic import (
    Scenario,
    Species,
    SyntheticFrameSource,
    fragment_pattern,
    isolated_fraction,
    write_synthetic_d,
)

ASP = chem.parse_peptide("VYPDGAGVK")
ISO = chem.parse_peptide("VYPD[isoAsp]GAGVK")
RT_SIGMA = 0.1
# Co-eluting isomers, apart only in 1/K0: each sits in its own window of the same m/z.
SPECIES = [
    Species("Asp", ASP.neutral_mass, 2, rt=1.5, mobility=0.745, abundance=2e5,
            rt_sigma=RT_SIGMA, sequence=ASP.residues),
    Species("isoAsp", ISO.neutral_mass, 2, rt=1.5, mobility=0.835, abundance=1e5,
            rt_sigma=RT_SIGMA, sequence=ISO.residues, msms_variant=0.3),
]
MZ = SPECIES[0].mono_mz
WINDOWS = ((MZ + 0.5, 3.0, 0.70, 0.79), (MZ + 0.5, 3.0, 0.79, 0.88),
           (300.0, 25.0, 0.60, 0.70), (700.0, 25.0, 0.90, 1.00))
BOXES = {"Asp": (0.7005, 0.7895), "isoAsp": (0.7905, 0.8795)}


def _scenario(mode: str, windows=WINDOWS) -> Scenario:
    return Scenario(list(SPECIES), n_frames=250, seconds_per_frame=1.2, msms_every=2,
                    noise_points=0, ms2_mode=mode, ms2_windows=windows, dia_group_size=2)


@pytest.fixture(scope="module")
def dia(tmp_path_factory):
    root = tmp_path_factory.mktemp("dia")
    s = _scenario("dia")
    d = write_synthetic_d(root, "dia.d", s)
    cache = Cache(root / "cache")
    entry = extract_to_cache(d, ExtractionConfig(ms2=True), cache=cache,
                             frame_source=SyntheticFrameSource(s))
    return s, d, cache, entry


class NoConversion:
    """A frame source that cannot convert TIMS scans to 1/K0."""

    def __init__(self, scenario):
        self._inner = SyntheticFrameSource(scenario)

    def read_frame(self, frame_id, num_scans):
        return self._inner.read_frame(frame_id, num_scans)


# ---- extraction --------------------------------------------------------------------------

def test_config_without_ms2_keeps_the_old_cache_keys(tmp_path):
    assert ExtractionConfig().to_dict() == {"mobility_bin_width": 0.0005, "ms1_only": True}
    assert ExtractionConfig.from_dict({"mobility_bin_width": 0.0005, "ms1_only": True}).ms2 is False
    assert ExtractionConfig(ms2=True).to_dict()["ms2"] is True
    d = write_synthetic_d(tmp_path, "x.d", _scenario("dia"))
    assert cache_key(d, ExtractionConfig()) != cache_key(d, ExtractionConfig(ms2=True))


def test_dia_windows_and_frames(dia):
    s, d, _, _ = dia
    windows, frames = read_ms2_windows(d)
    assert len(windows) == 4 and set(windows["kind"]) == {"dia"}
    assert windows["isolation_low"].iloc[0] == pytest.approx(MZ + 0.5 - 1.5)
    n_ms2 = sum(1 for f in range(1, s.n_frames + 1) if s.ms2_frame_windows(f))
    # Two windows per frame, groups alternating: each window in half the MS2 frames.
    assert len(frames) == 2 * n_ms2
    per_window = frames.groupby("window").size().tolist()
    assert per_window == [(n_ms2 + 1) // 2] * 2 + [n_ms2 // 2] * 2
    assert frames["retention_time"].iloc[0] == pytest.approx(frames["frame"].iloc[0] * 1.2 / 60)


def test_prm_windows_carry_their_targets(tmp_path):
    s = _scenario("prm", WINDOWS[:2])
    d = write_synthetic_d(tmp_path, "prm.d", s)
    windows, frames = read_ms2_windows(d)
    assert list(windows["kind"]) == ["prm", "prm"]
    assert list(windows["target_id"]) == [1, 2] and list(windows["target_name"]) == ["target 1", "target 2"]
    assert windows["target_im"].iloc[0] == pytest.approx(0.745)
    n_ms2 = sum(1 for f in range(1, s.n_frames + 1) if s.ms2_frame_windows(f))
    assert len(frames) == 2 * n_ms2            # every prm frame acquires both targets


def test_points_go_to_the_window_whose_mobility_range_holds_them(dia):
    _, _, cache, entry = dia
    assert cache.has_ms2(entry) and entry.stats["ms2"]["windows"] == 4
    windows = cache.load_ms2_windows(entry)
    for w in windows.itertuples():
        pts = cache.load_ms2(entry, w.window, [(100, 2000)])
        if len(pts):
            assert pts["mobility"].min() >= w.mobility_low - 1e-9
            assert pts["mobility"].max() <= w.mobility_high + 1e-9
    # The Asp fragments are in its window; the isoAsp ones in the other.
    mz, rel = fragment_pattern(SPECIES[0])
    top = float(mz[np.argmax(rel)])
    by_window = {w: cache.load_ms2(entry, w, [(top - 0.01, top + 0.01)]) for w in range(4)}
    w_asp = int(windows[(windows["mobility_low"] < 0.745) & (windows["mobility_high"] > 0.745)
                        & (windows["isolation_width"] == 3.0)]["window"].iloc[0])
    assert abs(by_window[w_asp]["mobility"].mean() - 0.745) < 0.002
    others = [w for w in range(4) if w != w_asp and len(by_window[w])]
    assert all(abs(by_window[w]["mobility"].mean() - 0.835) < 0.002 for w in others)


def test_ms2_needs_a_scan_to_mobility_conversion(tmp_path):
    s = _scenario("dia")
    d = write_synthetic_d(tmp_path, "dia.d", s)
    cache = Cache(tmp_path / "cache")
    entry = extract_to_cache(d, ExtractionConfig(ms2=True), cache=cache, frame_source=NoConversion(s))
    assert not cache.has_ms2(entry)
    assert "cannot convert scans" in entry.stats["ms2"]["notes"][0]
    assert entry.rows > 0                       # MS1 still extracted


def test_default_config_and_entry_lookup(tmp_path):
    dda = write_synthetic_d(tmp_path, "dda.d", Scenario(list(SPECIES), n_frames=60, msms_every=3))
    s = _scenario("dia")
    d = write_synthetic_d(tmp_path, "dia.d", s)
    assert has_ms2_frames(d) and not has_ms2_frames(dda)
    assert not has_ms2_frames(tmp_path / "missing.d") and not has_ms2_frames(tmp_path / "x.mzML")
    assert default_config(d).ms2 and not default_config(dda).ms2
    cache = Cache(tmp_path / "cache")
    assert find_entry(cache, d) is None
    # A run extracted before MS2 extraction existed is still found (MS1 only) ...
    old = extract_to_cache(d, ExtractionConfig(), cache=cache, frame_source=SyntheticFrameSource(s))
    assert find_entry(cache, d).key == old.key
    # ... until it is extracted with its windows.
    new = extract_to_cache(d, default_config(d), cache=cache, frame_source=SyntheticFrameSource(s))
    assert new.key != old.key and find_entry(cache, d).key == new.key


# ---- integration -------------------------------------------------------------------------

def _project(entry_id: str):
    p = Project(new_id("proj"), "ms2")
    g = IsomerGroup(new_id("g"), "VYPDGAGVK")
    for slot, (name, seq) in enumerate([("Asp", "VYPDGAGVK"), ("isoAsp", "VYPD[isoAsp]GAGVK")]):
        m = Molecule(new_id("m"), "peptide", seq, sequence=seq, isomer_label=name, slot=slot)
        pre = make_precursor(m, 2, n_isotopes=3)
        pre.transitions += fragment_transitions(m, ("y",), (1,), level="ms2", min_ordinal=3)
        m.precursors.append(pre)
        g.molecules.append(m)
    p.groups.append(g)
    rep = Replicate(new_id("r"), entry_id, "dia")
    p.replicates.append(rep)
    key = peakset_key(g.id, g.molecules[0].precursors[0].adduct_key, rep.id)
    return p, g, key


def _expected_area(sp: Species, t_mz: float, box) -> float:
    """Fragment XIC area: isolated precursor x fragment share x the mobility profile
    summed over the TIMS scans in the box x the Gaussian RT integral."""
    s = _scenario("dia")
    mz, rel = fragment_pattern(sp)
    r = float(rel[np.argmin(np.abs(mz - t_mz))])
    grid = SyntheticFrameSource(s)._grid
    grid = grid[(grid >= box[0]) & (grid <= box[1])]
    drift = np.exp(-0.5 * ((grid - sp.mobility) / sp.mobility_sigma) ** 2)
    level = sp.abundance * isolated_fraction(sp, MZ + 0.5, 3.0) * s.fragment_scale
    return level * r * float(drift.sum()) * sp.rt_sigma * math.sqrt(2 * math.pi)


def test_ms2_fragments_are_integrated_in_each_isomers_window(dia):
    _, _, cache, entry = dia
    p, g, key = _project("ds")
    p.peaksets[key] = [Peak(new_id("k"), 1.1, 1.9, m.id, im_start=BOXES[m.isomer_label][0],
                            im_end=BOXES[m.isomer_label][1]) for m in g.molecules]
    data = load_peakset(cache, entry, p, key)
    assert data.ms2 is not None
    res = integrate_peakset(p, key, data, entry.key)
    trans = {t.id: (m, t) for m in g.molecules for t in m.precursors[0].transitions}
    ms2 = [r for r in res.transitions if trans[r.transition_id][1].level == "ms2"]
    assert len(ms2) == 2 * 6                    # y3..y8 for each isomer
    for r in ms2:
        m, t = trans[r.transition_id]
        sp = next(s for s in SPECIES if s.name == m.isomer_label)
        assert r.area == pytest.approx(_expected_area(sp, t.mz, BOXES[m.isomer_label]), rel=0.05)
        assert r.apex_rt == pytest.approx(1.5, abs=0.04)
        assert r.mean_im == pytest.approx(sp.mobility, abs=0.002)
        assert abs(r.ppm_error) < 3
        # Sampled on the window's own RT axis: every 4th frame here, not every MS1 frame.
        assert 0 < r.n_points <= (0.8 / (4 * 1.2 / 60)) + 2
    # The precursor area stays the MS1 isotopes' sum.
    for pr in res.precursors:
        iso = [r.area for r in res.transitions if r.peak_id == pr.peak_id
               and trans[r.transition_id][1].kind == "isotope"]
        assert pr.total_area == pytest.approx(sum(iso))


def test_window_choice(dia):
    _, _, cache, entry = dia
    p, g, key = _project("ds")
    data = load_peakset(cache, entry, p, key)
    windows = cache.load_ms2_windows(entry)
    w_of = {name: int(windows[(windows["mobility_low"] <= im) & (windows["mobility_high"] >= im)
                              & (windows["isolation_width"] == 3.0)]["window"].iloc[0])
            for name, im in (("Asp", 0.745), ("isoAsp", 0.835))}
    pre = g.molecules[0].precursors[0]
    box_peak = Peak(new_id("k"), 1.1, 1.9, g.molecules[0].id, im_start=0.80, im_end=0.86)
    plain = Peak(new_id("k"), 1.1, 1.9, g.molecules[0].id)
    assert ms2_window_for(data, pre, box_peak, None) == w_of["isoAsp"]      # box centre
    assert ms2_window_for(data, pre, plain, 0.745) == w_of["Asp"]          # measured in MS1
    pre.expected_im = 0.835
    assert ms2_window_for(data, pre, plain, float("nan")) == w_of["isoAsp"]  # expected
    pre.expected_im = None
    # No mobility to go by: the window with the most fragment signal (Asp is 2x).
    assert ms2_window_for(data, pre, plain, None) == w_of["Asp"]
    # A mobility no window of this m/z covers: the precursor was not fragmented.
    assert ms2_window_for(data, pre, plain, 1.2) is None


def test_ms2_transitions_without_an_ms2_extraction(tmp_path):
    s = _scenario("dia")
    d = write_synthetic_d(tmp_path, "dia.d", s)
    cache = Cache(tmp_path / "cache")
    entry = extract_to_cache(d, ExtractionConfig(), cache=cache, frame_source=SyntheticFrameSource(s))
    p, g, key = _project("ds")
    p.peaksets[key] = [Peak(new_id("k"), 1.1, 1.9, g.molecules[0].id)]
    data = load_peakset(cache, entry, p, key)
    assert data.ms2 is None
    res = integrate_peakset(p, key, data, entry.key)
    assert len(res.transitions) == 3 and res.precursors[0].total_area > 0
