"""Integration, auto-picking and statistics on the synthetic demo study (known truth)."""

import math

import numpy as np
import pytest

from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.core.project import Peak, new_id, peakset_key
from LCTIMSpy.core.quant import (
    group_comparison,
    integrate_peakset,
    isomer_comparison,
    keys_for,
    load_peakset,
    peakset_hash,
    precursor_table,
    replicate_summary,
)
from LCTIMSpy.core.quant.integrate import integrate_trace
from LCTIMSpy.core.quant.run import quantify
from LCTIMSpy.discovery.synthetic import (
    DEMO_GROUPS,
    SyntheticFrameSource,
    demo_project,
    write_demo_study,
)


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("demo_study")
    cache = Cache(root / "cache")
    st = write_demo_study(root / "data")
    entries = {}
    for run in st.runs:
        entries[run.name] = extract_to_cache(run.d_path, cache=cache,
                                             frame_source=SyntheticFrameSource(run.scenario))
    project = demo_project(st, {r.name: r.name for r in st.runs})
    return st, cache, entries, project


def _truth(st, run, sequence, charge):
    return next(t for t in st.truth if t["run"] == run and t["sequence"] == sequence
                and t["charge"] == charge)


def test_trace_integration_of_a_gaussian():
    rt = np.linspace(0, 4, 401)
    y = 1000 * np.exp(-0.5 * ((rt - 2) / 0.05) ** 2) + 10
    exact = 1000 * 0.05 * math.sqrt(2 * math.pi)
    tr = integrate_trace(rt, y, 1.7, 2.3, background="edge_min")
    assert tr.area == pytest.approx(exact, rel=1e-3)
    assert tr.apex_rt == pytest.approx(2.0, abs=0.01)
    assert tr.fwhm == pytest.approx(2.3548 * 0.05, rel=0.02)
    assert not tr.truncated
    raw = integrate_trace(rt, y, 1.7, 2.3, background="none")
    assert raw.area == pytest.approx(exact + 10 * 0.6, rel=1e-3)
    cut = integrate_trace(rt, y, 1.98, 2.3)
    assert cut.truncated


def test_manual_peaks_integrate_to_the_truth(study):
    """With bounds at ±3 sigma and no background subtraction, each isotope's area is
    within 3% of the synthetic truth."""
    st, cache, entries, project = study
    project.settings.background = "none"
    try:
        g = project.groups[0]
        asp, iso = g.molecules
        rep = project.replicates[0]
        t_asp, t_iso = (_truth(st, rep.name, m.sequence, 2) for m in (asp, iso))
        key = peakset_key(g.id, "2[M+H]", rep.id)
        project.peaksets[key] = [
            Peak(new_id("k"), t["rt"] - 0.12, t["rt"] + 0.12, m.id, source="manual")
            for t, m in ((t_iso, iso), (t_asp, asp))]
        data = load_peakset(cache, entries[rep.dataset_id], project, key)
        res = integrate_peakset(project, key, data, entries[rep.dataset_id].key)
        by_pre = {r.molecule_id: r for r in res.precursors}
        for m, t in ((asp, t_asp), (iso, t_iso)):
            pre = m.precursors[0]
            areas = {r.transition_id: r.area for r in res.transitions
                     if r.peak_id == by_pre[m.id].peak_id}
            for tr in pre.transitions:
                assert areas[tr.id] == pytest.approx(t["areas"][tr.isotope], rel=0.03), tr.label
            r = by_pre[m.id]
            assert r.idotp > 0.99
            assert abs(r.ppm_error) < 2
            assert r.apex_rt == pytest.approx(t["rt"], abs=0.02)
            assert r.mean_im == pytest.approx(t["mobility"], abs=0.002)
            assert 100 < r.ccs < 400
        assert by_pre[asp.id].rank == 1          # Asp is the more abundant isomer
    finally:
        project.settings.background = "edge_min"
        project.peaksets.clear()


def test_autopick_assigns_isomers_and_splits_coeluters(study):
    st, cache, entries, project = study
    run = quantify(project, keys_for(project), cache, entries.get, pick=True)
    assert not run.skipped
    g1, g2 = project.groups
    for rep in project.replicates:
        for z in (2, 3):
            peaks = project.peaksets[peakset_key(g1.id, f"{z}[M+H]", rep.id)]
            assert len(peaks) == 2 and all(k.source == "auto" for k in peaks)
            for k in peaks:
                m = next(m for m in g1.molecules if m.id == k.molecule_id)
                t = _truth(st, rep.name, m.sequence, z)
                assert k.rt_start < t["rt"] < k.rt_end
                assert k.im_start is None
            # Group 2 co-elutes: one RT peak, split into a 1/K0 box per isomer.
            peaks = project.peaksets[peakset_key(g2.id, f"{z}[M+H]", rep.id)]
            assert len(peaks) == 2
            for k in peaks:
                m = next(m for m in g2.molecules if m.id == k.molecule_id)
                t = _truth(st, rep.name, m.sequence, z)
                assert k.im_start < t["mobility"] < k.im_end, (rep.name, z, m.isomer_label)


def test_results_recover_fold_changes_and_isomer_differences(study):
    st, cache, entries, project = study
    if not project.peaksets:
        quantify(project, keys_for(project), cache, entries.get, pick=True)
    run = quantify(project, keys_for(project), cache, entries.get)
    results = {r["key"]: r for r in run.results}
    df = precursor_table(project, results)
    assert df["total_area"].notna().all()
    assert (df["idotp"] > 0.95).all()

    # Areas follow the truth (sum of the 3 integrated isotopes) closely enough.
    for _, row in df.iterrows():
        t = _truth(st, row["replicate"], row["molecule"], row["charge"])
        assert row["total_area"] == pytest.approx(sum(t["areas"][:3]), rel=0.15), row["molecule"]

    fc = group_comparison(df, project, metric="total_area")
    expected = {iso.sequence: math.log2(iso.fold) for group in DEMO_GROUPS for iso in group}
    for _, row in fc.iterrows():
        assert row["log2_fc"] == pytest.approx(expected[row["molecule"]], abs=0.3), row["molecule"]
    up = fc[fc["molecule"] == "VYPD[isoAsp]GAGVK"]
    assert (up["p_value"] < 0.01).all()

    cv = replicate_summary(df)
    assert (cv["apex_rt_n"] == 3).all()
    assert (cv["mean_im_cv"] < 1).all()

    iso = isomer_comparison(df)
    g1 = iso[iso["group"] == DEMO_GROUPS[0][0].sequence]
    assert (g1["delta_rt_mean"].abs() > 0.1).all()
    g2 = iso[iso["group"] == DEMO_GROUPS[1][0].sequence]
    assert (g2["delta_im_mean"].abs() > 0.015).all()
    assert (g2["delta_im_p"] < 0.001).all()


def test_hash_changes_with_inputs(study):
    _, _, entries, project = study
    if not project.peaksets:
        pytest.skip("needs picked peaks")
    key = next(iter(project.peaksets))
    h = peakset_hash(project, key, "e1")
    assert peakset_hash(project, key, "e2") != h
    project.peaksets[key][0].excluded = not project.peaksets[key][0].excluded
    assert peakset_hash(project, key, "e1") == h          # exclusion does not change areas
    project.peaksets[key][0].rt_end += 0.01
    assert peakset_hash(project, key, "e1") != h
    project.peaksets[key][0].rt_end -= 0.01
    project.settings.background = "linear"
    assert peakset_hash(project, key, "e1") != h
    project.settings.background = "edge_min"


def test_benchmark_200_precursors(study):
    """200 precursors x 6 replicates, auto-pick + integrate. On the dev machine this
    takes ~5 s (~4 ms per peak set, i.e. ~20 s for 24 replicates); the bound only
    catches a pathological regression such as one Parquet read per transition."""
    import time

    from LCTIMSpy.core.project import from_dict, to_dict
    from LCTIMSpy.core.project.model import IsomerGroup, Molecule, make_precursor

    st, cache, entries, project = study
    p = from_dict(to_dict(project))
    rng = np.random.default_rng(1)
    while sum(1 for _ in p.precursors()) < 200:
        mz = float(rng.uniform(300, 1200))
        m = Molecule(new_id("m"), "mz", f"m/z {mz:.4f}")
        m.precursors.append(make_precursor(m, 2, mz=mz))
        p.groups.append(IsomerGroup(new_id("g"), m.name, [m]))
    keys = keys_for(p)
    t = time.perf_counter()
    run = quantify(p, keys, cache, entries.get, pick=True)
    per_set = (time.perf_counter() - t) / len(keys)
    assert len(run.results) + len(run.skipped) == len(keys)
    assert per_set < 0.05, f"{per_set * 1000:.1f} ms per peak set"
