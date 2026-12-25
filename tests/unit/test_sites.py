"""Phase S2: MS/MS of a group's isomeric peaks -- similarity, isomer site, mass-shift site.

Reuses the S1 synthetic family (tests/unit/test_isoforms.py): the epimer co-eluting with
the native peptide and the isoAsp deamidated form both change fragmentation at residue 4
(N4). Logic tests only -- not evidence about real isomers.
"""

import numpy as np
import pytest

from LCTIMSpy.core import chem
from LCTIMSpy.core.project.model import Project, Replicate
from LCTIMSpy.core.project.ops import apply_ops
from LCTIMSpy.core.quant.isoforms import build_groups, isoform_family
from LCTIMSpy.core.quant.sites import (
    SiteConfig,
    compare_group,
    family_seen,
    group_hash,
    shift_site,
    site_determining,
)
from tests.unit.test_isoforms import SEQ, found, runs  # noqa: F401  (module fixtures)


@pytest.fixture(scope="module")
def project(runs, found):  # noqa: F811
    _, entries = runs
    p = Project(id="proj", name="sites")
    p.replicates = [Replicate(f"r{i}", ds, f"run{i}") for i, (ds, _) in enumerate(entries)]
    groups, peaksets, _ = build_groups(SEQ, found["sequences"][0]["groups"],
                                       {ds: f"r{i}" for i, (ds, _) in enumerate(entries)})
    apply_ops(p, [{"op": "insert", "kind": "group", "value": g} for g in groups]
              + [{"op": "set_peaks", "key": k, "peaks": v} for k, v in peaksets.items()])
    return p


def _runs(project, runs):  # noqa: F811
    by_ds = dict(runs[1])
    return [(r, by_ds[r.dataset_id]) for r in project.replicates]


def _group(project, key):
    return next(g for g in project.groups if g.origin["key"] == key)


def test_epimer_site_from_coeluting_mobility_pair(project, runs):  # noqa: F811
    g = _group(project, "native")
    res = compare_group(project, g, _runs(project, runs), runs[0], SiteConfig(),
                        family_seen(project, g))
    p1, p2 = (m.id for m in g.molecules)
    assert res["charge"] == 2
    # Each peak's spectra were assigned through its 1/K0 box, in both runs.
    peaks = {p["molecule_id"]: p for p in res["peaks"]}
    assert peaks[p1]["n_used"] >= 3 and peaks[p2]["n_used"] >= 2
    assert {s["replicate_id"] for s in res["spectra"] if s["used"]} == {"r0", "r1"}
    assert res["reference"] == p1                        # the more intense peak
    assert res["mode"] == "isoasp" and "family" in res["mode_reason"]
    cmp_ = res["comparisons"][0]
    loc = cmp_["localization"]
    assert cmp_["other"] == p2 and 4 in loc["bracket"]["residue_index"]
    assert loc["confidence"] in ("high", "moderate")
    assert loc["ladder"]["sequence"] == SEQ
    pair = res["similarity"]["pairs"][0]
    # The site change makes cross-peak cosines lower than each peak's own spread.
    assert pair["distinct"] is True and pair["p"] < 0.05
    assert pair["cross_median"] < min(res["similarity"]["within"].values())


def test_one_peak_split_in_two_is_not_distinct(project, runs):  # noqa: F811
    from types import SimpleNamespace

    from LCTIMSpy.core.quant.sites import _pools, peak_spectra, similarity_matrix

    g = _group(project, "native")
    sp = peak_spectra(project, g, _runs(project, runs), runs[0], SiteConfig())
    pool = _pools(sp, SiteConfig())[g.molecules[0].id]
    halves = {k: {key: v[i::2] for key, v in pool.items()} for i, k in enumerate(("x", "y"))}
    fake = SimpleNamespace(molecules=[SimpleNamespace(id="x"), SimpleNamespace(id="y")])
    pair = similarity_matrix(fake, halves, SiteConfig())["pairs"][0]
    assert pair["distinct"] is False


def test_deamidated_isomers_site_and_shift(project, runs):  # noqa: F811
    g = _group(project, "deamidated")
    res = compare_group(project, g, _runs(project, runs), runs[0], SiteConfig(),
                        family_seen(project, g))
    assert res["mode"] == "isoasp"
    p1, p2 = (m.id for m in g.molecules)
    assert res["reference"] == p1                        # isoAsp is the larger peak here
    assert 4 in res["comparisons"][0]["localization"]["bracket"]["residue_index"]
    # One Asn: the deamidation site follows from the mass alone.
    assert res["shift_site"][p1]["best"] == 4 and "one candidate" in res["shift_site"][p1]["notes"][0]


def test_single_peak_group_has_no_comparison(project, runs):  # noqa: F811
    g = _group(project, "succinimide-N")
    res = compare_group(project, g, _runs(project, runs), runs[0], SiteConfig())
    assert res["comparisons"] == [] and "fewer than two peaks" in res["notes"][0]


def test_hash_changes_with_peaks_and_settings(project, runs):  # noqa: F811
    g = _group(project, "deamidated")
    keys = {"r0": "a", "r1": "b"}
    h = group_hash(project, g, keys, SiteConfig())
    assert h == group_hash(project, g, keys, SiteConfig())
    assert h != group_hash(project, g, keys, SiteConfig(mode="epimer"))
    key = next(k for k in project.peaksets if k.startswith(g.id))
    old = project.peaksets[key][0].rt_end
    project.peaksets[key][0].rt_end = old + 0.1
    try:
        assert h != group_hash(project, g, keys, SiteConfig())
    finally:
        project.peaksets[key][0].rt_end = old


# ---- the mass-shift site on a two-Asn peptide ------------------------------------------------

TWO_N = "VNGAKNSPEK"
DEAM = isoform_family(TWO_N)[1]                       # deamidation at N2 or N6


def _spectrum(sequence, rng, n_noise=60):
    ions = chem.fragment_ions(chem.parse_peptide(sequence), ("b", "y"), (1,))
    mz = np.array([i.mz for i in ions])
    it = rng.uniform(0.2, 1.0, len(mz)) * 1e4
    keep = rng.random(len(mz)) < 0.75                  # some ions missing
    noise_mz = rng.uniform(150, 1100, n_noise)
    return (np.concatenate([mz[keep], noise_mz]),
            np.concatenate([it[keep], rng.uniform(0.05, 0.6, n_noise) * 1e4]), None, None)


@pytest.mark.parametrize("truth", [0, 1])
def test_shift_site_picks_the_deamidated_asparagine(truth):
    rng = np.random.default_rng(truth)
    cands = [{"position": f.position, "sequence": f.sequence, "label": f.label} for f in DEAM.forms]
    assert [c["position"] for c in cands] == [2, 6]
    spectra = [_spectrum(cands[truth]["sequence"], rng) for _ in range(3)]
    res = shift_site(cands, spectra, 2, SiteConfig())
    assert res["best"] == cands[truth]["position"]
    assert res["posterior"] > 0.95 and res["spectra_agree"] == 3
    other = res["candidates"][1 - truth]
    assert other["posterior"] < 0.05


def test_site_determining_ions_exclude_shared_ones():
    cands = [{"sequence": f.sequence} for f in DEAM.forms]
    sd = site_determining(cands, 1)
    labels = [{i["label"] for i in ions} for ions in sd]
    # b1 (V) and y1..y4 (PEK side beyond N6) are the same for both: not site-determining.
    assert "b1+" not in labels[0] and "y4+" not in labels[0]
    # b2..b5 differ (N2 deamidated or not).
    assert {"b2+", "b5+"} <= labels[0] and {"b2+", "b5+"} <= labels[1]


def test_no_evidence_means_no_call():
    cands = [{"position": f.position, "sequence": f.sequence, "label": f.label} for f in DEAM.forms]
    rng = np.random.default_rng(5)
    noise = [(rng.uniform(150, 1100, 40), rng.uniform(1, 2, 40), None, None)]
    res = shift_site(cands, noise, 2, SiteConfig(fragment_ppm=1, fragment_da_floor=0.0001))
    assert res["best"] is None and "cannot be told" in res["notes"][0]
