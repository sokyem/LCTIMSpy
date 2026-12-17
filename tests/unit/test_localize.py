"""Phase L1: which fragments change between two isomer species, and the MS1 Asn/Asp family.

Synthetic spectra carry a known isomerized site; they test the logic, not the chemistry.
"""

import numpy as np
import pandas as pd
import pytest

from LCTIMSpy.core.chem import NEUTRON, PROTON
from LCTIMSpy.core.io.cache import Cache
from LCTIMSpy.core.io.extract import extract_to_cache
from LCTIMSpy.discovery.candidates import discover
from LCTIMSpy.discovery.denovo_import import sequence_mass
from LCTIMSpy.discovery.features import find_features
from LCTIMSpy.discovery.fragments import fragment_ladder
from LCTIMSpy.discovery.grouping import DEAMIDATION, artifact_flags, family_links
from LCTIMSpy.discovery.localize import (
    LocalizeConfig,
    NoiseModel,
    consensus_fragments,
    fragment_changes,
    normalise_spectrum,
)
from LCTIMSpy.discovery.msms import validate_msms
from LCTIMSpy.discovery.synthetic import (
    Scenario,
    Species,
    SyntheticFrameSource,
    fragment_pattern,
    site_containing,
    write_synthetic_d,
)

CFG = LocalizeConfig()
SEQ = "PEPTIDEKLMR"


def replicate_spectra(sp: Species, n: int, seed: int, jitter: float = 0.15):
    rng = np.random.default_rng(seed)
    mz, rel = fragment_pattern(sp)
    out = []
    for _ in range(n):
        m = mz * (1 + rng.normal(0, 3e-6, len(mz)))
        it = rel * 1e4 * rng.uniform(1 - jitter, 1 + jitter, len(mz))
        out.append(normalise_spectrum(m, it, CFG))
    return out


def test_consensus_clusters_and_folds_isotopes():
    s1 = normalise_spectrum([300.1500, 500.2500, 501.2534, 600.3000, 600.8017],
                            [100, 1000, 300, 800, 350], CFG)
    s2 = normalise_spectrum([300.1503, 500.2504, 501.2537, 600.3004, 600.8020, 700.4],
                            [120, 900, 280, 700, 300, 50], CFG)
    c = consensus_fragments([s1], [s2], CFG)
    mz = np.round(c["mz"], 2)
    assert list(mz) == [300.15, 500.25, 600.3, 700.4]
    assert list(c["charge"]) == [0, 1, 2, 0]
    k = list(mz).index(500.25)
    assert c["a"][k, 0] == pytest.approx((1000 + 300) / 2550)      # isotope folded in


def test_site_containing_fragments_are_the_changed_ones():
    site = 4
    a = Species("A", 1300.0, 2, rt=1, mobility=0.9, sequence=SEQ)
    b = Species("B", 1300.0, 2, rt=2, mobility=0.9, sequence=SEQ, site=site, site_effect=1.0)
    rows, summary = fragment_changes(consensus_fragments(replicate_spectra(a, 6, 1),
                                                         replicate_spectra(b, 6, 2), CFG), CFG)
    assert summary["test"].startswith("Welch") and not summary["indicative"]
    ladder, _ = fragment_ladder(SEQ)
    contains = site_containing(SEQ, site).astype(bool)
    changed = np.array([r["mz"] for r in rows if r["changed"]])
    hits = [np.min(np.abs(changed - m)) <= 0.02 for m in ladder[contains]]
    false = [np.min(np.abs(changed - m)) <= 0.02 for m in ladder[~contains]]
    assert sum(hits) >= 0.8 * len(hits)
    assert not any(false)


def test_identical_species_change_nothing():
    a = Species("A", 1300.0, 2, rt=1, mobility=0.9, sequence=SEQ)
    rows, summary = fragment_changes(consensus_fragments(replicate_spectra(a, 5, 1),
                                                         replicate_spectra(a, 5, 2), CFG), CFG)
    assert summary["n_fragments"] == 2 * (len(SEQ) - 1)
    assert summary["n_changed"] == 0


def test_single_spectrum_uses_the_noise_model_and_is_indicative():
    a = Species("A", 1300.0, 2, rt=1, mobility=0.9, sequence=SEQ)
    b = Species("B", 1300.0, 2, rt=2, mobility=0.9, sequence=SEQ, site=8, site_effect=1.5)
    noise = NoiseModel.fit([replicate_spectra(a, 5, 3), replicate_spectra(b, 5, 4)], CFG)
    assert noise.n_pairs >= CFG.min_noise_pairs
    assert 0.03 < noise.sds.mean() < 0.2                       # +/-15 % uniform jitter
    rows, summary = fragment_changes(consensus_fragments(replicate_spectra(a, 1, 1),
                                                         replicate_spectra(b, 1, 2), CFG),
                                     CFG, noise)
    assert summary["indicative"] and "noise model" in summary["test"]
    assert summary["n_changed"] >= 1


def test_fragment_seen_in_one_species_only():
    s_a = [normalise_spectrum([200.0, 300.0, 400.0, 500.0], [10, 10, 10, 10], CFG)] * 3
    s_b = [normalise_spectrum([200.0, 300.0, 400.0, 650.0], [10, 10, 10, 10], CFG)] * 3
    rows, _ = fragment_changes(consensus_fragments(s_a, s_b, CFG), CFG)
    by_mz = {round(r["mz"]): r for r in rows}
    assert by_mz[500]["presence"] == "A only" and by_mz[500]["changed"]
    assert by_mz[650]["presence"] == "B only" and by_mz[650]["log2_ratio"] is None
    assert not by_mz[300]["changed"]


# ---- MS1 isomerization family --------------------------------------------------------------

M = 1500.70


def _features(rows):
    df = pd.DataFrame(rows, columns=["feature_id", "neutral_mass", "rt_apex", "charge",
                                     "mobility_apex"])
    df["mz"] = df["neutral_mass"] / df["charge"] + PROTON
    return df


def test_family_links_need_a_different_rt_and_the_deamidation_mass():
    f = _features([
        (1, M, 5.0, 2, 0.9), (2, M, 6.0, 2, 0.9),                    # the isomer pair
        (3, M + DEAMIDATION, 8.0, 2, 0.9),                           # deamidated: linked
        (4, M + NEUTRON, 9.0, 2, 0.9),                               # 13C spacing: not
        (5, M - 17.026549, 5.0, 2, 0.9),                             # coeluting: in-source loss
        (6, M - 18.010565, 3.0, 2, 0.9),                             # succinimide (Asp)
    ])
    links = family_links(M, [5.0, 6.0], f)
    assert {x["feature_id"] for x in links} == {3, 6}
    assert any("deamidation" in x["relation"] for x in links)
    flags = artifact_flags(f)
    assert any("in-source NH3 loss" in s for s in flags[4])         # unchanged behaviour


# ---- end to end on a synthetic DDA-PASEF run --------------------------------------------------

S = dict(rt_sigma=0.08)
SITE = 3
PEP_MASS = sequence_mass("GVDAPLKSER", "")
PAIR = [
    Species("iso1", PEP_MASS, 2, rt=2.0, mobility=0.900, sequence="GVDAPLKSER", **S),
    Species("iso2", PEP_MASS, 2, rt=3.2, mobility=0.903, sequence="GVDAPLKSER",
            site=SITE, site_effect=1.2, **S),
]


@pytest.fixture(scope="module")
def validated(tmp_path_factory):
    root = tmp_path_factory.mktemp("localize")
    scenario = Scenario(PAIR, n_frames=360, seconds_per_frame=1.0, msms_every=3)
    cache = Cache(root / "cache")
    entry = extract_to_cache(write_synthetic_d(root, "s.d", scenario), cache=cache,
                             frame_source=SyntheticFrameSource(scenario))
    features, _ = find_features(cache, entry)
    candidates, _ = discover(cache, entry, features)
    return validate_msms(cache, entry, candidates, features), (cache, entry, features, candidates)


def test_pipeline_reports_site_containing_fragments(validated):
    validated, _ = validated
    pair = validated[validated["species_b"].notna()].iloc[0]
    msms = pair["msms"]
    summary = msms["fragment_summary"]
    assert summary["n_spectra_a"] >= 2 and summary["n_spectra_b"] >= 2
    seq = PAIR[0].sequence
    ladder, _ = fragment_ladder(seq)
    contains = site_containing(seq, SITE).astype(bool)
    tol = 0.02
    changed = [r["mz"] for r in msms["fragment_changes"] if r["changed"]]
    assert changed
    assert all(np.min(np.abs(ladder[contains] - m)) <= tol or
               np.min(np.abs(ladder - m)) > tol for m in changed)     # never a site-free ion
    hit = sum(np.min(np.abs(np.array(changed) - m)) <= tol for m in ladder[contains])
    assert hit >= 0.7 * contains.sum()
    assert pair["isomerization_family"] == []


def test_pipeline_localises_the_site(validated):
    validated, _ = validated
    pair = validated[validated["species_b"].notna()].iloc[0]
    loc = pair["msms"]["localization"]
    assert loc["mode"] == "epimer"                               # no MS1 family
    assert loc["ladder"]["source"] == "spectrum graph"
    assert SITE in loc["bracket"]["residue_index"]
    assert loc["confidence"] in ("high", "moderate")
    assert any(f.startswith("isomerized residue localised") for f in pair["flags"])


def test_pipeline_uses_a_matching_de_novo_import(validated):
    _, (cache, entry, features, candidates) = validated
    first = validated[0][validated[0]["species_b"].notna()].iloc[0]
    pid = first["msms"]["b"]["spectra"][0]["precursor_id"]
    seq = PAIR[0].sequence
    denovo = pd.DataFrame([{
        "engine": "peaks-denovo", "spectrum_ref": str(pid), "scan": pid, "peptide": seq,
        "mods": "", "sequence_text": seq, "charge": 2, "precursor_mz": PAIR[0].mono_mz,
        "rt": np.nan, "mobility": np.nan, "score": 0.95, "score_raw": 95}])
    out = validate_msms(cache, entry, candidates, features, denovo=denovo)
    loc = out[out["species_b"].notna()].iloc[0]["msms"]["localization"]
    assert loc["ladder"]["source"] == "de novo (peaks-denovo)"
    assert loc["bracket"]["residue_index"] == [SITE]

