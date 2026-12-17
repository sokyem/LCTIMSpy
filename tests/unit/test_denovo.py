"""Phase L2: database-free ladders, de novo import and isomerized-site localisation.

Synthetic spectra with a known site test the logic only (never evidence about real isomers).
"""

import numpy as np
import pandas as pd
import pytest

from LCTIMSpy.core.chem import PROTON
from LCTIMSpy.discovery.denovo import (
    DenovoConfig,
    choose_mode,
    localize_candidate,
    localize_site,
    sequence_ladder,
    spectrum_graph_ladder,
)
from LCTIMSpy.discovery.denovo_import import (
    match_denovo,
    parse_denovo_sequence,
    read_denovo,
    sequence_mass,
    tags_consistent,
)
from LCTIMSpy.discovery.localize import (
    LocalizeConfig,
    consensus_fragments,
    fragment_changes,
    normalise_spectrum,
)
from LCTIMSpy.discovery.synthetic import Species, fragment_pattern

LCFG = LocalizeConfig()


def _reps(sp, n, seed):
    rng = np.random.default_rng(seed)
    mz, rel = fragment_pattern(sp)
    return [normalise_spectrum(mz * (1 + rng.normal(0, 3e-6, len(mz))),
                               rel * 1e4 * rng.uniform(0.85, 1.15, len(mz)), LCFG)
            for _ in range(n)]


def pair_fragments(seq, site, effect=1.0, n=5):
    m = sequence_mass(seq, "")
    a = Species("A", m, 2, rt=1, mobility=0.9, sequence=seq)
    b = Species("B", m, 2, rt=2, mobility=0.9, sequence=seq, site=site, site_effect=effect)
    rows, _ = fragment_changes(consensus_fragments(_reps(a, n, 1), _reps(b, n, 2), LCFG), LCFG)
    return rows, m


@pytest.mark.parametrize("seq,expected", [
    ("PEPTIDEKLMR", "PEPTL/IDE(Q/K)L/IMR"),
    ("NDVTHAEGTFTSDVSSYLEGQAAK", None),
])
def test_spectrum_graph_reads_the_ladder(seq, expected):
    rows, m = pair_fragments(seq, site=3, effect=0.0)
    ladder = spectrum_graph_ladder(rows, m)
    assert ladder["coverage"] == pytest.approx(1.0)
    if expected:
        assert ladder["sequence"] == expected
    assert any(len(t) >= 3 for t in ladder["tags"])


@pytest.mark.parametrize("seq,site", [
    ("PEPTIDEKLMR", 1),                     # N-terminal
    ("GVDAPLKSER", 3),
    ("NDVTHAEGTFTSDVSSYLEGQAAK", 13),       # middle of a long peptide
    ("PEPTIDEKLMR", 10),                    # next to the C-terminus
])
def test_site_is_localised_to_the_true_residue(seq, site):
    rows, m = pair_fragments(seq, site)
    loc = localize_site(spectrum_graph_ladder(rows, m), rows, "epimer")
    assert loc["confidence"] in ("high", "moderate")
    assert site in loc["bracket"]["residue_index"]
    assert loc["evidence_log_lr"] > 2
    series = {f["series"] for f in loc["fragments"]}
    assert series == {"b", "y"}                      # both orientations used


def test_isoasp_mode_restricts_to_d_and_n():
    rows, m = pair_fragments("GVDAPLKSER", 3)
    loc = localize_site(spectrum_graph_ladder(rows, m), rows, "isoasp")
    assert loc["residues"] == ["D"]
    rows, m = pair_fragments("PEPTIDEKLMR", 10)      # the change is at M, not D/N
    loc = localize_site(spectrum_graph_ladder(rows, m), rows, "isoasp")
    assert any("no D/N residue" in n for n in loc["notes"])


def test_auto_mode_follows_the_ms1_family():
    assert choose_mode("auto", [{"feature_id": 1}])[0] == "isoasp"
    assert choose_mode("auto", [])[0] == "epimer"
    assert choose_mode("any", [{"feature_id": 1}]) == ("any", "set by the user")


def test_identical_species_are_not_localisable():
    rows, m = pair_fragments("GVDAPLKSER", 3, effect=0.0)
    loc = localize_site(spectrum_graph_ladder(rows, m), rows, "epimer")
    assert loc["confidence"] == "not localisable"


def test_chance_ladder_through_noise_is_capped_at_low():
    rng = np.random.default_rng(0)
    rows = [{"mz": m, "charge": None, "rel_a": r, "rel_b": r, "log2_ratio": float(lr),
             "se": 0.1, "presence": "both", "changed": abs(lr) > 1}
            for m, r, lr in zip(np.sort(rng.uniform(150, 1800, 150)),
                                rng.uniform(0.002, 0.05, 150), rng.normal(0, 1.2, 150))]
    ladder = spectrum_graph_ladder(rows, 2400.0)
    assert ladder["complementary_fraction"] < 0.2
    assert localize_site(ladder, rows, "epimer")["confidence"] in ("low", "not localisable")


def test_too_few_ladder_fragments():
    rows = [{"mz": 300.0, "charge": 1, "rel_a": 0.5, "rel_b": 0.5, "log2_ratio": 0.0, "se": 0.1,
             "presence": "both", "changed": False}]
    loc = localize_site(spectrum_graph_ladder(rows, 1000.0), rows, "epimer")
    assert loc["confidence"] == "not localisable"


def test_known_sequence_ladder_gives_the_same_site():
    rows, m = pair_fragments("GVDAPLKSER", 3)
    loc = localize_site(sequence_ladder("GVDAPLKSER", "", rows, m), rows, "epimer")
    assert loc["bracket"]["residue_index"] == [3] and loc["confidence"] == "high"


# ---- de novo import --------------------------------------------------------------------------


@pytest.mark.parametrize("text,peptide,mods", [
    ("PEPM(+15.99)K", "PEPMK", "4:+15.9900"),
    ("PEPM+15.995K", "PEPMK", "4:+15.9950"),
    ("PEPM[Oxidation]K", "PEPMK", "4:+15.9949"),
    ("+42.011PEPK", "PEPK", "0:+42.0110"),
    ("[Acetyl]-PEPK", "PEPK", "0:+42.0106"),
])
def test_parse_denovo_sequences(text, peptide, mods):
    assert parse_denovo_sequence(text) == (peptide, mods)


def test_readers(tmp_path):
    peaks = tmp_path / "de novo peptides.csv"
    peaks.write_text("Scan,Peptide,ALC (%),m/z,z,RT,1/k0\n"
                     "F1:12,GVDAPLKSER,92,544.28,2,3.2,0.90\n", encoding="utf-8")
    df = read_denovo(peaks)
    assert df.attrs["engine"] == "peaks"
    assert df.loc[0, "scan"] == 12 and df.loc[0, "score"] == pytest.approx(0.92)
    mztab = tmp_path / "casanovo.mztab"
    mztab.write_text("MTD\tmzTab-version\t1.0.0\n"
                     "PSH\tsequence\tPSM_ID\tsearch_engine_score[1]\tcharge\t"
                     "exp_mass_to_charge\tretention_time\tspectra_ref\n"
                     "PSM\tGVDAPM+15.995KSER\t0\t0.81\t2\t552.27\tnull\tms_run[1]:index=7\n",
                     encoding="utf-8")
    df = read_denovo(mztab)
    assert df.attrs["engine"] == "casanovo"
    assert df.loc[0, "peptide"] == "GVDAPMKSER" and df.loc[0, "mods"] == "6:+15.9950"
    assert df.loc[0, "scan"] == 7


SEQ = "GVDAPLKSER"
MASS = sequence_mass(SEQ, "")
ROW = {"mono_mz": MASS / 2 + PROTON, "charge": 2, "neutral_mass": MASS,
       "species_a": {"rt_start": 1.9, "rt_end": 2.1, "mobility": 0.9},
       "species_b": {"rt_start": 3.1, "rt_end": 3.3, "mobility": 0.903},
       "isomerization_family": []}
MSMS = {"a": {"spectra": [{"precursor_id": 5}]}, "b": {"spectra": [{"precursor_id": 9}]}}
PRECURSORS = pd.DataFrame({"precursor_id": [5, 9], "mz_monoisotopic": [ROW["mono_mz"]] * 2,
                           "mz_largest": [ROW["mono_mz"]] * 2})


def _denovo(rows):
    return pd.DataFrame(rows, columns=["engine", "spectrum_ref", "scan", "peptide", "mods",
                                       "sequence_text", "charge", "precursor_mz", "rt",
                                       "mobility", "score", "score_raw"])


def test_match_by_precursor_id_and_by_position():
    by_id = _denovo([("peaks-denovo", "9", 9, "GVDAPLKSER", "", "GVDAPLKSER", 2,
                      ROW["mono_mz"], np.nan, np.nan, 0.9, 90)])
    hit = match_denovo(by_id, ROW, MSMS, PRECURSORS)
    assert hit["side"] == "b" and hit["peptide"] == SEQ
    by_pos = _denovo([("casanovo", "x", np.nan, "GVDAPIKSER", "", "GVDAPIKSER", 2,
                       ROW["mono_mz"], 2.0, np.nan, 0.7, 0.7)])
    assert match_denovo(by_pos, ROW, MSMS, PRECURSORS)["side"] == "a"
    wrong_mass = _denovo([("peaks-denovo", "9", 9, "GVDAPLKSEK", "", "GVDAPLKSEK", 2,
                           ROW["mono_mz"], np.nan, np.nan, 0.9, 90)])
    assert "none matches" in match_denovo(wrong_mass, ROW, MSMS, PRECURSORS)["note"]
    low = _denovo([("peaks-denovo", "9", 9, SEQ, "", SEQ, 2, ROW["mono_mz"], np.nan, np.nan,
                    0.2, 20)])
    assert match_denovo(low, ROW, MSMS, PRECURSORS) is None


def test_imported_sequence_is_used_when_consistent_with_tags():
    rows, m = pair_fragments(SEQ, 3)
    hit = {"peptide": SEQ, "mods": "", "sequence_text": SEQ, "engine": "peaks-denovo",
           "score": 0.9}
    loc = localize_candidate(ROW, rows, hit, DenovoConfig())
    assert loc["ladder"]["source"] == "de novo (peaks-denovo)"
    assert loc["denovo"]["consistent"] is True and loc["bracket"]["residue_index"] == [3]
    wrong = dict(hit, peptide="KSERGVDAPL", sequence_text="KSERGVDAPL")
    loc = localize_candidate(ROW, rows, wrong, DenovoConfig())
    assert loc["ladder"]["source"] == "spectrum graph"
    assert any("disagrees" in n for n in loc["notes"])


def test_tags_consistent():
    pep = sequence_mass("PE", "") - sequence_mass("", "")       # prefix mass of "PE"
    assert tags_consistent([], "PEPTIDE") is None
    assert tags_consistent([{"tag": ["P", "T", "L"], "start": pep}], "PEPTIDE") is True  # I = L
    assert tags_consistent([{"tag": ["P", "T", "L"], "start": pep + 57}], "PEPTIDE") is False
    assert tags_consistent([{"tag": ["W", "W", "W"], "start": 0.0}], "PEPTIDE") is False
