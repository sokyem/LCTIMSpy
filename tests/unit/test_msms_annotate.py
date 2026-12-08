"""Fragment annotation of an MS/MS spectrum (core.quant.msms.annotate)."""

import numpy as np
import pytest

from LCTIMSpy.core.chem import NEUTRON, PROTON, fragment_ions, parse_peptide
from LCTIMSpy.core.quant.msms import AnnotationSettings, annotate, peptide_of

PEP = parse_peptide("PEPT[+79.966]IDEK")


def _ion(label):
    ions = fragment_ions(PEP, ("b", "y"), (1, 2), ("H2O",))
    return next(i for i in ions if i.label == label)


def _spectrum(peaks):
    mz, it = zip(*peaks)
    return np.array(mz), np.array(it)


def test_labels_ions_with_their_ppm_error():
    y3, b4, y5pp = _ion("y3+"), _ion("b4+"), _ion("y5++")
    mz, it = _spectrum([(y3.mz * (1 + 5e-6), 1000.0), (b4.mz * (1 - 8e-6), 500.0), (y5pp.mz, 300.0), (432.1, 200.0)])
    a = annotate(mz, it, PEP, 600.0, 2)
    by = {p["label"]: p for p in a["peaks"] if p["label"]}
    assert set(by) == {"y3+", "b4+", "y5++"}
    assert by["y3+"]["ppm"] == pytest.approx(5, abs=0.01)
    assert by["b4+"]["ppm"] == pytest.approx(-8, abs=0.01)
    # The phospho-Thr is inside b4: its mass counts.
    assert by["b4+"]["theo_mz"] == pytest.approx(b4.mz)
    assert a["summary"]["n_annotated"] == 3
    assert a["summary"]["explained_fraction"] == pytest.approx(1800 / 2000)
    assert a["summary"]["series"] == {"b": [4], "y": [3, 5]}
    # Cleavage sites of the 8 residues: b4 -> 4, y3 -> 8-3 = 5, y5 -> 3
    assert a["summary"]["cleavage_sites"] == [3, 4, 5] and a["summary"]["n_sites"] == 7
    assert a["residues"][3] == {"aa": "T", "mods": ["+79.97"]}


def test_outside_tolerance_and_most_intense_peak_wins():
    y3 = _ion("y3+")
    mz, it = _spectrum([(y3.mz * (1 + 30e-6), 1000.0), (y3.mz * (1 + 2e-6), 50.0), (y3.mz * (1 - 3e-6), 80.0)])
    a = annotate(mz, it, PEP, 600.0, 2, AnnotationSettings(tol_ppm=10, tol_da_floor=0.0))
    labels = [p["label"] for p in a["peaks"]]
    assert labels.count("y3+") == 1
    assert a["peaks"][labels.index("y3+")]["intensity"] == 80.0
    ion = next(i for i in a["ions"] if i["label"] == "y3+")
    assert a["peaks"][ion["peak"]]["intensity"] == 80.0


def test_preferred_label_and_alternatives():
    # A peak that is both an unmodified ion and another ion minus water: the plain ion wins.
    b4 = _ion("b4+")
    a = annotate([b4.mz], [100.0], PEP, 600.0, 2, AnnotationSettings(losses=("H2O",)))
    assert a["peaks"][0]["label"] == "b4+" and a["peaks"][0]["loss"] is None
    loss = _ion("b4-H2O+")
    a = annotate([loss.mz], [100.0], PEP, 600.0, 2, AnnotationSettings(losses=("H2O",)))
    assert a["peaks"][0]["label"] == "b4-H2O+" and a["peaks"][0]["loss"] == "H2O"


def test_isotopes_and_precursor_region_are_not_unexplained():
    y3, y5pp = _ion("y3+"), _ion("y5++")
    pre = 600.0
    mz, it = _spectrum([(y3.mz, 1000.0), (y3.mz + NEUTRON, 400.0), (y3.mz + 2 * NEUTRON, 100.0),
                        (y5pp.mz, 500.0), (y5pp.mz + NEUTRON / 2, 200.0),
                        (pre + 0.3, 900.0), (700.0, 100.0)])
    a = annotate(mz, it, PEP, pre, 2, isolation_mz=pre, isolation_width=2.0)
    p = {round(x["mz"], 3): x for x in a["peaks"]}
    assert p[round(y3.mz + NEUTRON, 3)]["isotope_of"] == list(p).index(round(y3.mz, 3))
    assert p[round(y3.mz + 2 * NEUTRON, 3)]["isotope_of"] == list(p).index(round(y3.mz, 3))
    assert p[round(y5pp.mz + NEUTRON / 2, 3)]["isotope_of"] is not None
    assert p[round(pre + 0.3, 3)]["precursor_region"] is True
    # Explained: everything but the 700 peak, out of all fragment peaks (precursor region left out).
    assert a["summary"]["explained_fraction"] == pytest.approx(2200 / 2300)


def test_precursor_ions_are_labelled():
    neutral = PEP.neutral_mass
    mz2 = (neutral + 2 * PROTON) / 2
    a = annotate([mz2, (neutral + PROTON)], [100.0, 50.0], PEP, mz2, 2)
    assert [x["label"] for x in a["peaks"]] == ["[M+2H]++", "[M+1H]+"]


def test_without_a_peptide_peaks_are_unlabelled():
    a = annotate([200.0, 300.0], [1.0, 2.0], None, 500.0, 2)
    assert [p["label"] for p in a["peaks"]] == [None, None] and a["residues"] == []
    assert peptide_of("PEPT[nonsense]IDE") is None and peptide_of(None) is None
    assert annotate([], [], PEP, 500.0, 2)["peaks"] == []


def test_fragment_charge_is_capped_at_the_precursor_charge():
    a = annotate([100.0], [1.0], PEP, 1000.0, 1, AnnotationSettings(max_charge=3))
    assert {i["charge"] for i in a["ions"] if i["ion_type"] != "M"} == {1}
