import itertools
import math

import numpy as np
import pytest
from pyteomics import mass

from LCTIMSpy.core import ccs, chem, isotopes
from LCTIMSpy.core.sdk import probe_sdk

# ---- peptides ---------------------------------------------------------------------------


def test_plain_peptide_matches_pyteomics():
    p = chem.parse_peptide("PEPTIDE")
    assert p.neutral_mass == pytest.approx(mass.calculate_mass(sequence="PEPTIDE"), abs=1e-9)
    assert chem.precursor_mz(p.neutral_mass, 2) == pytest.approx(
        mass.calculate_mass(sequence="PEPTIDE", charge=2), abs=1e-6)


@pytest.mark.parametrize("text, residues, delta", [
    ("PEPM[Oxidation]TIDE", "PEPMTIDE", 15.994915),
    ("PEPM[Oxidation (M)]TIDE", "PEPMTIDE", 15.994915),
    ("PEPT[+79.966331]IDE", "PEPTIDE", 79.966331),
    ("Ac-PEPTIDE", "PEPTIDE", 42.010565),
    ("[+42.010565]-PEPTIDE", "PEPTIDE", 42.010565),
    ("PEPTIDE-NH2", "PEPTIDE", -0.984016),
    ("PEPTIDE(-0.98)", "PEPTIDE", -0.984016),         # legacy suffix, snapped to Amidated
    ("PEPTIDE-[-0.98]", "PEPTIDE", -0.984016),
])
def test_modifications(text, residues, delta):
    p = chem.parse_peptide(text)
    assert p.residues == residues
    assert p.neutral_mass - mass.calculate_mass(sequence=residues) == pytest.approx(delta, abs=2e-6)


def test_two_decimal_number_is_snapped_and_reported():
    p = chem.parse_peptide("ACDEF(-0.98)")
    assert p.mods[0].name == "Amidated"
    assert "Amidated" in p.notes[0]
    # More decimals are taken literally.
    assert chem.parse_peptide("ACDEF[-0.9801]").mods[0].name is None


def test_isomer_labels_have_no_mass_but_tell_isomers_apart():
    a = chem.parse_peptide("VYPNGA")
    b = chem.parse_peptide("VYPN[isoAsp]GA")
    assert a.neutral_mass == pytest.approx(b.neutral_mass, abs=1e-9)
    assert b.isomer_labels == ("isoAsp4",)
    assert b.display() == "VYPN[isoAsp]GA"
    assert chem.parse_peptide("VYPD[D-Asp]GA").isomer_labels == ("D-Asp4",)


@pytest.mark.parametrize("bad", ["", "PEPTIDEX", "PEP[Frobnicated]TIDE", "pep", "[+1]"])
def test_bad_peptides_raise(bad):
    with pytest.raises(chem.UnknownModification):
        chem.parse_peptide(bad)


def test_peptide_composition_includes_mods_or_is_unknown():
    assert chem.parse_peptide("PEPM[Oxidation]TIDE").composition["O"] == \
        mass.Composition(sequence="PEPMTIDE")["O"] + 1
    assert chem.parse_peptide("PEPT[+1.2345]IDE").composition is None


# ---- formulas, adducts, fragments ---------------------------------------------------------

def test_formula_and_adducts():
    comp = chem.parse_formula("C6H12O6")
    m = chem.composition_mass(comp)
    assert m == pytest.approx(180.063388, abs=1e-5)
    assert chem.precursor_mz(m, 1, "[M+H]") == pytest.approx(181.070665, abs=1e-5)
    assert chem.precursor_mz(m, 1, "[M+Na]") == pytest.approx(203.052609, abs=1e-5)
    assert chem.precursor_mz(m, 1, "[M-H]") == pytest.approx(179.056112, abs=1e-5)
    assert chem.ion_composition(comp, 1, "[M+Na]")["Na"] == 1
    with pytest.raises(ValueError):
        chem.parse_formula("C6Xx12")
    with pytest.raises(ValueError):
        chem.precursor_mz(m, 0)


@pytest.mark.parametrize("ion, sub", [("b", "PE"), ("a", "PE"), ("c", "PE"), ("y", "IDE")])
def test_fragments_match_pyteomics(ion, sub):
    frags = {f.label: f.mz for f in chem.fragment_ions(chem.parse_peptide("PEPTIDE"), (ion,), (1, 2))}
    k = len(sub)
    assert frags[f"{ion}{k}+"] == pytest.approx(mass.calculate_mass(sequence=sub, ion_type=ion, charge=1), abs=1e-6)
    assert frags[f"{ion}{k}++"] == pytest.approx(mass.calculate_mass(sequence=sub, ion_type=ion, charge=2), abs=1e-6)


def test_z_dot_losses_and_terminal_mods():
    pep = chem.parse_peptide("PEPTIDE")
    z = {f.label: f.mz for f in chem.fragment_ions(pep, ("z",), (1,))}
    # z-dot (z+1) = pyteomics' z + H
    assert z["z3+"] == pytest.approx(mass.calculate_mass(sequence="IDE", ion_type="z", charge=1)
                                     + mass.nist_mass["H"][0][0], abs=1e-6)
    loss = {f.label: f.mz for f in chem.fragment_ions(pep, ("y",), (1,), ("H2O",))}
    assert loss["y3+"] - loss["y3-H2O+"] == pytest.approx(chem.WATER, abs=1e-9)
    # A C-terminal mod moves y ions, not b ions.
    amid = {f.label: f.mz for f in chem.fragment_ions(chem.parse_peptide("PEPTIDE-NH2"), ("b", "y"), (1,))}
    plain = {f.label: f.mz for f in chem.fragment_ions(pep, ("b", "y"), (1,))}
    assert amid["b3+"] == pytest.approx(plain["b3+"])
    assert amid["y3+"] - plain["y3+"] == pytest.approx(-0.984016, abs=1e-5)


# ---- isotopes ---------------------------------------------------------------------------

def _brute_force(comp: dict, n: int) -> np.ndarray:
    """Exact multinomial enumeration over every isotope with nonzero abundance."""
    dist = {0: 1.0}
    for el, count in comp.items():
        table = mass.nist_mass[el]
        mono = table[0][0]
        a0 = next(a for a, (m, _) in table.items() if a and abs(m - mono) < 1e-6)
        iso = [(a - a0, ab) for a, (_, ab) in table.items() if a and ab > 0]
        el_d: dict[int, float] = {}
        for combo in itertools.combinations_with_replacement(range(len(iso)), count):
            cnt = [combo.count(i) for i in range(len(iso))]
            ways = math.factorial(count)
            for c in cnt:
                ways //= math.factorial(c)
            pr = ways * math.prod(iso[i][1] ** cnt[i] for i in range(len(iso)))
            off = sum(iso[i][0] * cnt[i] for i in range(len(iso)))
            el_d[off] = el_d.get(off, 0.0) + pr
        new: dict[int, float] = {}
        for o1, p1 in dist.items():
            for o2, p2 in el_d.items():
                new[o1 + o2] = new.get(o1 + o2, 0.0) + p1 * p2
        dist = new
    return np.array([dist.get(k, 0.0) for k in range(n)])


@pytest.mark.parametrize("formula", ["H2O", "CH4S", "C2H3Cl3", "C3H7NO2S", "C6H12O6", "C10H16N5O13P3"])
def test_isotope_distribution_is_exact(formula):
    comp = chem.parse_formula(formula)
    np.testing.assert_allclose(isotopes.isotope_distribution(comp, 4), _brute_force(comp, 4), atol=1e-12)


def test_isotope_pattern_and_averagine():
    pep = chem.parse_peptide("VYPNGAGVK")
    exact = isotopes.isotope_pattern(4, composition=pep.composition)
    approx = isotopes.isotope_pattern(4, neutral_mass=pep.neutral_mass)
    assert exact[0] == 1.0
    np.testing.assert_allclose(exact, approx, atol=0.05)     # averagine is close for peptides
    np.testing.assert_allclose(isotopes.averagine_pattern(pep.neutral_mass, 4), exact, atol=0.05)
    # Heavier molecules move intensity to M+1 and beyond: at 3 kDa, M+1 is the top peak.
    heavy = isotopes.isotope_pattern(3, neutral_mass=3000)
    assert heavy[1] == 1.0 and heavy[0] < 1.0
    with pytest.raises(ValueError):
        isotopes.isotope_distribution({"C": -1})


def test_idotp():
    expected = isotopes.isotope_pattern(4, neutral_mass=1500)
    assert isotopes.idotp(expected * 1234.5, expected) == pytest.approx(1.0)
    assert isotopes.idotp(expected[::-1], expected) < 0.9
    assert isotopes.idotp([1, 0, 0, 0], expected) < isotopes.idotp(expected * 0.9 + 0.01, expected)
    assert math.isnan(isotopes.idotp([0, 0, 0], expected))


# ---- CCS ----------------------------------------------------------------------------------

def test_ccs_round_trip_and_scaling():
    v = ccs.ccs_from_inv_k0(0.9915, 622.0290, 1)
    assert ccs.inv_k0_from_ccs(v, 622.0290, 1) == pytest.approx(0.9915, rel=1e-12)
    arr = ccs.ccs_from_inv_k0(np.array([0.9, 1.0]), np.array([500.0, 500.0]), 2)
    assert arr[1] / arr[0] == pytest.approx(1.0 / 0.9)
    # Doubling the charge at the same m/z and 1/K0 roughly doubles the CCS (heavier ion: slightly less).
    assert 1.9 < ccs.ccs_from_inv_k0(0.9123, 500.25, 2) / ccs.ccs_from_inv_k0(0.9123, 500.25, 1) < 2.0


def test_ccs_tune_mix():
    """Agilent tune-mix ions at their timsTOF 1/K0 give their drift-tube N2 CCS
    (Stow et al. 2017: 202.96, 243.64, 282.20 Å²) to within 0.1%."""
    for mz, inv_k0, dtccs in [(622.0290, 0.9915, 202.96), (922.0098, 1.1986, 243.64), (1221.9906, 1.3934, 282.20)]:
        assert ccs.ccs_from_inv_k0(inv_k0, mz, 1) == pytest.approx(dtccs, rel=1e-3)


@pytest.mark.skipif(not probe_sdk().available, reason="Bruker SDK not installed")
def test_ccs_matches_bruker_sdk():
    import ctypes

    fn = ctypes.CDLL(probe_sdk().path).tims_oneoverk0_to_ccs_for_mz
    fn.restype = ctypes.c_double
    fn.argtypes = [ctypes.c_double, ctypes.c_int32, ctypes.c_double]
    for inv_k0, z, mz in [(0.9915, 1, 622.029), (0.9123, 2, 500.25), (1.3934, 1, 1221.9906), (0.75, 3, 700.4)]:
        assert ccs.ccs_from_inv_k0(inv_k0, mz, z) == pytest.approx(fn(inv_k0, z, mz), rel=1e-6)
