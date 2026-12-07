"""Masses for the target tree: peptides with modifications, formulas, adducts, fragments.

One home for the physical constants (``PROTON``, ``NEUTRON``) that the discovery
modules used to define separately.

Peptide notation (the one the target tree accepts, close to Skyline's)::

    PEPT[+79.966]IDE         mass delta after a residue
    PEPM[Oxidation]IDE       a named modification (see MODIFICATIONS)
    VYP[isoAsp]...           zero-mass names mark isomers (isoAsp, D-Asp, ...)
    Ac-PEPTIDE / [+42.01]-PEPTIDE / PEPTIDE-NH2 / PEPTIDE-[-0.98]
    PEPTIDE(-0.98)           the legacy amidation suffix: (...) works like [...]

Numbers with at most two decimals that match a named modification within
0.005 Da are read as that modification (``-0.98`` -> Amidated, -0.984016), and
the parse reports it, so a typed approximation never costs ppm accuracy silently.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from pyteomics import mass

PROTON = 1.007276466812
NEUTRON = 1.0033548378            # 13C - 12C, the dominant isotope spacing
ELECTRON = 0.000548579909
WATER = mass.calculate_mass(formula="H2O")
AMMONIA = mass.calculate_mass(formula="NH3")
CO = mass.calculate_mass(formula="CO")


class UnknownModification(ValueError):
    """A modification or residue without a defined mass."""


@dataclass(frozen=True)
class ModDef:
    name: str
    delta: float
    composition: dict[str, int] | None
    isomer: bool = False              # zero-mass label that tells isomers apart


def _md(name: str, formula_delta: dict[str, int], isomer: bool = False) -> ModDef:
    delta = sum(n * mass.nist_mass[el][0][0] for el, n in formula_delta.items())
    return ModDef(name, delta, dict(formula_delta), isomer)


MODIFICATIONS: dict[str, ModDef] = {m.name.lower(): m for m in [
    _md("Oxidation", {"O": 1}),
    _md("Carbamidomethyl", {"C": 2, "H": 3, "N": 1, "O": 1}),
    _md("Phospho", {"H": 1, "O": 3, "P": 1}),
    _md("Acetyl", {"C": 2, "H": 2, "O": 1}),
    _md("Amidated", {"H": 1, "N": 1, "O": -1}),
    _md("Deamidated", {"H": -1, "N": -1, "O": 1}),
    _md("Methyl", {"C": 1, "H": 2}),
    _md("Dimethyl", {"C": 2, "H": 4}),
    _md("Succinimide", {"H": -2, "O": -1}),
    _md("Gln->pyro-Glu", {"H": -3, "N": -1}),
    _md("Glu->pyro-Glu", {"H": -2, "O": -1}),
    _md("isoAsp", {}, isomer=True),
    _md("D-Asp", {}, isomer=True),
    _md("isoGlu", {}, isomer=True),
    _md("D-amino acid", {}, isomer=True),
]}
_ALIASES = {"isod": "isoasp", "isoaspartate": "isoasp", "isoaspartyl": "isoasp", "d-aspartate": "d-asp",
            "dasp": "d-asp", "amidation": "amidated", "nh2": "amidated", "ac": "acetyl",
            "cam": "carbamidomethyl", "ox": "oxidation", "phos": "phospho", "deamidation": "deamidated"}


def lookup_mod(name: str) -> ModDef:
    key = re.sub(r"\s*\(.*\)\s*$", "", name.strip()).lower()   # "Oxidation (M)" -> "oxidation"
    key = _ALIASES.get(key, key)
    if key not in MODIFICATIONS:
        raise UnknownModification(f"unknown modification {name!r}; use a mass like [+15.995] "
                                  f"or one of: {', '.join(m.name for m in MODIFICATIONS.values())}")
    return MODIFICATIONS[key]


@dataclass(frozen=True)
class Mod:
    position: int                    # 0 = N-terminus, 1..n = residue, n+1 = C-terminus
    delta: float
    name: str | None = None
    composition: dict[str, int] | None = None
    isomer: bool = False


@dataclass(frozen=True)
class Peptide:
    residues: str
    mods: tuple[Mod, ...] = ()
    notes: tuple[str, ...] = field(default=(), compare=False)

    @property
    def deltas(self) -> np.ndarray:
        """Mass added at positions 0..n+1."""
        out = np.zeros(len(self.residues) + 2)
        for m in self.mods:
            out[m.position] += m.delta
        return out

    @property
    def neutral_mass(self) -> float:
        return float(mass.calculate_mass(sequence=self.residues) + self.deltas.sum())

    @property
    def composition(self) -> dict[str, int] | None:
        """Elemental composition, or None if a modification is a bare mass."""
        comp = dict(mass.Composition(sequence=self.residues))
        for m in self.mods:
            if m.composition is None:
                return None
            for el, n in m.composition.items():
                comp[el] = comp.get(el, 0) + n
        return {el: n for el, n in comp.items() if n}

    @property
    def isomer_labels(self) -> tuple[str, ...]:
        return tuple(f"{m.name}{m.position}" for m in self.mods if m.isomer)

    @property
    def canonical_mods(self) -> str:
        """The ``discovery`` canonical string ("3:+14.02;12:-0.98"), zero-mass mods dropped."""
        return ";".join(f"{m.position}:{m.delta:+.6f}" for m in self.mods if m.delta)

    def display(self) -> str:
        n = len(self.residues)
        out = []
        for i in range(n + 2):
            here = [m for m in self.mods if m.position == i]
            tag = "".join(f"[{m.name or f'{m.delta:+.4f}'}]" for m in here)
            if i == 0:
                out.append(f"{tag}-" if tag else "")
            elif i == n + 1:
                out.append(f"-{tag}" if tag else "")
            else:
                out.append(self.residues[i - 1] + tag)
        return "".join(out)


_NUM = re.compile(r"^[+-]?\d+(\.\d+)?$")


def _mod(text: str, position: int, notes: list[str]) -> Mod:
    text = text.strip()
    if _NUM.match(text):
        delta = float(text)
        decimals = len(text.split(".")[1]) if "." in text else 0
        if decimals <= 2:
            near = [m for m in MODIFICATIONS.values() if m.delta and abs(m.delta - delta) <= 0.005]
            if len(near) == 1:
                notes.append(f"{text} read as {near[0].name} ({near[0].delta:+.6f})")
                return Mod(position, near[0].delta, near[0].name, near[0].composition, near[0].isomer)
        return Mod(position, delta)
    d = lookup_mod(text)
    return Mod(position, d.delta, d.name, d.composition, d.isomer)


def _is_mod_name(word: str) -> bool:
    try:
        lookup_mod(word)
        return True
    except UnknownModification:
        return False


_TOKEN = re.compile(r"\[([^\]]*)\]|\(([^)]*)\)")


def parse_peptide(text: str) -> Peptide:
    """Parse the peptide notation above. Raises UnknownModification on bad input."""
    s = re.sub(r"\s+", "", text)
    if not s:
        raise UnknownModification("empty peptide")
    notes: list[str] = []
    nterm: list[str] = []
    cterm: list[str] = []
    # Terminal modifications: "Ac-", "[+42.01]-", "-NH2", "-[-0.98]". A bare word
    # counts only if it names a modification, so "PEPTIDE-NH2" is not an N-term "PEPTIDE".
    m = re.match(r"^(?:\[([^\]]+)\]|([A-Za-z][A-Za-z0-9]*))-", s)
    if m and (m.group(1) is not None or _is_mod_name(m.group(2))):
        nterm.append(m.group(1) if m.group(1) is not None else m.group(2))
        s = s[m.end():]
    m = re.search(r"-(?:\[([^\]]+)\]|([A-Za-z][A-Za-z0-9]*))$", s)
    if m and (m.group(1) is not None or _is_mod_name(m.group(2))):
        cterm.append(m.group(1) if m.group(1) is not None else m.group(2))
        s = s[:m.start()]
    residues: list[str] = []
    pending: list[tuple[int, str]] = []
    i = 0
    while i < len(s):
        c = s[i]
        if c.isalpha() and c.isupper():
            residues.append(c)
            i += 1
            continue
        t = _TOKEN.match(s, i)
        if t and residues:
            pending.append((len(residues), t.group(1) if t.group(1) is not None else t.group(2)))
            i = t.end()
            continue
        raise UnknownModification(f"cannot read {s[i:]!r} in {text!r}")
    seq = "".join(residues)
    unknown = sorted({r for r in seq if r not in mass.std_aa_mass})
    if unknown:
        raise UnknownModification(f"residue(s) {', '.join(unknown)} in {text!r} have no defined mass")
    mods = [_mod(t, 0, notes) for t in nterm]
    mods += [_mod(t, pos, notes) for pos, t in pending]
    mods += [_mod(t, len(seq) + 1, notes) for t in cterm]
    return Peptide(seq, tuple(mods), tuple(notes))


# ---- formulas and adducts ---------------------------------------------------------------

def parse_formula(formula: str) -> dict[str, int]:
    """Elemental composition of a formula like "C6H12O6" (pyteomics syntax)."""
    try:
        comp = dict(mass.Composition(formula=re.sub(r"\s+", "", formula)))
    except Exception as exc:  # pyteomics raises PyteomicsError
        raise ValueError(f"cannot read formula {formula!r}: {exc}") from exc
    if not comp or any(n < 0 for n in comp.values()):
        raise ValueError(f"cannot read formula {formula!r}")
    unknown = [el for el in comp if el not in mass.nist_mass]
    if unknown:
        raise ValueError(f"unknown element(s) {', '.join(unknown)} in {formula!r}")
    return comp


def composition_mass(comp: dict[str, int]) -> float:
    return float(sum(n * mass.nist_mass[el][0][0] for el, n in comp.items()))


@dataclass(frozen=True)
class Adduct:
    name: str                 # "[M+H]"
    carrier_mass: float       # mass added per charge (negative for deprotonation)
    composition: dict[str, int]
    polarity: int = 1


def _carrier(formula: str) -> float:
    return composition_mass(parse_formula(formula)) - ELECTRON


ADDUCTS: dict[str, Adduct] = {a.name: a for a in [
    Adduct("[M+H]", PROTON, {"H": 1}),
    Adduct("[M+Na]", _carrier("Na"), {"Na": 1}),
    Adduct("[M+K]", _carrier("K"), {"K": 1}),
    Adduct("[M+NH4]", _carrier("NH4"), {"N": 1, "H": 4}),
    Adduct("[M-H]", -PROTON, {"H": -1}, polarity=-1),
]}


def adduct(name: str) -> Adduct:
    key = name.strip()
    if key not in ADDUCTS:
        raise ValueError(f"unknown adduct {name!r}; one of {', '.join(ADDUCTS)}")
    return ADDUCTS[key]


def precursor_mz(neutral_mass: float, charge: int, adduct_name: str = "[M+H]") -> float:
    """m/z of [M + z carriers] (every charge carried by the same adduct ion)."""
    if charge < 1:
        raise ValueError("charge must be >= 1 (polarity comes from the adduct)")
    a = adduct(adduct_name)
    return (neutral_mass + charge * a.carrier_mass) / charge


def ion_composition(comp: dict[str, int], charge: int, adduct_name: str = "[M+H]") -> dict[str, int]:
    """Composition of the charged ion, for its isotope pattern."""
    out = dict(comp)
    for el, n in adduct(adduct_name).composition.items():
        out[el] = out.get(el, 0) + n * charge
    return {el: n for el, n in out.items() if n}


# ---- fragments ----------------------------------------------------------------------------

# Neutral mass offsets of each ion type from the b (N-terminal) or y (C-terminal) series.
_ION_OFFSET = {"a": -CO, "b": 0.0, "c": AMMONIA, "x": CO - 2 * mass.nist_mass["H"][0][0],
               "y": 0.0, "z": -AMMONIA + mass.nist_mass["H"][0][0]}   # z = z-dot (z+1)
LOSSES = {"H2O": WATER, "NH3": AMMONIA}


@dataclass(frozen=True)
class FragmentIon:
    ion_type: str
    ordinal: int
    charge: int
    mz: float
    loss: str | None = None

    @property
    def label(self) -> str:
        loss = f"-{self.loss}" if self.loss else ""
        return f"{self.ion_type}{self.ordinal}{loss}{'+' * self.charge}"


def fragment_ions(peptide: Peptide, ion_types=("b", "y"), charges=(1,), losses=()) -> list[FragmentIon]:
    """Fragment ions of ``peptide`` (modifications included), ordinals 1..n-1."""
    aa = mass.std_aa_mass
    d = peptide.deltas
    res = np.array([aa[r] for r in peptide.residues]) + d[1:-1]
    n = len(res)
    if n < 2:
        return []
    b = np.cumsum(res)[:-1] + d[0]                    # neutral b-type residue sums, b1..b(n-1)
    y = np.cumsum(res[::-1])[:-1] + WATER + d[-1]     # y1..y(n-1)
    out: list[FragmentIon] = []
    for t in ion_types:
        if t not in _ION_OFFSET:
            raise ValueError(f"unknown ion type {t!r}")
        base = (b if t in "abc" else y) + _ION_OFFSET[t]
        for z in charges:
            for loss in (None, *losses):
                shift = LOSSES[loss] if loss else 0.0
                for k, m in enumerate(base, start=1):
                    out.append(FragmentIon(t, k, z, float((m - shift + z * PROTON) / z), loss))
    return out
