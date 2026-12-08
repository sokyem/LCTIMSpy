"""Isotope patterns (from a composition, or averagine) and the isotope dot product.

Patterns are binned by nominal mass offset from the monoisotopic peak (M, M+1,
M+2, ...), which is what a timsTOF resolves for peptides and small molecules:
the fine structure inside one nominal peak (13C vs 15N vs 2H) is far narrower
than the instrument's peak width.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import lru_cache

import numpy as np
from pyteomics import mass

# Expected number of +1 Da heavy atoms per Da of averagine peptide
# (C 4.9384, H 7.7583, N 1.3577, O 1.4773, S 0.0417 per 111.1254 Da).
AVERAGINE_LAMBDA_PER_DA = 0.000536
AVERAGINE = {"C": 4.9384, "H": 7.7583, "N": 1.3577, "O": 1.4773, "S": 0.0417}
AVERAGINE_MASS = 111.1254

_LO = -4          # keep offsets down to M-4 (Fe, Cr, ... have isotopes lighter than the "mono")


def averagine_pattern(neutral_mass: float, n: int = 5) -> np.ndarray:
    """Relative isotope intensities (Poisson approximation), normalized to max = 1."""
    lam = AVERAGINE_LAMBDA_PER_DA * neutral_mass
    p = np.array([math.exp(-lam) * lam**k / math.factorial(k) for k in range(n)])
    return p / p.max()


def averagine_composition(neutral_mass: float) -> dict[str, int]:
    """Whole-number averagine composition for a mass (H takes up the rounding)."""
    units = neutral_mass / AVERAGINE_MASS
    comp = {el: int(round(v * units)) for el, v in AVERAGINE.items()}
    h = mass.nist_mass["H"][0][0]
    rest = neutral_mass - sum(n * mass.nist_mass[el][0][0] for el, n in comp.items())
    comp["H"] = max(0, comp["H"] + int(round(rest / h)))
    return {el: n for el, n in comp.items() if n}


@lru_cache(maxsize=None)
def _element(el: str) -> np.ndarray:
    """Abundance per nominal offset from the monoisotopic isotope, offsets _LO.. ."""
    table = mass.nist_mass[el]
    mono_mass = table[0][0]
    mono_a = next(a for a, (m, _) in table.items() if a and abs(m - mono_mass) < 1e-6)
    offs = {a - mono_a: ab for a, (_, ab) in table.items() if a and ab > 0}
    hi = max(offs)
    out = np.zeros(hi - _LO + 1)
    for o, ab in offs.items():
        if o >= _LO:
            out[o - _LO] += ab
    return out


def _mul(a: np.ndarray, b: np.ndarray, size: int) -> np.ndarray:
    """Convolve two offset-indexed (from _LO) distributions, keeping offsets _LO.._LO+size-1."""
    c = np.convolve(a, b)
    # Both arrays start at _LO, so the product starts at 2*_LO: shift back to _LO.
    c = c[-_LO:]
    out = np.zeros(size)
    out[:min(size, len(c))] = c[:size]
    return out


def _power(dist: np.ndarray, n: int, size: int) -> np.ndarray:
    result = np.zeros(size)
    result[-_LO] = 1.0
    base = np.zeros(size)
    base[:min(size, len(dist))] = dist[:size]
    while n:
        if n & 1:
            result = _mul(result, base, size)
        n >>= 1
        if n:
            base = _mul(base, base, size)
    return result


def isotope_distribution(composition: Mapping[str, int], n: int = 5) -> np.ndarray:
    """Fractional abundance of M, M+1, ..., M+(n-1) (fractions of the whole ion population)."""
    if any(c < 0 for c in composition.values()):
        raise ValueError(f"negative atom count in {dict(composition)}")
    size = n - _LO + 2
    total = np.zeros(size)
    total[-_LO] = 1.0
    for el, count in composition.items():
        if count:
            total = _mul(total, _power(_element(el), int(count), size), size)
    return total[-_LO:-_LO + n]


def isotope_pattern(n: int = 5, composition: Mapping[str, int] | None = None,
                    neutral_mass: float | None = None) -> np.ndarray:
    """Isotope pattern normalized to max = 1: from a composition, else averagine for the mass."""
    if composition is None:
        if neutral_mass is None:
            raise ValueError("need a composition or a mass")
        composition = averagine_composition(neutral_mass)
    p = isotope_distribution(composition, n)
    return p / p.max() if p.max() > 0 else p


def idotp(observed, expected) -> float:
    """Isotope dot product: cosine of sqrt-transformed, unit-normalized intensity vectors.

    1 = the measured envelope has exactly the expected shape. NaN when nothing was
    measured. Vectors are truncated to the shorter length.
    """
    a = np.sqrt(np.clip(np.asarray(observed, float), 0, None))
    b = np.sqrt(np.clip(np.asarray(expected, float), 0, None))
    k = min(len(a), len(b))
    a, b = a[:k], b[:k]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan")
    return float(np.clip(a @ b / (na * nb), 0.0, 1.0))
