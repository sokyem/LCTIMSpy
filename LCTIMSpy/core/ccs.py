"""Collision cross section from TIMS mobility (Mason-Schamp).

    CCS = (3 e / 16 N0) * sqrt(2 pi / (mu k T)) * z / K0

with K0 the reduced mobility (so N0, the gas number density at 273.15 K and
101 325 Pa, is the matching density), mu the ion-gas reduced mass and T the
gas temperature. The constant is built from CODATA values rather than typed in.

Conventions follow Bruker's timsdata ``tims_oneoverk0_to_ccs_for_mz``: N2 drift
gas (28.0134 Da), 305 K, ion mass = m/z x z. With these, the two agree to well
under 1 ppm (checked in the tests when the SDK is installed).
"""

from __future__ import annotations

import math

import numpy as np

_E = 1.602176634e-19          # C
_KB = 1.380649e-23            # J/K
_AMU = 1.66053906660e-27      # kg
_N0 = 101325.0 / (_KB * 273.15)   # m^-3, Loschmidt number density

# 1/K0 in V·s/cm² -> SI (x 1e4); m² -> Å² (x 1e20); mu in Da (x amu).
CCS_CONSTANT = 3.0 / 16.0 * _E / _N0 * math.sqrt(2.0 * math.pi / (_AMU * _KB)) * 1e4 * 1e20

N2_MASS = 28.0134
HE_MASS = 4.002602
DEFAULT_TEMP_K = 305.0


def _mu(mz, charge, gas_mass):
    m = np.asarray(mz, float) * np.abs(np.asarray(charge, float))
    return m * gas_mass / (m + gas_mass)


def ccs_from_inv_k0(inv_k0, mz, charge, gas_mass: float = N2_MASS, temp_k: float = DEFAULT_TEMP_K):
    """CCS (Å²) from 1/K0 (V·s/cm²). Works on scalars and arrays."""
    z = np.abs(np.asarray(charge, float))
    out = CCS_CONSTANT * z * np.asarray(inv_k0, float) / np.sqrt(_mu(mz, charge, gas_mass) * temp_k)
    return float(out) if np.ndim(out) == 0 else out


def inv_k0_from_ccs(ccs, mz, charge, gas_mass: float = N2_MASS, temp_k: float = DEFAULT_TEMP_K):
    """1/K0 (V·s/cm²) that gives ``ccs`` (Å²): the inverse of :func:`ccs_from_inv_k0`."""
    z = np.abs(np.asarray(charge, float))
    out = np.asarray(ccs, float) * np.sqrt(_mu(mz, charge, gas_mass) * temp_k) / (CCS_CONSTANT * z)
    return float(out) if np.ndim(out) == 0 else out
