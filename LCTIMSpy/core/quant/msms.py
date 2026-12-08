"""MS/MS of a project target: which DDA-PASEF spectra fragmented it, and their annotation.

``target_spectra`` lists, per replicate, the DDA-PASEF precursors whose m/z
(monoisotopic, or the largest peak at isotope 0..2) and charge match a target
precursor, and says which isomer each belongs to: the isomer whose picked peak
contains the precursor's RT and, when the peak has a 1/K0 box, its 1/K0. A
spectrum inside two isomers' peaks, or whose isolation 1/K0 range reaches
another isomer's box while it elutes, is flagged: it may mix both.

``annotate`` labels a spectrum with the peptide's fragment ions (a/b/c/x/y/z,
charges up to the precursor's, optional H2O/NH3 losses) and precursor ions,
each with its ppm error. Every theoretical ion takes the most intense peak
within tolerance; a peak explained by several ions is labelled with the most
plausible (no loss before a loss, low charge before high, y/b before the
rest, then the smallest error) and lists the others. Unlabelled peaks one
13C spacing above a labelled one are marked as its isotope, and unlabelled
peaks inside the isolation window as the precursor region, so neither is
mistaken for an unexplained fragment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..chem import AMMONIA, NEUTRON, PROTON, WATER, Peptide, fragment_ions, parse_peptide
from ..project.model import IsomerGroup, Precursor, Project, Replicate, peakset_key

ION_TYPES = ("a", "b", "c", "x", "y", "z")
TYPE_RANK = {"y": 0, "b": 1, "a": 2, "z": 3, "c": 4, "x": 5, "M": 6}
LOSS_MASS = {"H2O": WATER, "NH3": AMMONIA}
MAX_PEAKS = 1000             # most intense peaks returned (a summed TIMS spectrum can hold more)


@dataclass(frozen=True)
class AnnotationSettings:
    ion_types: tuple[str, ...] = ("b", "y")
    max_charge: int = 2              # fragment charge, capped at the precursor's
    losses: tuple[str, ...] = ()     # "H2O", "NH3"
    tol_ppm: float = 20.0
    tol_da_floor: float = 0.005      # below ~250 m/z a ppm tolerance gets too tight


# ---- which spectra -------------------------------------------------------------------------

def _num(row, name: str) -> float:
    v = row.get(name, np.nan)
    try:
        return float(v) if v is not None and not pd.isna(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def target_spectra(project: Project, group: IsomerGroup, precursor: Precursor,
                   runs: list[tuple[Replicate, object]], cache, ppm: float = 15.0,
                   isotopes: int = 2, rt_margin: float = 0.02) -> list[dict]:
    """DDA-PASEF spectra of ``precursor``'s m/z and charge in each run (see the module docstring)."""
    names = {m.id: (m.isomer_label or m.name) for m in group.molecules}
    tol = precursor.mz * ppm * 1e-6
    z = precursor.charge
    out = []
    for rep, entry in runs:
        if entry is None:
            continue
        pre = cache.load_precursors(entry)
        if pre.empty:
            continue
        largest = pre["mz_largest"].to_numpy(float)
        mono = pd.to_numeric(pre.get("mz_monoisotopic"), errors="coerce").to_numpy(float) \
            if "mz_monoisotopic" in pre else np.full(len(pre), np.nan)
        iso = np.full(len(pre), -1)
        for k in range(isotopes + 1):
            iso[(iso < 0) & (np.abs(largest - (precursor.mz + k * NEUTRON / z)) <= tol)] = k
        iso[np.abs(mono - precursor.mz) <= tol] = 0
        charge = pd.to_numeric(pre["charge"], errors="coerce").to_numpy(float)
        ok = (iso >= 0) & (np.isnan(charge) | (charge == z))
        if not ok.any():
            continue
        peaks = project.peaksets.get(peakset_key(group.id, precursor.adduct_key, rep.id), [])
        for i in np.flatnonzero(ok):
            row = pre.iloc[i]
            rt, mob = _num(row, "rt"), _num(row, "mobility")
            lo, hi = _num(row, "isolation_mobility_low"), _num(row, "isolation_mobility_high")
            inside, reach = [], []
            for pk in peaks:
                if not (pk.rt_start - rt_margin <= rt <= pk.rt_end + rt_margin):
                    continue
                boxed = pk.im_start is not None and pk.im_end is not None
                if not boxed or (math.isfinite(mob) and pk.im_start <= mob <= pk.im_end):
                    inside.append(pk.molecule_id)
                elif boxed and math.isfinite(lo) and math.isfinite(hi) and lo <= pk.im_end and pk.im_start <= hi:
                    reach.append(pk.molecule_id)
            inside = list(dict.fromkeys(m for m in inside if m))
            reasons = []
            if len(inside) > 1:
                reasons.append("inside the peaks of " + " and ".join(names.get(m, m) for m in inside))
            others = [m for m in dict.fromkeys(reach) if m and m not in inside]
            if inside and others:
                reasons.append("isolation 1/K0 range reaches " + ", ".join(names.get(m, m) for m in others))
            if not inside:
                reasons.append("outside the picked peaks")
            if pd.isna(row["charge"]):
                reasons.append("precursor charge undetermined")
            out.append({
                "replicate_id": rep.id, "replicate": rep.name, "spectrum_id": int(row["precursor_id"]),
                "rt": rt, "mobility": mob, "intensity": _num(row, "intensity"),
                "isotope": int(iso[i]), "isolation_mz": _num(row, "isolation_mz"),
                "isolation_width": _num(row, "isolation_width"),
                "isolation_mobility_low": lo, "isolation_mobility_high": hi,
                "collision_energy": _num(row, "collision_energy"),
                "molecule_id": inside[0] if len(inside) == 1 else None,
                "ambiguous": bool(reasons), "reasons": reasons,
            })
    order = {r.id: i for i, r in enumerate(project.replicates)}
    out.sort(key=lambda s: (order.get(s["replicate_id"], 0), s["rt"]))
    return out


# ---- annotation ----------------------------------------------------------------------------

def _theoretical(peptide: Peptide | None, precursor_mz: float, z: int, s: AnnotationSettings) -> list[dict]:
    ions = []
    if peptide is not None and len(peptide.residues) >= 2:
        charges = tuple(range(1, max(1, min(s.max_charge, z)) + 1))
        for ion in fragment_ions(peptide, tuple(t for t in s.ion_types if t in ION_TYPES), charges, tuple(s.losses)):
            ions.append({"ion_type": ion.ion_type, "ordinal": ion.ordinal, "charge": ion.charge,
                         "loss": ion.loss, "mz": ion.mz, "label": ion.label})
    neutral = precursor_mz * z - z * PROTON
    for zz in range(1, z + 1):
        for loss in (None, *s.losses):
            m = (neutral - (LOSS_MASS[loss] if loss else 0.0) + zz * PROTON) / zz
            ions.append({"ion_type": "M", "ordinal": 0, "charge": zz, "loss": loss, "mz": m,
                         "label": f"[M+{zz}H]{'-' + loss if loss else ''}{'+' * zz}"})
    return ions


def _rank(ion: dict) -> tuple:
    return (ion["loss"] is not None, ion["charge"], TYPE_RANK.get(ion["ion_type"], 9), abs(ion["ppm"]))


def annotate(mz, intensity, peptide: Peptide | None, precursor_mz: float, precursor_charge: int,
             settings: AnnotationSettings = AnnotationSettings(), isolation_mz: float | None = None,
             isolation_width: float | None = None) -> dict:
    """Peaks with their labels, the theoretical ions with what matched them, and a summary."""
    mz = np.asarray(mz, dtype=float)
    it = np.asarray(intensity, dtype=float)
    if len(mz) > MAX_PEAKS:
        top = np.argsort(it)[-MAX_PEAKS:]
        mz, it = mz[top], it[top]
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    top_it = float(it.max()) if len(it) else 1.0
    z = max(1, int(precursor_charge or 1))
    theo = _theoretical(peptide, precursor_mz, z, settings)

    matched: dict[int, list[dict]] = {}
    for ion in theo:
        tol = max(ion["mz"] * settings.tol_ppm * 1e-6, settings.tol_da_floor)
        a, b = np.searchsorted(mz, ion["mz"] - tol), np.searchsorted(mz, ion["mz"] + tol, side="right")
        ion["peak"] = None
        if b > a:
            k = int(a + np.argmax(it[a:b]))
            ion["peak"] = k
            ion["ppm"] = (mz[k] - ion["mz"]) / ion["mz"] * 1e6
            matched.setdefault(k, []).append(ion)

    peaks = []
    for k in range(len(mz)):
        p = {"mz": float(mz[k]), "intensity": float(it[k]), "rel": float(it[k] / top_it),
             "label": None, "ion_type": None, "ordinal": None, "charge": None, "loss": None,
             "theo_mz": None, "ppm": None, "alternatives": [], "isotope_of": None,
             "precursor_region": False}
        if k in matched:
            best, *rest = sorted(matched[k], key=_rank)
            p.update({key: best[key] for key in ("label", "ion_type", "ordinal", "charge", "loss")})
            p["theo_mz"], p["ppm"] = best["mz"], float(best["ppm"])
            p["alternatives"] = [r["label"] for r in rest]
            for r in rest:            # a peak counts for one ion only (the ladder shows the label)
                r["peak"] = None
        peaks.append(p)
    # Isotopes: an unlabelled peak one 13C spacing (at the ion's charge) above a more intense labelled one.
    for k, p in enumerate(peaks):
        if p["label"] is not None:
            continue
        tol = max(p["mz"] * settings.tol_ppm * 1e-6, settings.tol_da_floor)
        for j in range(k - 1, -1, -1):
            q = peaks[j]
            if p["mz"] - q["mz"] > NEUTRON + tol:
                break
            parent = q if q["label"] is not None else (peaks[q["isotope_of"]] if q["isotope_of"] is not None else None)
            if parent is None or parent["intensity"] <= p["intensity"]:
                continue
            step = NEUTRON / (parent["charge"] or 1)
            if abs(p["mz"] - q["mz"] - step) <= tol:
                p["isotope_of"] = j if q["label"] is not None else q["isotope_of"]
                break
        if p["isotope_of"] is None and isolation_mz is not None and isolation_width and \
                math.isfinite(isolation_mz) and math.isfinite(isolation_width):
            p["precursor_region"] = abs(p["mz"] - isolation_mz) <= isolation_width / 2

    # Summary over fragment peaks (not the precursor's).
    frag = [p for p in peaks if p["ion_type"] != "M" and not p["precursor_region"]]
    total = sum(p["intensity"] for p in frag) or 1.0
    explained = sum(p["intensity"] for p in frag if p["label"] is not None
                    or (p["isotope_of"] is not None and peaks[p["isotope_of"]]["ion_type"] != "M"))
    n = len(peptide.residues) if peptide is not None else 0
    found = {(i["ion_type"], i["ordinal"]) for i in theo if i["peak"] is not None and i["ion_type"] != "M"}
    nterm = {o for t, o in found if t in "abc"}
    cterm = {n - o for t, o in found if t in "xyz"}
    sites = sorted(nterm | cterm)
    return {
        "peaks": peaks,
        "ions": [{key: i[key] for key in ("ion_type", "ordinal", "charge", "loss", "mz", "label", "peak")}
                 | {"ppm": float(i["ppm"]) if i["peak"] is not None else None} for i in theo],
        "residues": _residues(peptide),
        "summary": {
            "n_peaks": len(peaks), "n_annotated": sum(p["label"] is not None for p in peaks),
            "explained_fraction": float(explained / total),
            "cleavage_sites": sites, "n_sites": max(0, n - 1),
            "series": {t: sorted(o for tt, o in found if tt == t) for t in settings.ion_types},
        },
    }


def _residues(peptide: Peptide | None) -> list[dict]:
    if peptide is None:
        return []
    mods = {}
    for m in peptide.mods:
        mods.setdefault(m.position, []).append(m.name or f"{m.delta:+.2f}")
    n = len(peptide.residues)
    out = [{"aa": a, "mods": mods.get(i + 1, [])} for i, a in enumerate(peptide.residues)]
    if out:
        out[0]["mods"] = mods.get(0, []) + out[0]["mods"]
        out[-1]["mods"] = out[-1]["mods"] + mods.get(n + 1, [])
    return out


def peptide_of(sequence: str | None) -> Peptide | None:
    """The molecule's peptide, or None (not a peptide, or a notation that cannot be parsed)."""
    if not sequence:
        return None
    try:
        return parse_peptide(sequence)
    except ValueError:
        return None
