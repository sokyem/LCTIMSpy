"""MS/MS of the open project's targets: the DDA-PASEF spectra of a precursor in every
replicate, and one spectrum annotated with the peptide's fragment ions."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ...core.quant.msms import AnnotationSettings, annotate, peptide_of, target_spectra
from ..app import AppState, get_state, not_found
from ..schemas import json_safe
from .quant import _find_precursor, _replicates

router = APIRouter(tags=["msms"])

IonType = Literal["a", "b", "c", "x", "y", "z"]


class AnnotateIn(BaseModel):
    precursor_id: str
    replicate_id: str
    spectrum_id: int
    # Annotate as this isomer (a molecule of the precursor's group); default: the precursor's own.
    molecule_id: str | None = None
    ion_types: list[IonType] = ["b", "y"]
    max_charge: int = Field(2, ge=1, le=4)
    losses: list[Literal["H2O", "NH3"]] = []
    tol_ppm: float = Field(20.0, gt=0, le=500)


@router.get("/msms/{precursor_id}/spectra")
def msms_spectra(precursor_id: str, state: AppState = Depends(get_state)):
    """Every DDA-PASEF spectrum of the precursor's m/z and charge, per replicate, with
    the isomer whose peak it falls in."""
    project = state.projects.require()
    group, molecule, precursor = _find_precursor(project, precursor_id)
    runs = _replicates(state, project, None)
    spectra = target_spectra(project, group, precursor, runs, state.cache)
    return json_safe({"precursor_id": precursor.id, "mz": precursor.mz, "charge": precursor.charge,
                      "extracted": sum(e is not None for _, e in runs), "spectra": spectra})


@router.post("/msms/annotate")
def msms_annotate(body: AnnotateIn, state: AppState = Depends(get_state)):
    """One spectrum with its peaks labelled, the theoretical ions, and a summary."""
    project = state.projects.require()
    group, molecule, precursor = _find_precursor(project, body.precursor_id)
    if body.molecule_id:
        molecule = next((m for m in group.molecules if m.id == body.molecule_id), None)
        if molecule is None:
            raise not_found("molecule", body.molecule_id)
    rep, entry = next(iter(_replicates(state, project, [body.replicate_id])), (None, None))
    if rep is None:
        raise not_found("replicate", body.replicate_id)
    if entry is None:
        raise HTTPException(409, detail=f"replicate {rep.name} is not extracted")
    pre = state.cache.load_precursors(entry)
    row = pre[pre["precursor_id"] == body.spectrum_id] if not pre.empty else pre
    if row.empty:
        raise not_found("spectrum", str(body.spectrum_id))
    row = row.iloc[0]
    raw = state.cache.load_msms(entry, [body.spectrum_id]).get(body.spectrum_id)
    if raw is None:
        raise not_found("spectrum", str(body.spectrum_id))
    peptide = peptide_of(molecule.sequence) if molecule.kind == "peptide" else None
    settings = AnnotationSettings(tuple(body.ion_types), body.max_charge, tuple(body.losses), body.tol_ppm)
    ann = annotate(raw[0], raw[1], peptide, precursor.mz, precursor.charge, settings,
                   float(row.get("isolation_mz", float("nan"))), float(row.get("isolation_width", float("nan"))))
    return json_safe({
        "precursor_id": precursor.id, "molecule_id": molecule.id, "molecule": molecule.name,
        "sequence": peptide.display() if peptide else None, "precursor_mz": precursor.mz,
        "charge": precursor.charge, "replicate_id": rep.id, "replicate": rep.name,
        "spectrum_id": body.spectrum_id, "rt": float(row.get("rt", float("nan"))),
        "mobility": float(row.get("mobility", float("nan"))),
        "collision_energy": float(row.get("collision_energy", float("nan"))),
        "tol_ppm": body.tol_ppm,
        "note": None if peptide else "not a peptide: peaks are shown without fragment labels",
        **ann,
    })
