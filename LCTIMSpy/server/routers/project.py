"""The open project document: open/save, edits (ops) with undo/redo, targets and replicates.

Edits are lists of ops (see ``core.project.ops``) sent with the revision they
were made against; an edit against an old revision gets 409 with the live
revision, and the client reloads. Responses to edits carry the ops that were
applied, so the client can patch its copy instead of fetching the document.
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from ..app import AppState, get_state, not_found
from .system import _require_browse

router = APIRouter(tags=["project"])


class NewProjectIn(BaseModel):
    name: str = Field("Untitled", min_length=1, max_length=200)


class OpenProjectIn(BaseModel):
    path: str = Field(min_length=1)
    recover: bool = False


class SaveProjectIn(BaseModel):
    path: str | None = None


class CloseProjectIn(BaseModel):
    discard: bool = False


class OpsIn(BaseModel):
    base_rev: int
    ops: list[dict[str, Any]] = Field(min_length=1)
    label: str | None = None


class ImportSessionIn(BaseModel):
    session: dict[str, Any]
    name: str = "Imported session"


class ReplicatesIn(BaseModel):
    base_rev: int
    dataset_ids: list[str] = Field(min_length=1)


class TargetsParseIn(BaseModel):
    text: str = Field(max_length=2_000_000)
    format: Literal["lines", "csv"] = "lines"
    charges: list[int] = Field([2], min_length=1)
    formula_charges: list[int] = Field([1], min_length=1)
    adduct: str = "[M+H]"
    n_isotopes: int = Field(3, ge=1, le=10)
    group_isomers: bool = True


class TargetsAddIn(TargetsParseIn):
    base_rev: int


class FragmentsIn(BaseModel):
    """Fragment-ion transitions to add to peptide precursors."""
    base_rev: int
    precursor_ids: list[str] = Field(min_length=1)
    ion_types: list[Literal["a", "b", "c", "x", "y", "z"]] = ["b", "y"]
    charges: list[int] = Field([1], min_length=1)
    losses: list[Literal["H2O", "NH3"]] = []
    # ms2: read from diaPASEF / prm-PASEF windows; ms1: CID-TIMS (in-source) fragments.
    level: Literal["ms1", "ms2"] = "ms2"
    min_ordinal: int = Field(2, ge=1)
    mz_min: float | None = None
    mz_max: float | None = None
    # Above the precursor m/z only (y ions of a 2+ precursor and up): fewer interferences.
    above_precursor: bool = False
    replace: bool = False          # remove the precursor's fragments at this level first


class ChemPrecursorIn(BaseModel):
    text: str = Field(min_length=1)
    charges: list[int] = Field([1, 2, 3], min_length=1)
    adduct: str = "[M+H]"
    n_isotopes: int = Field(4, ge=1, le=10)


class ChemCcsIn(BaseModel):
    mz: float = Field(gt=0)
    charge: int = Field(ge=1)
    inv_k0: float | None = Field(None, gt=0)
    ccs: float | None = Field(None, gt=0)
    gas_mass: float = 28.0134
    temp_k: float = 305.0


@router.get("/project")
def get_project(state: AppState = Depends(get_state)):
    """The open document and its revision (``open: false`` when none)."""
    return state.projects.snapshot()


@router.get("/project/status")
def project_status(state: AppState = Depends(get_state)):
    return state.projects.status()


@router.post("/project/new")
def new_project(body: NewProjectIn, state: AppState = Depends(get_state)):
    return state.projects.new(body.name)


@router.post("/project/open")
def open_project(body: OpenProjectIn, state: AppState = Depends(get_state)):
    # Paths are absolute: like the filesystem browser, off on a shared server.
    _require_browse(state)
    return state.projects.open(body.path, recover=body.recover)


@router.post("/project/save")
def save_project(body: SaveProjectIn, state: AppState = Depends(get_state)):
    if body.path is not None:
        _require_browse(state)
    return state.projects.save(body.path)


@router.post("/project/close")
def close_project(body: CloseProjectIn, state: AppState = Depends(get_state)):
    return state.projects.close(discard=body.discard)


@router.get("/project/recent")
def recent_projects(state: AppState = Depends(get_state)):
    _require_browse(state)
    return state.projects.recent()


@router.post("/project/ops")
def apply_ops(body: OpsIn, state: AppState = Depends(get_state)):
    return state.projects.apply(body.base_rev, body.ops, body.label)


@router.post("/project/undo")
def undo(state: AppState = Depends(get_state)):
    return state.projects.undo()


@router.post("/project/redo")
def redo(state: AppState = Depends(get_state)):
    return state.projects.redo()


@router.post("/project/import-session")
def import_session(body: ImportSessionIn, state: AppState = Depends(get_state)):
    """A v1 workspace session (saved JSON) as a new, unsaved project."""
    from ...core.project import migrate_session_v1

    datasets = [{"id": d.id, "name": d.name, "group": d.group} for d in state.registry.list()]
    return state.projects.adopt(migrate_session_v1(body.session, datasets, body.name))


@router.post("/project/replicates")
def add_replicates(body: ReplicatesIn, state: AppState = Depends(get_state)):
    """Add datasets as replicates (one undo step). A dataset's group becomes its
    condition, created if the project has none of that name."""
    from dataclasses import asdict

    from ...core.project.model import MAX_SLOTS, Condition, Replicate, new_id
    from ..app import not_found

    project = state.projects.require()
    have = {r.dataset_id for r in project.replicates}
    conds = {c.name: c.id for c in project.conditions}
    ops: list[dict] = []
    order = len(project.replicates)
    for ds_id in dict.fromkeys(body.dataset_ids):
        ds = state.registry.get(ds_id)
        if ds is None:
            raise not_found("dataset", ds_id)
        if ds_id in have:
            continue
        cond_id = None
        if ds.group:
            if ds.group not in conds:
                n = len(conds)
                c = Condition(new_id("c"), ds.group, slot=n if n < MAX_SLOTS else None)
                conds[ds.group] = c.id
                ops.append({"op": "insert", "kind": "condition", "value": asdict(c)})
            cond_id = conds[ds.group]
        r = Replicate(new_id("r"), ds.id, ds.name, cond_id, order=order)
        order += 1
        ops.append({"op": "insert", "kind": "replicate", "value": asdict(r)})
    if not ops:
        return {**state.projects.status(), "ops": []}
    return state.projects.apply(body.base_rev, ops, f"Add replicates ({len(body.dataset_ids)})")


@router.post("/targets/parse")
def parse_targets(body: TargetsParseIn):
    """Preview of pasted targets: isomer groups ready to insert, and per-line errors."""
    from ...core.project.targets import parse_targets as parse

    return parse(body.text, body.format, body.charges, body.formula_charges, body.adduct,
                 body.n_isotopes, body.group_isomers).to_dict()


@router.post("/targets/add")
def add_targets(body: TargetsAddIn, state: AppState = Depends(get_state)):
    """Parse and insert in one step (one undo step). Lines with errors are skipped
    and reported."""
    from ...core.project.targets import parse_targets as parse

    parsed = parse(body.text, body.format, body.charges, body.formula_charges, body.adduct,
                   body.n_isotopes, body.group_isomers)
    ops = [{"op": "insert", "kind": "group", "value": g} for g in parsed.groups]
    if not ops:
        return {**state.projects.status(), "ops": [], "errors": parsed.errors, "notes": parsed.notes}
    out = state.projects.apply(body.base_rev, ops, f"Add targets ({len(ops)})")
    return {**out, "errors": parsed.errors, "notes": parsed.notes}


def _ion_key(ion: dict | None) -> tuple:
    ion = ion or {}
    return ion.get("type"), ion.get("ordinal"), ion.get("charge"), ion.get("loss")


@router.post("/project/fragments")
def add_fragments(body: FragmentsIn, state: AppState = Depends(get_state)):
    """Add b/y (etc.) fragment transitions to peptide precursors (one undo step).

    Ions already present at the same level are skipped; charges above the
    precursor's are left out. New fragments take the colour slots still free at
    their level.
    """
    from dataclasses import asdict

    from ...core.project.model import MAX_SLOTS, fragment_transitions

    project = state.projects.require()
    by_id = {p.id: (m, p) for _, m, p in project.precursors()}
    ops, skipped = [], []
    for pid in dict.fromkeys(body.precursor_ids):
        if pid not in by_id:
            raise not_found("precursor", pid)
        m, p = by_id[pid]
        if m.kind != "peptide":
            skipped.append({"precursor_id": pid, "reason": "not a peptide"})
            continue
        dropped = {t.id for t in p.transitions
                   if body.replace and t.kind == "fragment" and t.level == body.level}
        ops += [{"op": "remove", "id": tid} for tid in dropped]
        remaining = [t for t in p.transitions if t.id not in dropped]
        have = {_ion_key(t.ion) for t in remaining if t.kind == "fragment" and t.level == body.level}
        charges = tuple(z for z in body.charges if 1 <= z <= max(1, p.charge))
        lo = max(body.mz_min or 0.0, p.mz if body.above_precursor else 0.0)
        hi = body.mz_max if body.mz_max is not None else float("inf")
        new = [t for t in fragment_transitions(m, tuple(body.ion_types), charges, tuple(body.losses),
                                               level=body.level, min_ordinal=body.min_ordinal)
               if lo <= t.mz <= hi and _ion_key(t.ion) not in have]
        # MS1 and MS2 traces are never drawn together, so each level has its own slots.
        used = {t.slot for t in remaining if t.slot is not None and t.level == body.level}
        free = [i for i in range(MAX_SLOTS) if i not in used]
        for t in new:
            t.slot = free.pop(0) if free else None
            ops.append({"op": "insert", "kind": "transition", "parent": p.id, "value": asdict(t)})
        if not new:
            skipped.append({"precursor_id": pid, "reason": "no new fragment ions in range"})
    if not ops:
        return {**state.projects.status(), "ops": [], "added": 0, "skipped": skipped}
    added = sum(1 for o in ops if o["op"] == "insert")
    out = state.projects.apply(body.base_rev, ops, f"Add {body.level.upper()} fragments ({added})")
    return {**out, "added": added, "skipped": skipped}


@router.post("/chem/precursor")
def chem_precursor(body: ChemPrecursorIn):
    """Mass, precursor m/z per charge and isotope pattern of a peptide or formula."""
    from ...core import chem
    from ...core.isotopes import isotope_pattern

    text = body.text.strip()
    if any(c.isdigit() for c in text) and text[0].isupper() and "[" not in text and "(" not in text:
        comp = chem.parse_formula(text)
        kind, mass, notes = "formula", chem.composition_mass(comp), []
    else:
        pep = chem.parse_peptide(text)
        comp, kind, mass, notes = pep.composition, "peptide", pep.neutral_mass, list(pep.notes)
    ions = []
    for z in body.charges:
        mz = chem.precursor_mz(mass, z, body.adduct)
        pattern = isotope_pattern(body.n_isotopes,
                                  composition=chem.ion_composition(comp, z, body.adduct) if comp else None,
                                  neutral_mass=None if comp else mass)
        ions.append({"charge": z, "adduct": body.adduct, "mz": mz,
                     "isotopes": [{"mz": mz + k * chem.NEUTRON / z, "relative": float(v)}
                                  for k, v in enumerate(pattern)]})
    return {"kind": kind, "neutral_mass": mass, "notes": notes,
            "formula": "".join(f"{e}{n}" for e, n in sorted(comp.items())) if comp else None,
            "ions": ions}


@router.post("/chem/ccs")
def chem_ccs(body: ChemCcsIn):
    """CCS from 1/K0, or 1/K0 from CCS (Mason-Schamp)."""
    from ...core.ccs import ccs_from_inv_k0, inv_k0_from_ccs

    if (body.inv_k0 is None) == (body.ccs is None):
        raise ValueError("give exactly one of inv_k0 and ccs")
    if body.inv_k0 is not None:
        ccs = float(ccs_from_inv_k0(body.inv_k0, body.mz, body.charge, body.gas_mass, body.temp_k))
        return {"inv_k0": body.inv_k0, "ccs": ccs}
    inv = float(inv_k0_from_ccs(body.ccs, body.mz, body.charge, body.gas_mass, body.temp_k))
    return {"inv_k0": inv, "ccs": body.ccs}
