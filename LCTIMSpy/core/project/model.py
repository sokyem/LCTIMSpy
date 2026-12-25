"""The project document: what is measured (the target tree), in which runs
(replicates, conditions), and where (peaks per isomer group and replicate).

Tree: IsomerGroup -> Molecule (one per isomer) -> Precursor (charge, adduct) ->
Transition (precursor isotope, fragment, or custom m/z). Isomers are molecules of
one group: they have the same mass, so they share each precursor's
chromatogram, and the peaks of a group (one per isomer, told apart by
``Peak.molecule_id``) are stored once per (group, charge+adduct, replicate).

Everything has a stable id (``m_1a2b3c4d5e``); nothing is addressed by position.
Masses are derived: :func:`refresh_masses` recomputes precursor and transition
m/z from the molecule's definition (peptide, formula), so a file stays
consistent with the chemistry code that reads it.
"""

from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from .. import chem
from ..isotopes import isotope_pattern

SCHEMA = 1
MAX_SLOTS = 8                       # validated categorical palette size
PPM_SAME_MASS = 1.0                 # isomers must agree to this
KINDS = ("peptide", "formula", "mz")
BACKGROUNDS = ("none", "edge_min", "linear")
NORMALIZATIONS = ("none", "median", "total")


class ProjectError(ValueError):
    """The document is inconsistent (bad reference, duplicate id, isomers of different mass)."""


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(5)}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---- tree ---------------------------------------------------------------------------------

@dataclass
class Transition:
    id: str
    kind: str                         # "isotope" | "fragment" | "custom"
    mz: float
    isotope: int | None = None
    ion: dict | None = None           # {type, ordinal, charge, loss}
    level: str = "ms1"                # "ms1" (incl. CID-TIMS fragments) | "ms2"
    slot: int | None = None
    quantitative: bool = True
    label: str = ""


@dataclass
class Precursor:
    id: str
    charge: int
    adduct: str = "[M+H]"
    mz: float = 0.0
    charge_assumed: bool = False      # charge not known (an m/z typed without one)
    expected_im: float | None = None
    expected_ccs: float | None = None
    transitions: list[Transition] = field(default_factory=list)

    @property
    def adduct_key(self) -> str:
        return f"{self.charge}{self.adduct}"


@dataclass
class Molecule:
    id: str
    kind: str                         # "peptide" | "formula" | "mz"
    name: str
    sequence: str | None = None       # peptide notation of core.chem.parse_peptide
    formula: str | None = None
    neutral_mass: float | None = None # given for kind "mz" when known; derived otherwise
    isomer_label: str | None = None
    expected_rt: float | None = None
    slot: int | None = None
    precursors: list[Precursor] = field(default_factory=list)


@dataclass
class IsomerGroup:
    id: str
    label: str
    molecules: list[Molecule] = field(default_factory=list)
    # Sequence-first provenance (core.quant.isoforms): the typed sequence, the form kind
    # (native / deamidated / succinimide), its mass shift and candidate sites. None for
    # groups added any other way; optional, so older project files still open.
    origin: dict | None = None


# ---- runs ---------------------------------------------------------------------------------

@dataclass
class Condition:
    id: str
    name: str
    is_control: bool = False
    slot: int | None = None


@dataclass
class Replicate:
    id: str
    dataset_id: str
    name: str
    condition_id: str | None = None
    batch: str | None = None
    order: int = 0
    excluded: bool = False
    # The CID-TIMS (in-source CID) run of the same sample and LC gradient, used only to
    # confirm isomer sites (core.quant.sites); never quantified. Optional field.
    cid_dataset_id: str | None = None


@dataclass
class Peak:
    id: str
    rt_start: float
    rt_end: float
    molecule_id: str | None = None
    im_start: float | None = None
    im_end: float | None = None
    source: str = "auto"              # "auto" | "manual"
    excluded: bool = False
    note: str = ""


@dataclass
class QuantSettings:
    tolerance_value: float = 10.0
    tolerance_unit: str = "ppm"       # "ppm" | "Da"
    isotope_count: int = 3
    background: str = "edge_min"
    smoothing: dict = field(default_factory=lambda: {"method": "savgol", "points": 5, "sigma": 1.0})
    autopick: dict = field(default_factory=dict)       # RtPeakConfig overrides
    mobility: dict = field(default_factory=lambda: {
        "mobilogram_sigma": None, "baseline_correction": True,
        "intensity_threshold": 100.0, "threshold_on": "corrected"})
    stats: dict = field(default_factory=dict)          # StatsConfig overrides
    ccs_gas_mass: float = 28.0134
    ccs_temp_k: float = 305.0
    normalization: str = "none"


@dataclass
class Project:
    id: str
    name: str
    schema: int = SCHEMA
    created: str = field(default_factory=_now)
    settings: QuantSettings = field(default_factory=QuantSettings)
    replicates: list[Replicate] = field(default_factory=list)
    conditions: list[Condition] = field(default_factory=list)
    groups: list[IsomerGroup] = field(default_factory=list)
    peaksets: dict[str, list[Peak]] = field(default_factory=dict)
    notes: str = ""

    # -- lookups
    def molecules(self):
        for g in self.groups:
            for m in g.molecules:
                yield g, m

    def precursors(self):
        for g, m in self.molecules():
            for p in m.precursors:
                yield g, m, p

    def find(self, node_id: str):
        """The tree node (group, molecule, precursor or transition) with this id, or None."""
        for g in self.groups:
            if g.id == node_id:
                return g
            for m in g.molecules:
                if m.id == node_id:
                    return m
                for p in m.precursors:
                    if p.id == node_id:
                        return p
                    for t in p.transitions:
                        if t.id == node_id:
                            return t
        return None


def peakset_key(group_id: str, adduct_key: str, replicate_id: str) -> str:
    return f"{group_id}|{adduct_key}|{replicate_id}"


def split_peakset_key(key: str) -> tuple[str, str, str]:
    parts = key.split("|")
    if len(parts) != 3:
        raise ProjectError(f"bad peak set key {key!r}")
    return parts[0], parts[1], parts[2]


# ---- chemistry: masses and transitions ----------------------------------------------------

def molecule_composition(m: Molecule) -> dict[str, int] | None:
    if m.kind == "peptide":
        return chem.parse_peptide(m.sequence or "").composition
    if m.kind == "formula":
        return chem.parse_formula(m.formula or "")
    return None


def molecule_mass(m: Molecule) -> float | None:
    """Neutral monoisotopic mass: derived for peptides and formulas, as given for m/z."""
    if m.kind == "peptide":
        return chem.parse_peptide(m.sequence or "").neutral_mass
    if m.kind == "formula":
        return chem.composition_mass(chem.parse_formula(m.formula or ""))
    if m.kind == "mz":
        if m.neutral_mass is not None:
            return m.neutral_mass
        known = [p for p in m.precursors if not p.charge_assumed]
        p = (known or m.precursors or [None])[0]
        if p is not None:
            a = chem.adduct(p.adduct)
            return p.mz * p.charge - p.charge * a.carrier_mass
        return None
    raise ProjectError(f"unknown molecule kind {m.kind!r}")


def expected_isotopes(m: Molecule, p: Precursor, n: int):
    """Expected isotope pattern (max = 1) of the precursor ion."""
    comp = molecule_composition(m)
    if comp is not None:
        return isotope_pattern(n, composition=chem.ion_composition(comp, p.charge, p.adduct))
    mass = molecule_mass(m)
    return isotope_pattern(n, neutral_mass=mass if mass is not None else p.mz * p.charge)


def isotope_transitions(m: Molecule, p: Precursor, n: int) -> list[Transition]:
    return [Transition(new_id("t"), "isotope", p.mz + k * chem.NEUTRON / p.charge, isotope=k,
                       label="M" if k == 0 else f"M+{k}") for k in range(n)]


def fragment_transitions(m: Molecule, ion_types=("b", "y"), charges=(1,), losses=(),
                         level: str = "ms1", min_ordinal: int = 1) -> list[Transition]:
    if m.kind != "peptide":
        raise ProjectError("fragment ions need a peptide sequence")
    pep = chem.parse_peptide(m.sequence or "")
    return [Transition(new_id("t"), "fragment", f.mz,
                       ion={"type": f.ion_type, "ordinal": f.ordinal, "charge": f.charge, "loss": f.loss},
                       level=level, label=f.label)
            for f in chem.fragment_ions(pep, ion_types, charges, losses) if f.ordinal >= min_ordinal]


def make_precursor(m: Molecule, charge: int, adduct: str = "[M+H]", n_isotopes: int = 3,
                   mz: float | None = None, charge_assumed: bool = False) -> Precursor:
    p = Precursor(new_id("p"), charge, adduct, charge_assumed=charge_assumed)
    if m.kind == "mz":
        if mz is None:
            raise ProjectError("an m/z molecule needs the precursor m/z")
        p.mz = float(mz)
    else:
        p.mz = chem.precursor_mz(molecule_mass(m), charge, adduct)
    p.transitions = isotope_transitions(m, p, 1 if charge_assumed else n_isotopes)
    assign_transition_slots(m, p)
    return p


def assign_transition_slots(m: Molecule, p: Precursor) -> None:
    """Colour slots for the top MAX_SLOTS transitions: isotopes by expected
    intensity, then fragments in order. The rest are drawn neutral."""
    iso = [t for t in p.transitions if t.kind == "isotope"]
    pattern = expected_isotopes(m, p, max([t.isotope or 0 for t in iso], default=0) + 1) if iso else []
    ranked = sorted(iso, key=lambda t: -pattern[t.isotope or 0]) if iso else []
    ranked += [t for t in p.transitions if t.kind != "isotope"]
    for i, t in enumerate(ranked):
        t.slot = i if i < MAX_SLOTS else None


def refresh_masses(project: Project) -> None:
    """Recompute precursor and transition m/z from each molecule's definition."""
    for _, m, p in project.precursors():
        if m.kind != "mz":
            p.mz = chem.precursor_mz(molecule_mass(m), p.charge, p.adduct)
        pep = chem.parse_peptide(m.sequence or "") if m.kind == "peptide" else None
        frag = {}
        if pep is not None and any(t.kind == "fragment" for t in p.transitions):
            frag = {(f.ion_type, f.ordinal, f.charge, f.loss): f.mz
                    for f in chem.fragment_ions(pep, ("a", "b", "c", "x", "y", "z"), (1, 2, 3, 4), ("H2O", "NH3"))}
        for t in p.transitions:
            if t.kind == "isotope" and t.isotope is not None:
                t.mz = p.mz + t.isotope * chem.NEUTRON / p.charge
            elif t.kind == "fragment" and t.ion and pep is not None:
                key = (t.ion["type"], t.ion["ordinal"], t.ion["charge"], t.ion.get("loss"))
                if key in frag:
                    t.mz = frag[key]


# ---- validation -----------------------------------------------------------------------------

def validate(project: Project) -> list[str]:
    """Problems that make the document unusable. Empty list = consistent."""
    errors: list[str] = []
    seen: set[str] = set()

    def unique(i: str, what: str):
        if i in seen:
            errors.append(f"duplicate id {i} ({what})")
        seen.add(i)

    cond_ids = {c.id for c in project.conditions}
    for c in project.conditions:
        unique(c.id, "condition")
    for r in project.replicates:
        unique(r.id, "replicate")
        if r.condition_id is not None and r.condition_id not in cond_ids:
            errors.append(f"replicate {r.name} refers to unknown condition {r.condition_id}")
        if r.cid_dataset_id is not None and r.cid_dataset_id == r.dataset_id:
            errors.append(f"replicate {r.name}: its CID-TIMS run must be another dataset")
    for g in project.groups:
        unique(g.id, "group")
        masses = []
        for m in g.molecules:
            unique(m.id, "molecule")
            if m.kind not in KINDS:
                errors.append(f"{m.name}: unknown kind {m.kind!r}")
                continue
            try:
                mass = molecule_mass(m)
            except (ValueError, chem.UnknownModification) as exc:
                errors.append(f"{m.name}: {exc}")
                continue
            if mass is not None:
                masses.append((m.name, mass))
            for p in m.precursors:
                unique(p.id, "precursor")
                if p.charge < 1:
                    errors.append(f"{m.name}: precursor charge must be >= 1")
                if p.adduct not in chem.ADDUCTS:
                    errors.append(f"{m.name}: unknown adduct {p.adduct}")
                for t in p.transitions:
                    unique(t.id, "transition")
        if masses:
            ref_name, ref = masses[0]
            for name, mass in masses[1:]:
                if abs(mass - ref) / ref * 1e6 > PPM_SAME_MASS:
                    errors.append(f"isomers {ref_name} and {name} in {g.label} differ in mass "
                                  f"({ref:.5f} vs {mass:.5f})")
    groups = {g.id: g for g in project.groups}
    reps = {r.id for r in project.replicates}
    for key, peaks in project.peaksets.items():
        try:
            gid, akey, rid = split_peakset_key(key)
        except ProjectError as exc:
            errors.append(str(exc))
            continue
        if gid not in groups:
            errors.append(f"peaks {key}: unknown group")
            continue
        if rid not in reps:
            errors.append(f"peaks {key}: unknown replicate")
        mols = {m.id for m in groups[gid].molecules}
        if not any(p.adduct_key == akey for m in groups[gid].molecules for p in m.precursors):
            errors.append(f"peaks {key}: no precursor {akey} in the group")
        for pk in peaks:
            unique(pk.id, "peak")
            if pk.molecule_id is not None and pk.molecule_id not in mols:
                errors.append(f"peak {pk.id}: molecule {pk.molecule_id} is not in group {gid}")
            if not pk.rt_end > pk.rt_start:
                errors.append(f"peak {pk.id}: RT end must be after start")
            if (pk.im_start is None) != (pk.im_end is None) or (
                    pk.im_start is not None and not pk.im_end > pk.im_start):
                errors.append(f"peak {pk.id}: 1/K0 box needs start < end")
    s = project.settings
    if s.tolerance_unit not in ("ppm", "Da") or s.tolerance_value <= 0:
        errors.append("tolerance must be a positive value in ppm or Da")
    if s.background not in BACKGROUNDS:
        errors.append(f"background must be one of {BACKGROUNDS}")
    if s.normalization not in NORMALIZATIONS:
        errors.append(f"normalization must be one of {NORMALIZATIONS}")
    if not 1 <= s.isotope_count <= 10:
        errors.append("isotope_count must be 1..10")
    return errors


# ---- (de)serialization ----------------------------------------------------------------------

def to_dict(project: Project) -> dict[str, Any]:
    return asdict(project)


def _build(cls, d: dict, nested: dict | None = None):
    if not isinstance(d, dict):
        raise ProjectError(f"expected an object for {cls.__name__}, got {type(d).__name__}")
    names = cls.__dataclass_fields__.keys()
    kw = {k: v for k, v in d.items() if k in names}
    for k, fn in (nested or {}).items():
        if k in kw:
            kw[k] = fn(kw[k])
    try:
        return cls(**kw)
    except TypeError as exc:
        raise ProjectError(f"{cls.__name__}: {exc}") from exc


def _transition(d):
    return _build(Transition, d)


def _precursor(d):
    return _build(Precursor, d, {"transitions": lambda v: [_transition(x) for x in v]})


def _molecule(d):
    return _build(Molecule, d, {"precursors": lambda v: [_precursor(x) for x in v]})


def _group(d):
    return _build(IsomerGroup, d, {"molecules": lambda v: [_molecule(x) for x in v]})


def from_dict(d: dict) -> Project:
    """Build (and validate) a project from its JSON form. Raises ProjectError."""
    if not isinstance(d, dict):
        raise ProjectError("a project file holds one JSON object")
    schema = d.get("schema")
    if schema != SCHEMA:
        raise ProjectError(f"project schema {schema!r} is not supported (this version reads {SCHEMA})")
    p = _build(Project, d, {
        "settings": lambda v: _build(QuantSettings, v),
        "replicates": lambda v: [_build(Replicate, x) for x in v],
        "conditions": lambda v: [_build(Condition, x) for x in v],
        "groups": lambda v: [_group(x) for x in v],
        "peaksets": lambda v: {k: [_build(Peak, x) for x in peaks] for k, peaks in v.items()},
    })
    errors = validate(p)
    if errors:
        raise ProjectError("; ".join(errors[:10]) + (f" (+{len(errors) - 10} more)" if len(errors) > 10 else ""))
    return p
