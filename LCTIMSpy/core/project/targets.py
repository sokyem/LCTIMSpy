"""Turn pasted text into isomer groups for the target tree.

Line format (one molecule per line; blank lines and ``#`` comments are skipped)::

    VYPDGAGVK                      peptide (default charges)
    VYPD[isoAsp]GAGVK 2+ 3+        peptide at 2+ and 3+
    PEPM[Oxidation]TIDE z=2,3
    glucose: C6H12O6 [M+Na]        named formula with an adduct
    C6H12O6                        formula (it has digits)
    500.2500 2+                    an m/z of known charge
    700.40                         an m/z of unknown charge (assumed 1+, flagged)
    VYPDGAGVK | VYPD[isoAsp]GAGVK  isomers given together on one line

With ``group_isomers`` (the default) molecules of the same mass (within 1 ppm)
become one isomer group even on separate lines, so pasting a list of
isoAsp/Asp sequences gives one group per pair.

CSV (``format="csv"``): a header row with any of ``name``, ``sequence`` (or
``peptide``), ``formula``, ``mz``, ``charge`` (``2;3``), ``adduct``, ``group``,
``isomer_label``, ``rt`` (expected RT, min) and ``im`` (expected 1/K0); rows with
the same ``group`` value are one isomer group.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass, field

from .. import chem
from .model import MAX_SLOTS, PPM_SAME_MASS, IsomerGroup, Molecule, make_precursor, new_id

_FORMULA = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")
_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")
_CHARGE = re.compile(r"^(?:z=)?(\d+(?:,\d+)*)\+*$|^(\d)\+{1,}$|^(\+{1,4})$", re.I)
_ADDUCT = re.compile(r"^\[M[+-][A-Za-z0-9]+\]$")


@dataclass
class ParsedTargets:
    groups: list[dict] = field(default_factory=list)      # IsomerGroup dicts, ready to insert
    errors: list[dict] = field(default_factory=list)      # {line, text, message}
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class _Item:
    line: int
    text: str
    kind: str
    name: str
    sequence: str | None = None
    formula: str | None = None
    mz: float | None = None
    charges: list[int] = field(default_factory=list)
    charge_assumed: bool = False
    adduct: str = "[M+H]"
    isomer_label: str | None = None
    group: str | None = None
    mass: float | None = None
    expected_rt: float | None = None
    expected_im: float | None = None


def _classify(text: str):
    """(kind, value) for the entity text: 'mz', 'formula' or 'peptide'."""
    if _NUMBER.match(text):
        return "mz", float(text)
    if any(c.isdigit() for c in text) and _FORMULA.match(text):
        chem.parse_formula(text)
        return "formula", text
    pep = chem.parse_peptide(text)
    return "peptide", pep


def _parse_charges(tok: str) -> list[int] | None:
    m = _CHARGE.match(tok)
    if not m:
        return None
    if m.group(1):
        return [int(x) for x in m.group(1).split(",")]
    if m.group(2):
        return [int(m.group(2))]
    return [len(m.group(3))]


def _item(line_no: int, text: str, default_charges, adduct, notes) -> _Item:
    name = None
    body = text.strip()
    head, sep, rest = body.partition(":")
    if sep and "[" not in head and rest.strip():
        name, body = head.strip(), rest.strip()
    tokens = body.split()
    if not tokens:
        raise ValueError("empty entry")
    entity, extra = tokens[0], tokens[1:]
    charges: list[int] = []
    add = adduct
    for tok in extra:
        z = _parse_charges(tok)
        if z is not None:
            charges += [c for c in z if c not in charges]
        elif _ADDUCT.match(tok):
            add = tok
        else:
            raise ValueError(f"cannot read {tok!r} (expected a charge such as 2+ or an adduct such as [M+Na])")
    chem.adduct(add)
    kind, value = _classify(entity)
    if kind == "peptide":
        notes += [f"line {line_no}: {n}" for n in value.notes]
        return _Item(line_no, text, kind, name or value.display(), sequence=entity,
                     charges=charges or list(default_charges["peptide"]), adduct=add,
                     isomer_label=", ".join(value.isomer_labels) or None, mass=value.neutral_mass)
    if kind == "formula":
        return _Item(line_no, text, kind, name or entity, formula=entity,
                     charges=charges or list(default_charges["formula"]), adduct=add,
                     mass=chem.composition_mass(chem.parse_formula(entity)))
    return _Item(line_no, text, kind, name or f"m/z {value:.4f}", mz=value,
                 charges=charges[:1] or [1], charge_assumed=not charges, adduct=add)


def _molecule(it: _Item, slot: int, n_isotopes: int) -> Molecule:
    m = Molecule(new_id("m"), it.kind, it.name, sequence=it.sequence, formula=it.formula,
                 isomer_label=it.isomer_label, expected_rt=it.expected_rt,
                 slot=slot if slot < MAX_SLOTS else None)
    for z in it.charges:
        p = make_precursor(m, z, it.adduct, n_isotopes, mz=it.mz, charge_assumed=it.charge_assumed)
        p.expected_im = it.expected_im
        m.precursors.append(p)
    return m


def _same_mass(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) / b * 1e6 <= PPM_SAME_MASS


def parse_targets(text: str, format: str = "lines", charges: list[int] | None = None,
                  formula_charges: list[int] | None = None, adduct: str = "[M+H]",
                  n_isotopes: int = 3, group_isomers: bool = True) -> ParsedTargets:
    out = ParsedTargets()
    defaults = {"peptide": charges or [2], "formula": formula_charges or [1]}
    bundles: list[list[_Item]] = []
    if format == "csv":
        bundles = _csv_items(text, defaults, adduct, out)
    elif format == "lines":
        for no, raw in enumerate(text.splitlines(), start=1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            items = []
            for part in line.split("|"):
                try:
                    items.append(_item(no, part, defaults, adduct, out.notes))
                except (ValueError, chem.UnknownModification) as exc:
                    out.errors.append({"line": no, "text": part.strip(), "message": str(exc)})
            if items:
                bundles.append(items)
    else:
        raise ValueError(f"unknown format {format!r}")

    # Explicit bundles stay together; same-mass singles join an existing group.
    merged: list[list[_Item]] = []
    for b in bundles:
        target = None
        if group_isomers and b[0].mass is not None:
            target = next((g for g in merged if g[0].mass is not None and _same_mass(g[0].mass, b[0].mass)
                           and g[0].group == b[0].group), None)
        if target is not None:
            target += b
        else:
            merged.append(list(b))
    for b in merged:
        masses = [it.mass for it in b if it.mass is not None]
        if any(not _same_mass(m, masses[0]) for m in masses[1:]):
            out.errors.append({"line": b[0].line, "text": " | ".join(it.text for it in b),
                               "message": "molecules on one line must be isomers (same mass)"})
            continue
        g = IsomerGroup(new_id("g"), b[0].group or b[0].name)
        for slot, it in enumerate(b):
            g.molecules.append(_molecule(it, slot, n_isotopes))
        out.groups.append(asdict(g))
    if any(p["charge_assumed"] for g in out.groups for m in g["molecules"] for p in m["precursors"]):
        out.notes.append("some m/z values have no charge: assumed 1+, with only M (no isotopes)")
    return out


def _csv_items(text, defaults, adduct, out) -> list[list[_Item]]:
    rows = list(csv.DictReader(io.StringIO(text.strip())))
    by_group: dict[str, list[_Item]] = {}
    bundles: list[list[_Item]] = []
    for no, row in enumerate(rows, start=2):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        entity = row.get("sequence") or row.get("peptide") or row.get("formula") or row.get("mz") \
            or row.get("m/z")
        if not entity:
            out.errors.append({"line": no, "text": ",".join(row.values()),
                               "message": "needs a sequence, formula or mz column"})
            continue
        extra = []
        if row.get("charge"):
            extra.append("z=" + row["charge"].replace(";", ",").replace(" ", ""))
        if row.get("adduct"):
            extra.append(row["adduct"])
        text_line = " ".join([entity, *extra])
        if row.get("name"):
            text_line = f"{row['name']}: {text_line}"
        try:
            it = _item(no, text_line, defaults, adduct, out.notes)
        except (ValueError, chem.UnknownModification) as exc:
            out.errors.append({"line": no, "text": text_line, "message": str(exc)})
            continue
        it.isomer_label = row.get("isomer_label") or row.get("isomer") or it.isomer_label
        try:
            rt = row.get("rt") or row.get("expected_rt")
            im = row.get("im") or row.get("expected_im") or row.get("1/k0")
            it.expected_rt = float(rt) if rt else None
            it.expected_im = float(im) if im else None
        except ValueError:
            out.errors.append({"line": no, "text": text_line, "message": "rt and im must be numbers"})
            continue
        group = row.get("group") or row.get("isomer_group")
        if group:
            it.group = group
            if group not in by_group:
                by_group[group] = []
                bundles.append(by_group[group])
            by_group[group].append(it)
        else:
            bundles.append([it])
    return bundles

