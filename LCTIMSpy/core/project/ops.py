"""Edits to a project as data: every change is an op, and every op has an inverse.

An op is a small JSON object. ``apply_ops`` applies a list of them atomically
(all or nothing: the document is validated afterwards and rolled back if it is
inconsistent) and returns the ops that undo the whole list. The client keeps a
mirror of the document and applies the same ops, so a change travels as a few
hundred bytes, not the whole document.

    {"op": "set", "id": ID, "field": F, "value": V}
        One field of the project, a group, molecule, precursor, transition,
        replicate, condition or peak. Moving or resizing a peak (RT or 1/K0)
        makes it manual. Changing a molecule's sequence, formula or mass
        recomputes the m/z of its precursors and transitions.
    {"op": "insert", "kind": K, "parent": P, "index": I, "value": {...}}
        K is group | molecule | precursor | transition | replicate | condition | peak.
        P is the parent's id (a peak set key for a peak; omitted for groups,
        replicates and conditions). I is optional (default: append).
    {"op": "remove", "id": ID}
        Also removes what depends on it: a group's or replicate's peak sets, a
        molecule's peaks, the peak sets of a charge state no isomer has any more;
        replicates of a removed condition lose their condition.
    {"op": "move", "id": ID, "index": I}
        Reorder within the same parent.
    {"op": "set_peaks", "key": KEY, "peaks": [...] | null}
        Replace a whole peak set (null deletes it). Auto-picking uses this.
    {"op": "settings", "value": {field: value, ...}}
        Change quantification settings (nested dicts are replaced whole).
"""

from __future__ import annotations

from dataclasses import asdict, fields

from .model import (
    Condition,
    IsomerGroup,
    Molecule,
    Peak,
    Precursor,
    Project,
    ProjectError,
    QuantSettings,
    Replicate,
    Transition,
    _build,
    _group,
    _molecule,
    _precursor,
    _transition,
    refresh_masses,
    split_peakset_key,
    validate,
)

SETTABLE = {
    Project: {"name", "notes"},
    IsomerGroup: {"label"},
    Molecule: {"name", "sequence", "formula", "neutral_mass", "isomer_label", "expected_rt", "slot"},
    Precursor: {"expected_im", "expected_ccs"},
    Transition: {"quantitative", "label", "slot"},
    Replicate: {"name", "condition_id", "batch", "order", "excluded", "cid_dataset_id"},
    Condition: {"name", "is_control", "slot"},
    Peak: {"rt_start", "rt_end", "im_start", "im_end", "molecule_id", "excluded", "note", "source"},
}
MASS_FIELDS = {"sequence", "formula", "neutral_mass"}
PEAK_BOUNDS = {"rt_start", "rt_end", "im_start", "im_end"}
BUILDERS = {
    "group": _group, "molecule": _molecule, "precursor": _precursor, "transition": _transition,
    "replicate": lambda d: _build(Replicate, d), "condition": lambda d: _build(Condition, d),
    "peak": lambda d: _build(Peak, d),
}


class OpError(ProjectError):
    """An op that cannot be applied (unknown id or field, bad value)."""


# ---- locating things ------------------------------------------------------------------

def _locate(project: Project, node_id: str):
    """(object, kind, parent list, parent id) for any id, or raise OpError."""
    if node_id == project.id:
        return project, "project", None, None
    for lst, kind in ((project.replicates, "replicate"), (project.conditions, "condition")):
        for x in lst:
            if x.id == node_id:
                return x, kind, lst, None
    for g in project.groups:
        if g.id == node_id:
            return g, "group", project.groups, None
        for m in g.molecules:
            if m.id == node_id:
                return m, "molecule", g.molecules, g.id
            for p in m.precursors:
                if p.id == node_id:
                    return p, "precursor", m.precursors, m.id
                for t in p.transitions:
                    if t.id == node_id:
                        return t, "transition", p.transitions, p.id
    for key, peaks in project.peaksets.items():
        for k in peaks:
            if k.id == node_id:
                return k, "peak", peaks, key
    raise OpError(f"no item with id {node_id!r}")


def _parent_list(project: Project, kind: str, parent: str | None) -> list:
    if kind == "group":
        return project.groups
    if kind == "replicate":
        return project.replicates
    if kind == "condition":
        return project.conditions
    if kind == "peak":
        if not parent:
            raise OpError("a peak is inserted into a peak set: give its key as parent")
        split_peakset_key(parent)
        return project.peaksets.setdefault(parent, [])
    want = {"molecule": "group", "precursor": "molecule", "transition": "precursor"}.get(kind)
    if want is None:
        raise OpError(f"cannot insert a {kind!r}")
    obj, pkind, _, _ = _locate(project, parent or "")
    if pkind != want:
        raise OpError(f"a {kind} goes into a {want}, not a {pkind}")
    return {"group": lambda o: o.molecules, "molecule": lambda o: o.precursors,
            "precursor": lambda o: o.transitions}[want](obj)


def _peaks_json(peaks) -> list[dict] | None:
    return None if peaks is None else [asdict(k) for k in peaks]


# ---- the ops ---------------------------------------------------------------------------

def _set(project: Project, op: dict) -> list[dict]:
    obj, kind, _, _ = _locate(project, op["id"])
    name = op.get("field")
    if name not in SETTABLE[type(obj)]:
        raise OpError(f"{kind} field {name!r} cannot be set")
    value = op.get("value")
    old = getattr(obj, name)
    inverse = [{"op": "set", "id": op["id"], "field": name, "value": old}]
    if kind == "peak" and name in PEAK_BOUNDS and obj.source != "manual":
        inverse.append({"op": "set", "id": op["id"], "field": "source", "value": obj.source})
        obj.source = "manual"
    setattr(obj, name, value)
    return inverse


def _insert(project: Project, op: dict) -> list[dict]:
    kind = op.get("kind")
    if kind not in BUILDERS:
        raise OpError(f"cannot insert a {kind!r}")
    value = BUILDERS[kind](op.get("value") or {})
    lst = _parent_list(project, kind, op.get("parent"))
    index = op.get("index")
    index = len(lst) if index is None else max(0, min(int(index), len(lst)))
    lst.insert(index, value)
    return [{"op": "remove", "id": value.id}]


def _dependent_peaksets(project: Project, kind: str, obj, parent_id) -> dict[str, list | None]:
    """Peak sets that removing ``obj`` changes: key -> new peaks (None = removed)."""
    out: dict[str, list | None] = {}
    if kind == "group":
        out = {k: None for k in project.peaksets if split_peakset_key(k)[0] == obj.id}
    elif kind == "replicate":
        out = {k: None for k in project.peaksets if split_peakset_key(k)[2] == obj.id}
    elif kind == "molecule":
        for k, peaks in project.peaksets.items():
            if split_peakset_key(k)[0] == parent_id and any(p.molecule_id == obj.id for p in peaks):
                out[k] = [p for p in peaks if p.molecule_id != obj.id]
    elif kind == "precursor":
        group = next(g for g in project.groups if any(m.id == parent_id for m in g.molecules))
        others = {p.adduct_key for m in group.molecules for p in m.precursors if p is not obj}
        if obj.adduct_key not in others:
            out = {k: None for k in project.peaksets
                   if split_peakset_key(k)[:2] == (group.id, obj.adduct_key)}
    return out


def _remove(project: Project, op: dict) -> list[dict]:
    obj, kind, lst, parent_id = _locate(project, op["id"])
    if kind == "project":
        raise OpError("the project itself cannot be removed")
    inverse: list[dict] = []
    for key, peaks in _dependent_peaksets(project, kind, obj, parent_id).items():
        inverse += _set_peaks(project, {"key": key, "peaks": _peaks_json(peaks)})
    if kind == "condition":
        for r in project.replicates:
            if r.condition_id == obj.id:
                inverse += _set(project, {"id": r.id, "field": "condition_id", "value": None})
    index = lst.index(obj)
    lst.pop(index)
    parent = parent_id
    if kind == "peak":
        parent = parent_id          # the peak set key
    inverse.insert(0, {"op": "insert", "kind": kind, "parent": parent, "index": index,
                       "value": asdict(obj)})
    return inverse


def _move(project: Project, op: dict) -> list[dict]:
    obj, kind, lst, _ = _locate(project, op["id"])
    if lst is None:
        raise OpError("the project cannot be moved")
    old = lst.index(obj)
    lst.pop(old)
    lst.insert(max(0, min(int(op.get("index", 0)), len(lst))), obj)
    return [{"op": "move", "id": obj.id, "index": old}]


def _set_peaks(project: Project, op: dict) -> list[dict]:
    key = op["key"]
    split_peakset_key(key)
    old = _peaks_json(project.peaksets.get(key))
    new = op.get("peaks")
    if new is None:
        project.peaksets.pop(key, None)
    else:
        project.peaksets[key] = [BUILDERS["peak"](d) for d in new]
    return [{"op": "set_peaks", "key": key, "peaks": old}]


def _settings(project: Project, op: dict) -> list[dict]:
    value = op.get("value") or {}
    names = {f.name for f in fields(QuantSettings)}
    bad = set(value) - names
    if bad:
        raise OpError(f"unknown settings: {', '.join(sorted(bad))}")
    old = {k: getattr(project.settings, k) for k in value}
    for k, v in value.items():
        setattr(project.settings, k, v)
    return [{"op": "settings", "value": old}]


HANDLERS = {"set": _set, "insert": _insert, "remove": _remove, "move": _move,
            "set_peaks": _set_peaks, "settings": _settings}


def _needs_mass_refresh(op: dict) -> bool:
    return (op.get("op") == "set" and op.get("field") in MASS_FIELDS) or \
           (op.get("op") in ("insert",) and op.get("kind") in ("molecule", "precursor", "transition"))


def apply_ops(project: Project, ops: list[dict]) -> list[dict]:
    """Apply ``ops`` in order; return the ops that undo them all (apply in order).

    On any failure -- an op that cannot be applied, or a document that is no
    longer consistent -- everything is rolled back and OpError is raised.
    """
    if not isinstance(ops, list) or not ops:
        raise OpError("no ops")
    undo_steps: list[list[dict]] = []
    refresh = False
    try:
        for op in ops:
            if not isinstance(op, dict) or op.get("op") not in HANDLERS:
                raise OpError(f"unknown op {op.get('op') if isinstance(op, dict) else op!r}")
            try:
                undo_steps.append(HANDLERS[op["op"]](project, op))
            except (KeyError, TypeError, ValueError) as exc:
                if isinstance(exc, OpError):
                    raise
                raise OpError(f"bad {op['op']} op: {exc}") from exc
            refresh = refresh or _needs_mass_refresh(op)
        if refresh:
            refresh_masses(project)
        errors = validate(project)
        if errors:
            raise OpError("; ".join(errors[:5]))
    except Exception:
        for step in reversed(undo_steps):
            for inv in step:
                HANDLERS[inv["op"]](project, inv)
        if refresh:
            try:
                refresh_masses(project)
            except Exception:  # noqa: BLE001 - the rollback restored a valid definition
                pass
        raise
    return [inv for step in reversed(undo_steps) for inv in step]
