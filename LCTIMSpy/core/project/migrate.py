"""Turn a version-1 GUI session (the workspace's saved state) into a project.

In the session every target is one m/z and every RT window is in effect one
isomer, shared by all replicates and shifted per replicate by its RT offset. So:

* each target becomes an isomer group, with one m/z molecule per window (W1, W2, ...);
* each window becomes that isomer's peak in each replicate, at the replicate's own RT;
* a 1/K0 range limit becomes the peaks' 1/K0 box;
* a sample left out for a target marks that replicate's peaks of the group excluded;
* the dataset group becomes the replicate's condition.

The charge of an m/z typed without one is unknown: it is set to 1 and flagged
(``charge_assumed``), unless the label says it ("precursor 2+", "y5++").
"""

from __future__ import annotations

import re

from ..chem import UnknownModification
from .model import (
    MAX_SLOTS,
    Condition,
    IsomerGroup,
    Molecule,
    Peak,
    Project,
    ProjectError,
    QuantSettings,
    Replicate,
    make_precursor,
    new_id,
    peakset_key,
    validate,
)

_PRECURSOR_LABEL = re.compile(r"\bprecursor\s+(\d+)\+$", re.I)
_FRAGMENT_LABEL = re.compile(r"^[abcxyz]\d+(?:-\w+)?(\++)$")


def _charge_from_label(label: str | None) -> int | None:
    if not label:
        return None
    m = _PRECURSOR_LABEL.search(label.strip())
    if m:
        return int(m.group(1))
    m = _FRAGMENT_LABEL.match(label.strip())
    return len(m.group(1)) if m else None


def _round(x: float) -> float:
    return round(float(x), 4)


def migrate_session_v1(session: dict, datasets: list[dict], name: str = "Imported session") -> Project:
    """``datasets``: the registry's entries ({id, name, group}) used to name replicates."""
    if not isinstance(session, dict) or session.get("version", 1) != 1:
        raise ProjectError("not a version-1 LCTIMSpy session")
    by_id = {d["id"]: d for d in datasets}
    project = Project(new_id("proj"), name)

    q = session.get("query") or {}
    tol = q.get("tolerance") or {}
    s = QuantSettings()
    if tol.get("unit") in ("ppm", "Da") and float(tol.get("value", 0)) > 0:
        s.tolerance_value, s.tolerance_unit = float(tol["value"]), tol["unit"]
    for k in s.mobility:
        if k in q:
            s.mobility[k] = q[k]
    s.stats = dict(session.get("stats") or {})
    project.settings = s

    conditions: dict[str, Condition] = {}
    for order, ds_id in enumerate(session.get("selected") or []):
        meta = by_id.get(ds_id, {})
        group = (meta.get("group") or "").strip()
        cond = None
        if group:
            if group not in conditions:
                conditions[group] = Condition(new_id("c"), group, slot=len(conditions) if len(conditions) < MAX_SLOTS else None)
            cond = conditions[group].id
        project.replicates.append(Replicate(new_id("r"), ds_id, meta.get("name") or ds_id, cond, order=order))
    project.conditions = list(conditions.values())

    windows = [w for w in (session.get("windows") or []) if float(w["end"]) > float(w["start"])]
    offsets = session.get("offsets") or {}
    mob_range = q.get("mobility_range")
    excluded = {(e["dataset_id"], round(float(e["target_mz"]), 6)) for e in session.get("excluded") or []}

    for t in session.get("targets") or []:
        mz = float(t["mz"])
        label = t.get("label") or f"m/z {mz:.4f}"
        z = _charge_from_label(t.get("label"))
        group = IsomerGroup(new_id("g"), label)
        names = [f"W{i + 1}" for i in range(len(windows))] or [None]
        for i, iso in enumerate(names):
            m = Molecule(new_id("m"), "mz", f"{label} {iso}" if iso else label, isomer_label=iso,
                         expected_rt=_round((windows[i]["start"] + windows[i]["end"]) / 2) if iso else None,
                         slot=i if i < MAX_SLOTS else None)
            try:
                m.precursors.append(make_precursor(m, z or 1, mz=mz, charge_assumed=z is None))
            except (ValueError, UnknownModification) as exc:
                raise ProjectError(f"target {label}: {exc}") from exc
            group.molecules.append(m)
        project.groups.append(group)
        akey = group.molecules[0].precursors[0].adduct_key
        for r in project.replicates:
            off = float(offsets.get(r.dataset_id, 0.0))
            out = (r.dataset_id, round(mz, 6)) in excluded
            peaks = [Peak(new_id("k"), _round(w["start"] + off), _round(w["end"] + off), group.molecules[i].id,
                          im_start=mob_range[0] if mob_range else None, im_end=mob_range[1] if mob_range else None,
                          source="manual", excluded=out)
                     for i, w in enumerate(windows)]
            if peaks:
                project.peaksets[peakset_key(group.id, akey, r.id)] = peaks

    errors = validate(project)
    if errors:
        raise ProjectError("; ".join(errors[:5]))
    return project
