// Applies the server's edit ops (LCTIMSpy/core/project/ops.py) to the client's
// copy of the document, so an edit travels as a few ops instead of the whole
// document. Pure: returns a new Project, or null when the client cannot
// reproduce the result faithfully (an op that makes the server recompute
// masses, or anything unexpected). On null the caller fetches the document.

import type { Op, Peak, Precursor, Project } from "./types";

const MASS_FIELDS = new Set(["sequence", "formula", "neutral_mass"]);
const PEAK_BOUNDS = new Set(["rt_start", "rt_end", "im_start", "im_end"]);

class Unsupported extends Error {}

type Located =
  | { kind: "project"; obj: Project; list: null; parent: null }
  | { kind: string; obj: Record<string, unknown>; list: unknown[]; parent: string | null };

function locate(p: Project, id: string): Located {
  if (id === p.id) return { kind: "project", obj: p, list: null, parent: null };
  for (const r of p.replicates) if (r.id === id) return { kind: "replicate", obj: r as never, list: p.replicates, parent: null };
  for (const c of p.conditions) if (c.id === id) return { kind: "condition", obj: c as never, list: p.conditions, parent: null };
  for (const g of p.groups) {
    if (g.id === id) return { kind: "group", obj: g as never, list: p.groups, parent: null };
    for (const m of g.molecules) {
      if (m.id === id) return { kind: "molecule", obj: m as never, list: g.molecules, parent: g.id };
      for (const pr of m.precursors) {
        if (pr.id === id) return { kind: "precursor", obj: pr as never, list: m.precursors, parent: m.id };
        for (const t of pr.transitions)
          if (t.id === id) return { kind: "transition", obj: t as never, list: pr.transitions, parent: pr.id };
      }
    }
  }
  for (const [key, peaks] of Object.entries(p.peaksets))
    for (const k of peaks) if (k.id === id) return { kind: "peak", obj: k as never, list: peaks, parent: key };
  throw new Unsupported(`no item ${id}`);
}

const adductKey = (pr: Pick<Precursor, "charge" | "adduct">) => `${pr.charge}${pr.adduct}`;
const keyParts = (key: string) => key.split("|");

function parentList(p: Project, kind: string, parent: string | null | undefined): unknown[] {
  if (kind === "group") return p.groups;
  if (kind === "replicate") return p.replicates;
  if (kind === "condition") return p.conditions;
  if (kind === "peak") {
    if (!parent) throw new Unsupported("peak without key");
    return (p.peaksets[parent] ??= []);
  }
  // Inserting a molecule, precursor or transition makes the server recompute masses.
  throw new Unsupported(`insert ${kind}`);
}

function removeDependents(p: Project, kind: string, obj: Record<string, unknown>, parent: string | null) {
  const id = obj.id as string;
  if (kind === "group" || kind === "replicate") {
    const at = kind === "group" ? 0 : 2;
    for (const key of Object.keys(p.peaksets)) if (keyParts(key)[at] === id) delete p.peaksets[key];
  } else if (kind === "molecule") {
    for (const [key, peaks] of Object.entries(p.peaksets))
      if (keyParts(key)[0] === parent && peaks.some((k) => k.molecule_id === id))
        p.peaksets[key] = peaks.filter((k) => k.molecule_id !== id);
  } else if (kind === "precursor") {
    const group = p.groups.find((g) => g.molecules.some((m) => m.id === parent));
    if (!group) return;
    const mine = adductKey(obj as unknown as Precursor);
    const others = new Set(
      group.molecules.flatMap((m) => m.precursors.filter((x) => x.id !== id).map(adductKey)),
    );
    if (!others.has(mine))
      for (const key of Object.keys(p.peaksets)) {
        const [g, a] = keyParts(key);
        if (g === group.id && a === mine) delete p.peaksets[key];
      }
  } else if (kind === "condition") {
    for (const r of p.replicates) if (r.condition_id === id) r.condition_id = null;
  }
}

function applyOne(p: Project, op: Op): void {
  switch (op.op) {
    case "set": {
      if (MASS_FIELDS.has(op.field)) throw new Unsupported("mass change");
      const loc = locate(p, op.id);
      const obj = loc.obj as Record<string, unknown>;
      if (!(op.field in obj)) throw new Unsupported(`field ${op.field}`);
      if (loc.kind === "peak" && PEAK_BOUNDS.has(op.field)) obj.source = "manual";
      obj[op.field] = op.value;
      return;
    }
    case "insert": {
      const list = parentList(p, op.kind, op.parent);
      const value = structuredClone(op.value);
      const i = op.index == null ? list.length : Math.max(0, Math.min(op.index, list.length));
      list.splice(i, 0, value);
      return;
    }
    case "remove": {
      const loc = locate(p, op.id);
      if (loc.kind === "project" || !loc.list) throw new Unsupported("remove project");
      removeDependents(p, loc.kind, loc.obj as Record<string, unknown>, loc.parent);
      const i = loc.list.indexOf(loc.obj);
      if (i >= 0) loc.list.splice(i, 1);
      return;
    }
    case "move": {
      const loc = locate(p, op.id);
      if (!loc.list) throw new Unsupported("move project");
      const i = loc.list.indexOf(loc.obj);
      loc.list.splice(i, 1);
      loc.list.splice(Math.max(0, Math.min(op.index, loc.list.length)), 0, loc.obj);
      return;
    }
    case "set_peaks": {
      if (op.peaks == null) delete p.peaksets[op.key];
      else p.peaksets[op.key] = structuredClone(op.peaks) as Peak[];
      return;
    }
    case "settings": {
      p.settings = { ...p.settings, ...structuredClone(op.value) };
      return;
    }
    default:
      throw new Unsupported("unknown op");
  }
}

/** The document after ``ops``, or null if the client should fetch it instead. */
export function applyOps(project: Project, ops: Op[]): Project | null {
  const next = structuredClone(project);
  try {
    for (const op of ops) applyOne(next, op);
  } catch (e) {
    if (e instanceof Unsupported || e instanceof TypeError) return null;
    throw e;
  }
  return next;
}

/**
 * The peak sets ``ops`` change directly (peaks moved, added, removed or replaced),
 * looked up in the document as it was before them. Their results go stale, so the
 * client asks for them to be integrated again. Changes that reach every peak set
 * (settings, masses) are left to an explicit Integrate.
 */
export function touchedPeaksets(before: Project, ops: Op[]): string[] {
  const keyOfPeak = new Map<string, string>();
  for (const [key, peaks] of Object.entries(before.peaksets)) for (const k of peaks) keyOfPeak.set(k.id, key);
  const out = new Set<string>();
  for (const op of ops) {
    if (op.op === "set_peaks") out.add(op.key);
    else if (op.op === "insert" && op.kind === "peak" && op.parent) out.add(op.parent);
    else if ((op.op === "set" || op.op === "remove") && keyOfPeak.has(op.id)) out.add(keyOfPeak.get(op.id)!);
  }
  return [...out];
}

/** A new random id with the server's prefixes (``k_`` for a peak). */
export function newId(prefix: string): string {
  const b = new Uint8Array(5);
  crypto.getRandomValues(b);
  return `${prefix}_${Array.from(b, (x) => x.toString(16).padStart(2, "0")).join("")}`;
}
