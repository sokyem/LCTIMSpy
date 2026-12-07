// The target tree as a flat list of visible rows (for a virtualised list), and
// the keyboard moves over it. A group of one molecule is drawn as the molecule
// alone; isomer groups show the group with a row per isomer under it.

import type { IsomerGroup, Molecule, Precursor, Project, Transition } from "./types";

export type NodeKind = "group" | "molecule" | "precursor" | "transition";

export interface TreeRow {
  id: string;
  kind: NodeKind;
  depth: number;
  parentId: string | null;
  hasChildren: boolean;
  open: boolean;
  groupId: string;
  moleculeId: string | null;
  precursorId: string | null;
}

/** Open state per node id; missing ids use the default (groups and molecules open). */
export type OpenState = Record<string, boolean>;

export const defaultOpen = (kind: NodeKind) => kind === "group" || kind === "molecule";
export const isOpen = (open: OpenState, id: string, kind: NodeKind) => open[id] ?? defaultOpen(kind);

export function flattenTree(project: Project, open: OpenState): TreeRow[] {
  const rows: TreeRow[] = [];
  const pushPrecursor = (g: IsomerGroup, m: Molecule, p: Precursor, depth: number, parentId: string) => {
    const o = p.transitions.length > 0 && isOpen(open, p.id, "precursor");
    rows.push({ id: p.id, kind: "precursor", depth, parentId, hasChildren: p.transitions.length > 0, open: o,
                groupId: g.id, moleculeId: m.id, precursorId: p.id });
    if (o)
      for (const t of p.transitions)
        rows.push({ id: t.id, kind: "transition", depth: depth + 1, parentId: p.id, hasChildren: false, open: false,
                    groupId: g.id, moleculeId: m.id, precursorId: p.id });
  };
  const pushMolecule = (g: IsomerGroup, m: Molecule, depth: number, parentId: string | null) => {
    const o = m.precursors.length > 0 && isOpen(open, m.id, "molecule");
    rows.push({ id: m.id, kind: "molecule", depth, parentId, hasChildren: m.precursors.length > 0, open: o,
                groupId: g.id, moleculeId: m.id, precursorId: null });
    if (o) for (const p of m.precursors) pushPrecursor(g, m, p, depth + 1, m.id);
  };
  for (const g of project.groups) {
    if (g.molecules.length === 1) {
      pushMolecule(g, g.molecules[0], 0, null);
      continue;
    }
    const o = g.molecules.length > 0 && isOpen(open, g.id, "group");
    rows.push({ id: g.id, kind: "group", depth: 0, parentId: null, hasChildren: g.molecules.length > 0, open: o,
                groupId: g.id, moleculeId: null, precursorId: null });
    if (o) for (const m of g.molecules) pushMolecule(g, m, 1, g.id);
  }
  return rows;
}

export interface NodeContext {
  group: IsomerGroup;
  molecule: Molecule | null;
  precursor: Precursor | null;
  transition: Transition | null;
}

/** The group, molecule, precursor and transition a node id sits in (null if gone). */
export function nodeContext(project: Project, id: string | null): NodeContext | null {
  if (!id) return null;
  for (const g of project.groups) {
    if (g.id === id) return { group: g, molecule: null, precursor: null, transition: null };
    for (const m of g.molecules) {
      if (m.id === id) return { group: g, molecule: m, precursor: null, transition: null };
      for (const p of m.precursors) {
        if (p.id === id) return { group: g, molecule: m, precursor: p, transition: null };
        for (const t of p.transitions) if (t.id === id) return { group: g, molecule: m, precursor: p, transition: t };
      }
    }
  }
  return null;
}

/**
 * The precursor whose traces a node shows: itself, a transition's parent, or
 * the first precursor under a molecule or group. With a group selected, all of
 * its isomers' peaks are shown on that precursor's chromatograms.
 */
export function displayPrecursor(project: Project, id: string | null): (NodeContext & { precursor: Precursor }) | null {
  const ctx = nodeContext(project, id);
  if (!ctx) return null;
  if (ctx.precursor) return ctx as NodeContext & { precursor: Precursor };
  const molecules = ctx.molecule ? [ctx.molecule] : ctx.group.molecules;
  for (const m of molecules)
    if (m.precursors[0]) return { ...ctx, molecule: ctx.molecule ?? m, precursor: m.precursors[0] };
  return null;
}

export type TreeKey = "ArrowUp" | "ArrowDown" | "ArrowLeft" | "ArrowRight" | "Home" | "End";

/**
 * What a key does on the tree: the row to select, and/or a node to open or close.
 * Left closes an open node, else goes to the parent; Right opens a closed node,
 * else goes to the first child.
 */
export function treeKey(
  rows: TreeRow[],
  selected: string | null,
  key: TreeKey,
): { select?: string; toggle?: { id: string; open: boolean } } {
  if (!rows.length) return {};
  const i = selected ? rows.findIndex((r) => r.id === selected) : -1;
  if (i < 0) return { select: rows[key === "End" || key === "ArrowUp" ? rows.length - 1 : 0].id };
  const row = rows[i];
  switch (key) {
    case "ArrowUp":
      return { select: rows[Math.max(0, i - 1)].id };
    case "ArrowDown":
      return { select: rows[Math.min(rows.length - 1, i + 1)].id };
    case "Home":
      return { select: rows[0].id };
    case "End":
      return { select: rows[rows.length - 1].id };
    case "ArrowLeft":
      if (row.hasChildren && row.open) return { toggle: { id: row.id, open: false } };
      return row.parentId ? { select: row.parentId } : {};
    case "ArrowRight":
      if (row.hasChildren && !row.open) return { toggle: { id: row.id, open: true } };
      if (row.hasChildren && rows[i + 1]?.parentId === row.id) return { select: rows[i + 1].id };
      return {};
  }
}

/** Every node id with children set to ``open`` (expand or collapse all). */
export function setAll(project: Project, open: boolean): OpenState {
  const out: OpenState = {};
  for (const g of project.groups) {
    out[g.id] = open;
    for (const m of g.molecules) {
      out[m.id] = open;
      for (const p of m.precursors) out[p.id] = open;
    }
  }
  return out;
}

/** Short text for a node: what Skyline shows in its tree. */
export function nodeLabel(ctx: NodeContext, kind: NodeKind): string {
  if (kind === "group") return ctx.group.label;
  if (kind === "molecule" && ctx.molecule) return ctx.molecule.name;
  if (kind === "precursor" && ctx.precursor) return precursorLabel(ctx.precursor);
  if (kind === "transition" && ctx.transition) return ctx.transition.label || ctx.transition.mz.toFixed(4);
  return "";
}

export function precursorLabel(p: Precursor): string {
  const z = `${p.charge}${p.charge_assumed ? "?" : ""}+`;
  const adduct = p.adduct === "[M+H]" ? "" : ` ${p.adduct}`;
  return `${p.mz.toFixed(4)} ${z}${adduct}`;
}

/** Ids of the nodes that must be open for ``id``'s row to be visible. */
export function ancestors(project: Project, id: string): string[] {
  const ctx = nodeContext(project, id);
  if (!ctx) return [];
  const out: string[] = [];
  const multi = ctx.group.molecules.length > 1;
  if (multi && ctx.molecule) out.push(ctx.group.id);
  if (ctx.molecule && ctx.precursor) out.push(ctx.molecule.id);
  if (ctx.precursor && ctx.transition) out.push(ctx.precursor.id);
  return out;
}

/** The replicate after/before ``current`` (wrapping), for Alt+arrows. */
export function stepReplicate(ids: string[], current: string | null, delta: 1 | -1): string | null {
  if (!ids.length) return null;
  const i = current ? ids.indexOf(current) : -1;
  if (i < 0) return ids[delta > 0 ? 0 : ids.length - 1];
  return ids[(i + delta + ids.length) % ids.length];
}
