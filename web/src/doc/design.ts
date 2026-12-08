// Experimental design edits: conditions, the control, and which replicate is in
// which condition. Pure functions that return ops, so unit-tested.

import { freeSlot } from "../lib/palette";
import { newId } from "./ops";
import type { Condition, Op, Project } from "./types";

/** A new condition, named after its place, with the first free colour; the first one is the control. */
export function addConditionOps(project: Project, name?: string): Op[] {
  const taken = new Set(project.conditions.map((c) => c.name.toLowerCase()));
  let n = project.conditions.length + 1;
  let auto = `Condition ${n}`;
  while (taken.has(auto.toLowerCase())) auto = `Condition ${++n}`;
  const value: Condition = {
    id: newId("c"), name: name?.trim() || auto, is_control: !project.conditions.some((c) => c.is_control),
    slot: freeSlot(project.conditions.map((c) => c.slot)),
  };
  return [{ op: "insert", kind: "condition", value: { ...value } }];
}

/** Rename a condition; refuses an empty name or one another condition has. */
export function renameOps(project: Project, id: string, name: string): Op[] {
  const clean = name.trim();
  const c = project.conditions.find((x) => x.id === id);
  if (!c || !clean || clean === c.name) return [];
  if (project.conditions.some((x) => x.id !== id && x.name.toLowerCase() === clean.toLowerCase())) return [];
  return [{ op: "set", id, field: "name", value: clean }];
}

/** Make one condition the control (there is at most one). */
export function setControlOps(project: Project, id: string): Op[] {
  return project.conditions
    .filter((c) => c.is_control !== (c.id === id))
    .map((c) => ({ op: "set", id: c.id, field: "is_control", value: c.id === id }));
}

/** Put replicates in a condition (null: none); only the ones that change. */
export function assignOps(project: Project, replicateIds: Iterable<string>, conditionId: string | null): Op[] {
  const ids = new Set(replicateIds);
  return project.replicates
    .filter((r) => ids.has(r.id) && r.condition_id !== conditionId)
    .map((r) => ({ op: "set", id: r.id, field: "condition_id", value: conditionId }));
}

/** The condition a run name suggests: the name without a trailing replicate number ("Ctrl_2" -> "Ctrl"). */
export function nameStem(name: string): string {
  return name.replace(/[\s_.-]*(?:rep|r)?\d+$/i, "").replace(/[\s_.-]+$/, "") || name;
}

/**
 * Conditions guessed from replicate names, when they fall into 2 or more groups
 * of 2 or more runs each: new conditions for stems no condition has yet, and the
 * assignments. Null when the names do not suggest a design.
 */
export function guessDesignOps(project: Project): Op[] | null {
  const byStem = new Map<string, string[]>();
  for (const r of project.replicates) {
    const s = nameStem(r.name);
    byStem.set(s, [...(byStem.get(s) ?? []), r.id]);
  }
  if (byStem.size < 2 || [...byStem.values()].some((ids) => ids.length < 2)) return null;
  const ops: Op[] = [];
  let p = project;
  for (const [stem, ids] of byStem) {
    let cond = p.conditions.find((c) => c.name.toLowerCase() === stem.toLowerCase());
    if (!cond) {
      const [ins] = addConditionOps(p, stem);
      cond = (ins as { value: Condition }).value;
      ops.push(ins);
      p = { ...p, conditions: [...p.conditions, cond] };
    }
    ops.push(...assignOps(p, ids, cond.id));
  }
  return ops.length ? ops : null;
}
