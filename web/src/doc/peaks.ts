// Peak edits as ops: moving bounds, setting a peak where there is none, copying
// one replicate's bounds to the others, the 1/K0 box. Pure, so unit-tested.

import { newId } from "./ops";
import type { Op, Peak, Project } from "./types";

/** Bounds are kept to 4 decimals (0.006 s in RT, 0.0001 in 1/K0). */
export const r4 = (x: number) => Math.round(x * 1e4) / 1e4;

/** A peak and the key of its peak set, or null. */
export function findPeak(project: Project, peakId: string | null): { peak: Peak; key: string } | null {
  if (!peakId) return null;
  for (const [key, peaks] of Object.entries(project.peaksets)) {
    const peak = peaks.find((k) => k.id === peakId);
    if (peak) return { peak, key };
  }
  return null;
}

/** The peak of ``moleculeId`` in a peak set (an isomer has at most one per set). */
export function peakOf(project: Project, key: string, moleculeId: string | null): Peak | null {
  return project.peaksets[key]?.find((k) => k.molecule_id === moleculeId) ?? null;
}

type Fields = Partial<Pick<Peak, "rt_start" | "rt_end" | "im_start" | "im_end" | "excluded" | "note">>;

/** ``set`` ops for the fields of ``peak`` that ``change`` alters. */
export function setOps(peak: Peak, change: Fields): Op[] {
  const ops: Op[] = [];
  for (const [field, value] of Object.entries(change) as [keyof Fields, unknown][]) {
    if (value === undefined) continue;
    const v = typeof value === "number" ? r4(value) : value;
    if (peak[field] !== v) ops.push({ op: "set", id: peak.id, field, value: v });
  }
  return ops;
}

/** A new manual peak for an isomer. */
export function newPeak(moleculeId: string | null, rt: [number, number], im: [number, number] | null = null): Peak {
  return {
    id: newId("k"), molecule_id: moleculeId, rt_start: r4(Math.min(...rt)), rt_end: r4(Math.max(...rt)),
    im_start: im ? r4(Math.min(...im)) : null, im_end: im ? r4(Math.max(...im)) : null,
    source: "manual", excluded: false, note: "",
  };
}

/**
 * Give ``moleculeId`` the RT bounds ``rt`` in peak set ``key``: moves its peak, or
 * adds one. Empty when nothing changes.
 */
export function setBoundsOps(project: Project, key: string, moleculeId: string | null, rt: [number, number]): Op[] {
  const [a, b] = [Math.min(...rt), Math.max(...rt)];
  if (!(b > a)) return [];
  const peak = peakOf(project, key, moleculeId);
  if (peak) return setOps(peak, { rt_start: a, rt_end: b });
  return [{ op: "insert", kind: "peak", parent: key, value: newPeak(moleculeId, [a, b]) as never }];
}

/**
 * Copy a peak's bounds (RT, and the 1/K0 box if it has one) to the same isomer in
 * every other replicate of ``keys`` (Skyline's "apply peak to all").
 */
export function applyToAllOps(project: Project, source: Peak, keys: string[]): Op[] {
  const im: [number, number] | null = source.im_start != null && source.im_end != null ? [source.im_start, source.im_end] : null;
  const ops: Op[] = [];
  for (const key of keys) {
    const peak = peakOf(project, key, source.molecule_id);
    if (peak?.id === source.id) continue;
    if (peak) ops.push(...setOps(peak, { rt_start: source.rt_start, rt_end: source.rt_end, im_start: im?.[0] ?? null, im_end: im?.[1] ?? null }));
    else ops.push({ op: "insert", kind: "peak", parent: key, value: newPeak(source.molecule_id, [source.rt_start, source.rt_end], im) as never });
  }
  return ops;
}

/** The peak set keys of one charge state (``prefix`` is "group|charge+adduct") across replicates, in replicate order. */
export function keysAcross(project: Project, prefix: string, includeExcluded = false): string[] {
  return project.replicates.filter((r) => includeExcluded || !r.excluded).map((r) => `${prefix}|${r.id}`);
}
