// Pure helpers for the analysis workspace: stacked subplots, band edits, alignment.
// Kept free of React and Plotly so they are unit-tested.

import type { RtWindow } from "./relayout";

/** Vertical domains [bottom, top] for ``n`` stacked rows, first row on top. */
export function stackedDomains(n: number, gap = 0.04): [number, number][] {
  if (n <= 0) return [];
  const g = n > 1 ? gap : 0;
  const h = (1 - g * (n - 1)) / n;
  return Array.from({ length: n }, (_, i) => {
    const top = 1 - i * (h + g);
    return [Math.max(0, round6(top - h)), round6(top)];
  });
}

/** Plotly axis ids for row ``i``: "y", "y2", ... (the layout key is "yaxis", "yaxis2", ...). */
export const yId = (i: number) => (i === 0 ? "y" : `y${i + 1}`);
export const yKey = (i: number) => (i === 0 ? "yaxis" : `yaxis${i + 1}`);

const round6 = (x: number) => Math.round(x * 1e6) / 1e6;

/**
 * Per-shape x edits from a ``plotly_relayout`` payload: shape index -> [x0, x1].
 * Handles both per-key updates and a whole ``shapes`` array. ``current`` gives
 * the shapes' x0/x1 before the edit, so a key that only moves one edge keeps the other.
 */
export function shapeEdits(payload: Record<string, unknown>, current: [number, number][]): Map<number, [number, number]> {
  const out = new Map<number, [number, number]>();
  const whole = payload["shapes"];
  if (Array.isArray(whole)) {
    whole.forEach((s, i) => {
      if (i >= current.length || !s || typeof s !== "object") return;
      const x0 = num((s as { x0?: unknown }).x0);
      const x1 = num((s as { x1?: unknown }).x1);
      if (x0 != null && x1 != null && (x0 !== current[i][0] || x1 !== current[i][1])) out.set(i, [x0, x1]);
    });
  }
  for (const [key, value] of Object.entries(payload)) {
    const m = /^shapes\[(\d+)\]\.(x0|x1)$/.exec(key);
    if (!m) continue;
    const i = Number(m[1]);
    const v = num(value);
    if (i >= current.length || v == null) continue;
    const e = out.get(i) ?? [...current[i]] as [number, number];
    e[m[2] === "x0" ? 0 : 1] = v;
    out.set(i, e);
  }
  for (const [i, [a, b]] of out) out.set(i, [Math.min(a, b), Math.max(a, b)]);
  return out;
}

/** True when an edit shifted both edges by the same amount (a drag, not a resize). */
export function isMove(before: [number, number], after: [number, number], tol = 2e-3): boolean {
  const d0 = after[0] - before[0];
  const d1 = after[1] - before[1];
  return Math.abs(d0 - d1) <= tol && Math.abs(d0) > 0;
}

/**
 * RT offset for a sample whose peak apexes are ``apexes``, relative to the
 * reference sample's ``refApexes`` (both in RT order). The median shift of
 * matched peaks, so one misdetected peak does not drag the whole sample.
 * Null when there is nothing to match.
 */
export function alignOffset(refApexes: number[], apexes: number[]): number | null {
  const n = Math.min(refApexes.length, apexes.length);
  if (!n) return null;
  const a = [...refApexes].sort((x, y) => x - y).slice(0, n);
  const b = [...apexes].sort((x, y) => x - y).slice(0, n);
  const d = a.map((v, i) => b[i] - v).sort((x, y) => x - y);
  const mid = Math.floor(n / 2);
  return n % 2 ? d[mid] : (d[mid - 1] + d[mid]) / 2;
}

/** Shift windows by ``offset`` minutes (to draw a sample's own windows). */
export function shifted(windows: RtWindow[], offset: number): RtWindow[] {
  return windows.map((w) => ({ start: w.start + offset, end: w.end + offset }));
}

/** Deterministic jitter in [-1, 1] from a string, so points do not dance between renders. */
export function jitter(key: string): number {
  let h = 2166136261;
  for (let i = 0; i < key.length; i++) {
    h ^= key.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) / 0xffffffff) * 2 - 1;
}

export interface ExcludeKey {
  dataset_id: string;
  target_mz: number;
}

export const sameKey = (a: ExcludeKey, b: ExcludeKey) =>
  a.dataset_id === b.dataset_id && Math.abs(a.target_mz - b.target_mz) < 1e-6;

/** Toggle membership of ``key`` in ``list`` (returns a new list). */
export function toggleKey(list: ExcludeKey[], key: ExcludeKey): ExcludeKey[] {
  return list.some((k) => sameKey(k, key)) ? list.filter((k) => !sameKey(k, key)) : [...list, key];
}

/** Five-number summary for drawing a box over the included points only. */
export function quartiles(values: number[]): { q1: number; median: number; q3: number; lo: number; hi: number } | null {
  const v = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (!v.length) return null;
  const q = (p: number) => {
    const pos = (v.length - 1) * p;
    const lo = Math.floor(pos);
    const hi = Math.ceil(pos);
    return v[lo] + (v[hi] - v[lo]) * (pos - lo);
  };
  return { q1: q(0.25), median: q(0.5), q3: q(0.75), lo: v[0], hi: v[v.length - 1] };
}

const AUTORANGE = { x: /^xaxis\d*\.autorange$/, y: /^yaxis\d*\.autorange$/ };
const RANGE_LO = { x: /^xaxis\d*\.range\[0\]$/, y: /^yaxis\d*\.range\[0\]$/ };
const RANGE_HI = { x: /^xaxis\d*\.range\[1\]$/, y: /^yaxis\d*\.range\[1\]$/ };

/**
 * A zoom read from a ``plotly_relayout`` payload, for any subplot's x (or y) axis:
 * ``[lo, hi]`` for a new range, ``null`` for a reset (autorange), ``undefined``
 * when the payload does not touch that axis (a shape edit, a selection, ...).
 */
export function axisRange(payload: Record<string, unknown>, axis: "x" | "y"): [number, number] | null | undefined {
  const entries = Object.entries(payload);
  if (entries.some(([k, v]) => AUTORANGE[axis].test(k) && v)) return null;
  const lo = num(entries.find(([k]) => RANGE_LO[axis].test(k))?.[1]);
  const hi = num(entries.find(([k]) => RANGE_HI[axis].test(k))?.[1]);
  if (lo != null && hi != null && hi > lo) return [lo, hi];
  return undefined;
}

function num(v: unknown): number | null {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : null;
}
