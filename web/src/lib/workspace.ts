// Pure Plotly helpers: stacked subplots, shape (band and box) edits, exclusion keys.
// Kept free of React and Plotly so they are unit-tested.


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

export interface Rect {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

/**
 * Per-shape rectangle edits from a ``plotly_relayout`` payload (both axes):
 * shape index -> the rectangle after the edit, ordered low to high.
 */
export function rectEdits(payload: Record<string, unknown>, current: Rect[]): Map<number, Rect> {
  const out = new Map<number, Rect>();
  const whole = payload["shapes"];
  if (Array.isArray(whole)) {
    whole.forEach((s, i) => {
      if (i >= current.length || !s || typeof s !== "object") return;
      const r = { ...current[i] };
      for (const k of ["x0", "x1", "y0", "y1"] as const) {
        const v = num((s as Record<string, unknown>)[k]);
        if (v != null) r[k] = v;
      }
      if ((["x0", "x1", "y0", "y1"] as const).some((k) => r[k] !== current[i][k])) out.set(i, r);
    });
  }
  for (const [key, value] of Object.entries(payload)) {
    const m = /^shapes\[(\d+)\]\.([xy][01])$/.exec(key);
    if (!m) continue;
    const i = Number(m[1]);
    const v = num(value);
    if (i >= current.length || v == null) continue;
    const r = out.get(i) ?? { ...current[i] };
    r[m[2] as keyof Rect] = v;
    out.set(i, r);
  }
  for (const [i, r] of out)
    out.set(i, { x0: Math.min(r.x0, r.x1), x1: Math.max(r.x0, r.x1), y0: Math.min(r.y0, r.y1), y1: Math.max(r.y0, r.y1) });
  return out;
}

function num(v: unknown): number | null {
  const n = typeof v === "number" ? v : typeof v === "string" ? Number(v) : NaN;
  return Number.isFinite(n) ? n : null;
}
