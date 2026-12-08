// Geometry for figures drawn as SVG (and exported to SVG/PDF): text widths without a
// browser, axis ticks, and greedy collision-free label placement. Pure, so unit-tested.

/** Helvetica advance widths (em) for the characters labels use; others count as 0.6. */
const WIDTHS: Record<string, number> = {
  " ": 0.278, "+": 0.584, "-": 0.333, "–": 0.556, "−": 0.584, ".": 0.278, ",": 0.278, "/": 0.278,
  "(": 0.333, ")": 0.333, "[": 0.278, "]": 0.278, "%": 0.889, "·": 0.278, "×": 0.584,
  i: 0.222, j: 0.222, l: 0.222, f: 0.278, t: 0.278, r: 0.333, m: 0.833, w: 0.722,
  I: 0.278, J: 0.5, M: 0.833, W: 0.944,
};

export function textWidth(text: string, size: number): number {
  let w = 0;
  for (const ch of text) {
    if (ch in WIDTHS) w += WIDTHS[ch];
    else if (/[0-9]/.test(ch)) w += 0.556;
    else if (/[a-z]/.test(ch)) w += 0.5;
    else if (/[A-Z]/.test(ch)) w += 0.667;
    else w += 0.6;
  }
  return w * size;
}

/** About ``count`` round tick values covering [lo, hi]. */
export function niceTicks(lo: number, hi: number, count = 6): number[] {
  if (!(hi > lo) || !Number.isFinite(lo) || !Number.isFinite(hi)) return [lo];
  const raw = (hi - lo) / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

export interface Box {
  x0: number;
  x1: number;
  y0: number; // top
  y1: number; // bottom
}

export const overlaps = (a: Box, b: Box, pad = 0) =>
  a.x0 < b.x1 + pad && b.x0 < a.x1 + pad && a.y0 < b.y1 + pad && b.y0 < a.y1 + pad;

export interface LabelRequest {
  id: number;
  /** The mark's x, and the y of its end the label sits next to (the stick's tip). */
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface Placed {
  id: number;
  box: Box;
  /** True when the label sits away from the tip and needs a leader line. */
  leader: boolean;
}

/**
 * Place labels in the order given (most important first), each at the first free
 * spot: right at the tip, then nudged sideways, then raised in steps (with a leader
 * line). ``direction`` -1 puts labels above tips (a normal spectrum), +1 below (a
 * mirrored one). A label that fits nowhere inside ``bounds`` is left out, never
 * drawn over another label or a mark in ``obstacles``.
 */
export function placeLabels(reqs: LabelRequest[], bounds: Box, obstacles: Box[], direction: -1 | 1 = -1,
                            gap = 2, levels = 4): { placed: Placed[]; dropped: number[] } {
  const taken: Box[] = [];
  const placed: Placed[] = [];
  const dropped: number[] = [];
  const free = (b: Box) =>
    b.x0 >= bounds.x0 && b.x1 <= bounds.x1 && b.y0 >= bounds.y0 && b.y1 <= bounds.y1 &&
    !taken.some((t) => overlaps(t, b, 1)) && !obstacles.some((o) => overlaps(o, b));
  for (const r of reqs) {
    let found: Placed | null = null;
    for (let level = 0; level <= levels && !found; level++) {
      const off = gap + level * (r.h + 2);
      const y0 = direction < 0 ? r.y - off - r.h : r.y + off;
      for (const dx of [0, -r.w / 2 - 2, r.w / 2 + 2]) {
        const box = { x0: r.x - r.w / 2 + dx, x1: r.x + r.w / 2 + dx, y0, y1: y0 + r.h };
        if (free(box)) {
          found = { id: r.id, box, leader: level > 0 || dx !== 0 };
          break;
        }
      }
    }
    if (found) {
      taken.push(found.box);
      placed.push(found);
    } else dropped.push(r.id);
  }
  return { placed, dropped };
}
