// Site panels: fragment intensity change between two isomer peaks along the sequence
// (log2 B/A at each cleavage, bracketed site shaded) and the site posterior as bars.

import type { Localization } from "../../api/client";
import { siteSegments } from "../../lib/localization";
import { ION_COLORS, PEAK_COLORS, STYLE } from "./journal";
import {
  axisBottom, axisLeft, CAP, legendHeader, linear, type PanelBuilder, ticksIn, X_AXIS_H, yAxisWidth,
} from "./plot";
import { type Prim, type Run, runs, runsWidth } from "./scene";

/** Residue ticks along prefix mass, thinned so the labels never touch. */
function residueTicks(loc: Localization, sx: (v: number) => number): { pos: number[]; text: string[] } {
  const segs = siteSegments(loc).map(({ seg }) => ({ x: (seg.start + seg.end) / 2, label: seg.label }));
  const pos: number[] = [];
  const text: string[] = [];
  let lastEnd = -Infinity;
  for (const s of segs) {
    const w = runsWidth(runs(s.label), STYLE.text);
    const px = sx(s.x);
    if (px - w / 2 < lastEnd + 1) continue;
    pos.push(s.x);
    text.push(s.label);
    lastEnd = px + w / 2;
  }
  return { pos, text };
}

export function log2Label(aName: string, bName: string): Run[] {
  return [{ s: "log" }, { s: "2", sub: true }, { s: ` (${bName}/${aName})` }];
}

export interface RatioInput {
  title: string;
  loc: Localization;
  aName: string;
  bName: string;
}

export function ratioPanel(input: RatioInput): PanelBuilder {
  return (width, height) => {
    const { loc } = input;
    const segs = loc.segments;
    const lo = Math.min(...segs.map((s) => s.start), 0);
    const hi = Math.max(...segs.map((s) => s.end), 1);
    const f = loc.fragments.filter((x) => Number.isFinite(x.log2_ratio));
    const ext = Math.max(1, ...f.map((x) => Math.abs(x.log2_ratio) + (Number.isFinite(x.se) ? x.se : 0)));
    const yTicks = ticksIn(-ext, ext, 4);
    const left = yAxisWidth(yTicks, true);
    const right = width - 3;
    const lg = legendHeader([
      { label: runs("b ions"), color: ION_COLORS.b, kind: "dot" },
      { label: runs("y ions"), color: ION_COLORS.y, kind: "dot" },
      { label: runs("unchanged"), color: STYLE.muted, kind: "open" },
    ], right);
    const plotTop = lg.height + 1.5;
    const plotBottom = height - X_AXIS_H;
    const sx = linear([lo, hi], [left, right]);
    const sy = linear([-ext * 1.08, ext * 1.08], [plotBottom, plotTop]);
    const items: Prim[] = [...lg.items];
    if (loc.bracket?.segments.length) {
      const bs = loc.bracket.segments.map((k) => segs[k]);
      const a = sx(Math.min(...bs.map((s) => s.start)));
      const b = sx(Math.max(...bs.map((s) => s.end)));
      items.push({ t: "rect", x: a, y: plotTop, w: Math.max(0.5, b - a), h: plotBottom - plotTop, fill: STYLE.wash });
    }
    items.push({ t: "line", x1: left, y1: sy(0), x2: right, y2: sy(0), stroke: STYLE.faint, w: STYLE.minLine, dash: [1.5, 1.5] });
    for (const x of f) {
      const px = sx(x.prefix);
      const py = sy(x.log2_ratio);
      const color = ION_COLORS[x.series] ?? STYLE.ink;
      if (Number.isFinite(x.se) && x.se > 0) {
        items.push({ t: "line", x1: px, y1: sy(x.log2_ratio - x.se), x2: px, y2: sy(x.log2_ratio + x.se), stroke: color, w: STYLE.minLine });
      }
      items.push({ t: "circle", cx: px, cy: py, r: 1.7, fill: x.changed ? color : "#ffffff", stroke: color, sw: STYLE.axis });
    }
    items.push(...axisLeft(sy, left, yTicks, log2Label(input.aName, input.bName)));
    const t = residueTicks(loc, sx);
    items.push(...axisBottom(sx, plotBottom, t.pos, runs("Cleavage position along the sequence"), t.text));
    return {
      kind: "ratio", title: input.title, width, height, items, notes: [],
      data: [{ name: "fragment_ratios", columns: ["ion", "series", "mz", "prefix_mass", "log2_ratio", "se", "changed", "contains_best_site"],
               rows: loc.fragments.map((x) => [x.label, x.series, x.mz, x.prefix, x.log2_ratio, x.se, x.changed, x.contains_best ?? null]) }],
    };
  };
}

export interface Bar {
  label: string;
  value: number;
  highlight: boolean;
}

export interface PosteriorInput {
  title: string;
  bars: Bar[];
  yLabel?: Run[];
  name?: string;
}

export function posteriorPanel(input: PosteriorInput): PanelBuilder {
  return (width, height) => {
    const yTicks = [0, 0.5, 1];
    const left = yAxisWidth(yTicks, true);
    const right = width - 3;
    const plotTop = CAP + 4;
    const plotBottom = height - X_AXIS_H;
    const n = Math.max(1, input.bars.length);
    const band = (right - left) / n;
    const bw = Math.min(10, band * 0.7);
    const sy = linear([0, 1], [plotBottom, plotTop]);
    const items: Prim[] = [];
    const pos: number[] = [];
    const text: string[] = [];
    let lastEnd = -Infinity;
    input.bars.forEach((b, i) => {
      const cx = left + band * (i + 0.5);
      const v = Math.max(0, Math.min(1, Number.isFinite(b.value) ? b.value : 0));
      const color = b.highlight ? PEAK_COLORS[0] : STYLE.faint;
      if (v > 0) items.push({ t: "rect", x: cx - bw / 2, y: sy(v), w: bw, h: sy(0) - sy(v), fill: color });
      if (b.highlight) items.push({ t: "text", x: cx, y: sy(v) - 1.5, runs: runs(v.toFixed(2)), size: STYLE.text, anchor: "middle" });
      const w = runsWidth(runs(b.label), STYLE.text);
      if (cx - w / 2 >= lastEnd + 1) {
        pos.push(i);
        text.push(b.label);
        lastEnd = cx + w / 2;
      }
    });
    const sx = linear([-0.5, n - 0.5], [left, right]);
    items.push(...axisLeft(sy, left, yTicks, input.yLabel ?? runs("Posterior probability")));
    items.push(...axisBottom(sx, plotBottom, pos, runs("Candidate site"), text));
    return {
      kind: "posterior", title: input.title, width, height, items, notes: [],
      data: [{ name: input.name ?? "site_posterior", columns: ["site", "posterior", "best"],
               rows: input.bars.map((b) => [b.label, b.value, b.highlight]) }],
    };
  };
}

/** Bars for the isomer-site segments of a localisation (best one highlighted). A single
 * residue is named with its position ("D4"), so repeated residues stay distinct. */
export function segmentBars(loc: Localization): Bar[] {
  let pos = 0;
  return siteSegments(loc)
    .map(({ index, seg }) => {
      const first = pos + 1;
      pos += Math.max(1, seg.n_residues ?? 1);
      const label = (seg.n_residues ?? 1) === 1 && /^[A-Z]$/.test(seg.label) ? `${seg.label}${first}` : seg.label;
      return { index, seg, label };
    })
    .filter(({ seg }) => seg.allowed)
    .map(({ index, seg, label }) => ({ label, value: seg.posterior, highlight: index === loc.best_segment }));
}

export interface ShiftCandidate {
  position: number;
  residue: string | null;
  posterior: number | null;
}

/** Bars for the mass-shift (deamidation / succinimide) site candidates. */
export function shiftBars(candidates: ShiftCandidate[], best: number | null): Bar[] {
  return candidates.map((c) => ({ label: `${c.residue ?? ""}${c.position}`, value: c.posterior ?? 0, highlight: c.position === best }));
}
