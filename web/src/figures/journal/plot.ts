// Shared pieces of journal panels: the panel type, linear scales, axes with 6 pt tick
// labels, data paths and a compact legend. Pure.

import { niceTicks } from "../layout";
import { type Prim, type Run, runs, runsWidth } from "./scene";
import { STYLE } from "./journal";

export type Cell = string | number | boolean | null | undefined;

/** One CSV of the source data behind a panel. */
export interface SourceTable {
  name: string;
  columns: string[];
  rows: Cell[][];
}

export interface Panel {
  kind: string;
  /** What the panel shows (the UI's name for it; never drawn in the panel). */
  title: string;
  width: number;
  height: number;
  items: Prim[];
  data: SourceTable[];
  /** Things the panel left out (e.g. labels that found no room). */
  notes: string[];
}

export type PanelBuilder = (width: number, height: number) => Panel;

export interface Scale {
  (v: number): number;
  d: [number, number];
  r: [number, number];
}

export function linear(d: [number, number], r: [number, number]): Scale {
  const span = d[1] - d[0] || 1;
  const f = ((v: number) => r[0] + ((v - d[0]) / span) * (r[1] - r[0])) as Scale;
  f.d = d;
  f.r = r;
  return f;
}

/** Decimals that show a tick step exactly. */
export function stepDecimals(ticks: number[]): number {
  if (ticks.length < 2) return ticks.length && Number.isInteger(ticks[0]) ? 0 : 2;
  const step = Math.abs(ticks[1] - ticks[0]);
  return Math.max(0, Math.min(4, -Math.floor(Math.log10(step) + 1e-9)));
}

export function fmtTicks(ticks: number[]): string[] {
  const d = stepDecimals(ticks);
  return ticks.map((v) => (Math.abs(v) < 1e-12 ? 0 : v).toFixed(d));
}

export function ticksIn(lo: number, hi: number, count: number): number[] {
  return niceTicks(lo, hi, count).filter((v) => v >= lo - 1e-9 && v <= hi + 1e-9);
}

const T = STYLE.text;

/** Tick label height above its baseline (6 pt Arial digits). */
export const CAP = T * 0.72;

/** Panels keep this much room right of the plot; an end tick label may use it. */
export const RIGHT_ROOM = 3;

export function axisBottom(x: Scale, y: number, ticks: number[], label: Run[] | null, text?: string[]): Prim[] {
  const out: Prim[] = [{ t: "line", x1: x.r[0], y1: y, x2: x.r[1], y2: y, stroke: STYLE.ink, w: STYLE.axis }];
  const labels = text ?? fmtTicks(ticks);
  ticks.forEach((v, i) => {
    const px = x(v);
    out.push({ t: "line", x1: px, y1: y, x2: px, y2: y + STYLE.tickLen, stroke: STYLE.ink, w: STYLE.axis });
    // A label at the right end shifts left rather than run past the panel.
    const half = runsWidth(runs(labels[i]), T) / 2;
    const tx = Math.min(px, x.r[1] + RIGHT_ROOM - 0.3 - half);
    out.push({ t: "text", x: tx, y: y + STYLE.tickLen + 1.5 + CAP, runs: runs(labels[i]), size: T, anchor: "middle" });
  });
  if (label) {
    out.push({ t: "text", x: (x.r[0] + x.r[1]) / 2, y: y + STYLE.tickLen + 1.5 + CAP + 3 + CAP + 0.5, runs: label, size: T, anchor: "middle" });
  }
  return out;
}

/** Height an x axis takes below the plot (ticks, labels and title). */
export const X_AXIS_H = STYLE.tickLen + 1.5 + CAP + 3 + CAP + 2.5;
export const X_AXIS_H_NOLABEL = STYLE.tickLen + 1.5 + CAP + 2;

export function yTickWidth(ticks: number[], text?: string[]): number {
  const labels = text ?? fmtTicks(ticks);
  return Math.max(0, ...labels.map((s) => runsWidth(runs(s), T)));
}

/** Width a y axis needs left of the plot. */
export function yAxisWidth(ticks: number[], label: boolean, text?: string[]): number {
  return STYLE.tickLen + 1.5 + yTickWidth(ticks, text) + (label ? 3 + CAP + 1 : 0) + 1;
}

export function axisLeft(y: Scale, x: number, ticks: number[], label: Run[] | null, text?: string[]): Prim[] {
  const out: Prim[] = [{ t: "line", x1: x, y1: y.r[0], x2: x, y2: y.r[1], stroke: STYLE.ink, w: STYLE.axis }];
  const labels = text ?? fmtTicks(ticks);
  ticks.forEach((v, i) => {
    const py = y(v);
    out.push({ t: "line", x1: x - STYLE.tickLen, y1: py, x2: x, y2: py, stroke: STYLE.ink, w: STYLE.axis });
    out.push({ t: "text", x: x - STYLE.tickLen - 1.5, y: py + CAP / 2, runs: runs(labels[i]), size: T, anchor: "end" });
  });
  if (label) {
    const lx = x - STYLE.tickLen - 1.5 - yTickWidth(ticks, text) - 3;
    out.push({ t: "text", x: lx, y: (y.r[0] + y.r[1]) / 2, runs: label, size: T, anchor: "middle", rotate: -90 });
  }
  return out;
}

/** An SVG path through the points (non-finite values break the line). */
export function linePath(xs: number[], ys: number[], sx: Scale, sy: Scale): string {
  let d = "";
  let pen = false;
  for (let i = 0; i < xs.length; i++) {
    const ok = Number.isFinite(xs[i]) && Number.isFinite(ys[i]);
    if (!ok) {
      pen = false;
      continue;
    }
    d += `${pen ? "L" : "M"}${(Math.round(sx(xs[i]) * 100) / 100)} ${(Math.round(sy(ys[i]) * 100) / 100)}`;
    pen = true;
  }
  return d;
}

export interface LegendItem {
  label: Run[];
  color: string;
  kind: "line" | "box" | "dot" | "open";
  dash?: number[];
}

/**
 * A legend in one column, right-aligned at ``right`` from ``top`` (6 pt rows); returns
 * its primitives and its box so a caller can keep data clear of it.
 */
export function legend(items: LegendItem[], right: number, top: number): { items: Prim[]; width: number; height: number } {
  const row = T + 1.5;
  const sw = 7;
  const width = Math.max(0, ...items.map((i) => runsWidth(i.label, T))) + sw + 2;
  const x0 = right - width;
  const out: Prim[] = [];
  items.forEach((it, k) => {
    const cy = top + k * row + row / 2;
    if (it.kind === "line") out.push({ t: "line", x1: x0, y1: cy, x2: x0 + sw, y2: cy, stroke: it.color, w: STYLE.trace, dash: it.dash });
    else if (it.kind === "box") out.push({ t: "rect", x: x0 + 1, y: cy - 2.5, w: sw - 2, h: 5, fill: it.color, fillOpacity: 0.35, stroke: it.color, sw: STYLE.minLine });
    else out.push({ t: "circle", cx: x0 + sw / 2, cy, r: 1.6, fill: it.kind === "dot" ? it.color : "#ffffff", stroke: it.color, sw: STYLE.axis });
    out.push({ t: "text", x: x0 + sw + 2, y: cy + CAP / 2, runs: it.label, size: T });
  });
  return { items: out, width, height: items.length * row };
}

/** A legend in one row from ``x`` with its text baseline-centred on ``cy``. */
export function legendRow(items: LegendItem[], x: number, cy: number): { items: Prim[]; width: number } {
  const sw = 7;
  const out: Prim[] = [];
  let lx = x;
  for (const it of items) {
    if (it.kind === "line") out.push({ t: "line", x1: lx, y1: cy, x2: lx + sw, y2: cy, stroke: it.color, w: STYLE.trace, dash: it.dash });
    else if (it.kind === "box") out.push({ t: "rect", x: lx + 1, y: cy - 2.5, w: sw - 2, h: 5, fill: it.color, fillOpacity: 0.35, stroke: it.color, sw: STYLE.minLine });
    else out.push({ t: "circle", cx: lx + sw / 2, cy, r: 1.6, fill: it.kind === "dot" ? it.color : "#ffffff", stroke: it.color, sw: STYLE.axis });
    out.push({ t: "text", x: lx + sw + 2, y: cy + CAP / 2, runs: it.label, size: T });
    lx += sw + 2 + runsWidth(it.label, T) + 6;
  }
  return { items: out, width: lx - x - 6 };
}

/** A one-row legend right-aligned above the plot (kept off the data); returns its primitives
 * and the height it takes from the top of the panel. */
export function legendHeader(items: LegendItem[], right: number): { items: Prim[]; height: number } {
  const height = T + 2;
  const width = legendRow(items, 0, 0).width;
  return { items: legendRow(items, right - width, height / 2).items, height };
}

/** "Intensity (×10⁵)"-style scaling of an absolute axis: [divisor, label runs]. */
export function intensityScale(max: number, what = "Intensity"): [number, Run[]] {
  if (!(max > 0) || !Number.isFinite(max)) return [1, runs(`${what} (a.u.)`)];
  const e = Math.floor(Math.log10(max));
  if (e < 3) return [1, runs(`${what} (a.u.)`)];
  return [10 ** e, [{ s: `${what} (×10` }, { s: String(e), sup: true }, { s: ")" }]];
}

/** Axis label for inverse reduced mobility, 1/K0 (V·s·cm⁻²). */
export const MOBILITY_LABEL: Run[] = [{ s: "1/" }, { s: "K", italic: true }, { s: "0", sub: true }, { s: " (V s cm" }, { s: "−2", sup: true }, { s: ")" }];
export const MZ_LABEL: Run[] = [{ s: "m/z", italic: true }];
export const RT_LABEL: Run[] = runs("Retention time (min)");
