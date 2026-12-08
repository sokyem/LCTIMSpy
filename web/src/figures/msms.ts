// The annotated MS/MS figure as data: every stick, label, ladder mark and tick with its
// position, computed once and drawn by AnnotatedSpectrum (screen) or exported (SVG/PDF).
// Pure, so unit-tested.

import { SERIES_DARK, SERIES_LIGHT } from "../lib/palette";
import { type Box, niceTicks, type Placed, placeLabels, textWidth } from "./layout";

// ---- what the server returns (POST /msms/annotate) -----------------------------------------

export interface MsmsPeak {
  mz: number;
  intensity: number;
  rel: number;
  label: string | null;
  ion_type: string | null;
  ordinal: number | null;
  charge: number | null;
  loss: string | null;
  theo_mz: number | null;
  ppm: number | null;
  alternatives: string[];
  isotope_of: number | null;
  precursor_region: boolean;
}

export interface MsmsIon {
  ion_type: string;
  ordinal: number;
  charge: number;
  loss: string | null;
  mz: number;
  label: string;
  peak: number | null;
  ppm: number | null;
}

export interface Annotation {
  precursor_id: string;
  molecule_id: string;
  molecule: string;
  sequence: string | null;
  precursor_mz: number;
  charge: number;
  replicate_id: string;
  replicate: string;
  spectrum_id: number;
  rt: number | null;
  mobility: number | null;
  collision_energy: number | null;
  tol_ppm: number;
  note: string | null;
  peaks: MsmsPeak[];
  ions: MsmsIon[];
  residues: { aa: string; mods: string[] }[];
  summary: {
    n_peaks: number;
    n_annotated: number;
    explained_fraction: number;
    cleavage_sites: number[];
    n_sites: number;
    series: Record<string, number[]>;
  };
}

// ---- look ------------------------------------------------------------------------------------

export interface FigureTheme {
  bg: string;
  text: string;
  muted: string;
  faint: string;
  grid: string;
  other: string;
  series: Record<string, string>;
  font: string;
}

/** Ion series colours: b blue and y red (the field's convention), then the palette in order. */
export function figureTheme(dark: boolean): FigureTheme {
  const s = dark ? SERIES_DARK : SERIES_LIGHT;
  return {
    bg: dark ? "#111a2e" : "#ffffff",
    text: dark ? "#e2e8f0" : "#0f172a",
    muted: dark ? "#a3b1c6" : "#475569",
    faint: dark ? "#5b6b85" : "#94a3b8",
    grid: dark ? "#23314f" : "#e9edf3",
    other: dark ? "#64748b" : "#a3adbb",
    series: { b: s[0], y: s[7], a: s[2], c: s[6], x: s[3], z: s[4], M: dark ? "#a3b1c6" : "#475569" },
    font: "Helvetica, Arial, sans-serif",
  };
}

export const SERIES_NAMES: Record<string, string> = { a: "a", b: "b", c: "c", x: "x", y: "y", z: "z", M: "precursor" };

export interface FigureOptions {
  /** Most intense labelled peaks that get a text label (the rest keep their colour). */
  topN: number;
  /** Labels only on peaks at least this tall (fraction of the tallest in view). */
  minRel: number;
  ppm: boolean;
  ladder: boolean;
  title: boolean;
}

export const DEFAULT_OPTIONS: FigureOptions = { topN: 30, minRel: 0.02, ppm: true, ladder: true, title: true };

export interface FigureInput {
  top: Annotation;
  /** A second spectrum drawn downwards, the theoretical ions, or nothing. */
  bottom: Annotation | "theoretical" | null;
  range: [number, number] | null;
  width: number;
  height: number;
  options: FigureOptions;
  theme: FigureTheme;
}

// ---- the model ---------------------------------------------------------------------------------

export interface Stick {
  x: number;
  y0: number;
  y1: number;
  color: string;
  width: number;
  opacity: number;
  title: string;
}

export interface LabelText {
  base: string;
  loss: string | null;
  sup: string | null;
  color: string;
}

export interface FigureLabel extends Placed {
  /** Unique across both spectra (``id`` is the peak's index in its own spectrum). */
  key: string;
  text: LabelText;
  /** The stick tip the label belongs to (for the leader line). */
  tipX: number;
  tipY: number;
}

export interface Tick {
  pos: number;
  text: string;
}

export interface LadderMark {
  site: number;
  side: "b" | "y";
  x: number;
  ordinal: number;
  color: string;
}

export interface FigureModel {
  width: number;
  height: number;
  theme: FigureTheme;
  title: string | null;
  subtitle: string | null;
  legend: { name: string; color: string; x: number }[];
  stats: string;
  ladder: { letters: { x: number; aa: string; modified: boolean; mods: string[] }[]; marks: LadderMark[]; y: number; cell: number } | null;
  plot: { left: number; right: number; top: number; bottom: number; baseline: number; mirror: boolean };
  sticks: Stick[];
  labels: FigureLabel[];
  dropped: number;
  xTicks: Tick[];
  yTicks: Tick[];
  captions: { text: string; x: number; y: number }[];
  ppm: { top: number; bottom: number; tol: number; points: { x: number; y: number; color: string; title: string }[]; ticks: Tick[] } | null;
  range: [number, number];
}

export const LABEL_SIZE = 10;
const LABEL_H = 11;
const HEADROOM = 0.8; // the tallest stick reaches this share of its half, leaving room for labels

export function labelText(p: Pick<MsmsPeak, "ion_type" | "ordinal" | "charge" | "loss">, theme: FigureTheme): LabelText {
  const z = p.charge ?? 1;
  const base = p.ion_type === "M" ? `[M+${z}H]` : `${p.ion_type}${p.ordinal}`;
  return { base, loss: p.loss ? `-${p.loss}` : null, sup: z > 1 || p.ion_type === "M" ? `${z}+` : null,
           color: theme.series[p.ion_type ?? ""] ?? theme.text };
}

export function labelWidth(t: LabelText, size = LABEL_SIZE): number {
  return textWidth(t.base + (t.loss ?? ""), size) + (t.sup ? textWidth(t.sup, size * 0.72) + 1 : 0);
}

/** The m/z range that shows every peak of both spectra, with a margin. */
export function fullRange(top: Annotation, bottom: Annotation | "theoretical" | null): [number, number] {
  const mzs = top.peaks.map((p) => p.mz);
  if (bottom && bottom !== "theoretical") mzs.push(...bottom.peaks.map((p) => p.mz));
  if (bottom === "theoretical") mzs.push(...top.ions.filter((i) => i.ion_type !== "M").map((i) => i.mz));
  if (!mzs.length) return [0, Math.max(100, top.precursor_mz * top.charge)];
  const lo = Math.min(...mzs);
  const hi = Math.max(...mzs);
  const pad = Math.max(5, (hi - lo) * 0.03);
  return [Math.max(0, Math.floor(lo - pad)), Math.ceil(hi + pad)];
}

const fmt = (v: number | null | undefined, d: number) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));

export function caption(a: Annotation): string {
  return `${a.replicate} · #${a.spectrum_id} · RT ${fmt(a.rt, 2)} min · 1/K0 ${fmt(a.mobility, 3)}`;
}

/** Lay the figure out (see the file comment). */
export function buildFigure(input: FigureInput): FigureModel {
  const { top, bottom, width, height, options: o, theme } = input;
  const range = input.range ?? fullRange(top, bottom);
  const left = 58;
  const right = width - 14;
  let y = 8;

  const title = o.title ? (top.sequence ?? top.molecule) : null;
  const subtitle = o.title ? `m/z ${top.precursor_mz.toFixed(4)} (${top.charge}+) · ${caption(top)}${top.collision_energy != null ? ` · CE ${fmt(top.collision_energy, 0)} eV` : ""}` : null;
  if (o.title) y += 32;

  let ladder: FigureModel["ladder"] = null;
  if (o.ladder && top.residues.length >= 2) {
    const n = top.residues.length;
    const cell = Math.min(24, (right - left) / n);
    const x0 = left + (right - left - cell * n) / 2;
    const midY = y + 24;
    const letters = top.residues.map((r, i) => ({ x: x0 + (i + 0.5) * cell, aa: r.aa, modified: r.mods.length > 0, mods: r.mods }));
    const marks: LadderMark[] = [];
    const found = (t: string) =>
      new Set(top.ions.filter((i) => i.ion_type === t && i.peak != null && !i.loss).map((i) => i.ordinal));
    for (const [side, types] of [["b", ["a", "b", "c"]], ["y", ["x", "y", "z"]]] as const) {
      const ords = new Set(types.flatMap((t) => [...found(t)]));
      for (const k of ords) {
        const site = side === "b" ? k : n - k;
        if (site < 1 || site > n - 1) continue;
        const type = types.find((t) => found(t).has(k)) ?? side;
        marks.push({ site, side, x: x0 + site * cell, ordinal: k, color: theme.series[type] });
      }
    }
    ladder = { letters, marks, y: midY, cell };
    y += 50;
  }

  // Legend: the series present, then "other"; the annotation summary to the right.
  const present = [...new Set(top.peaks.filter((p) => p.label).map((p) => p.ion_type!))]
    .sort((a, b) => "byacxzM".indexOf(a) - "byacxzM".indexOf(b));
  const legend: FigureModel["legend"] = [];
  let lx = left;
  for (const s of [...present, "other"]) {
    const name = s === "other" ? "unassigned" : SERIES_NAMES[s] ?? s;
    legend.push({ name, color: s === "other" ? theme.other : theme.series[s], x: lx });
    lx += 16 + textWidth(name, 10) + 12;
  }
  const s = top.summary;
  const stats = top.sequence
    ? `${s.n_annotated}/${s.n_peaks} peaks · ${Math.round(100 * s.explained_fraction)}% of intensity · ${s.cleavage_sites.length}/${s.n_sites} cleavages`
    : top.note ?? "";
  y += 18;

  const ppmH = o.ppm && top.sequence ? 46 : 0;
  const plotTop = y + 4;
  const plotBottom = height - 34 - (ppmH ? ppmH + 12 : 0);
  const mirror = bottom != null;
  const baseline = mirror ? (plotTop + plotBottom) / 2 : plotBottom;
  const sx = (mz: number) => left + ((mz - range[0]) / (range[1] - range[0])) * (right - left);
  const inView = (mz: number) => mz >= range[0] && mz <= range[1];

  const sticks: Stick[] = [];
  const labels: FigureLabel[] = [];
  const captions: FigureModel["captions"] = [];
  let dropped = 0;

  const side = (a: Annotation, dir: -1 | 1) => {
    const half = dir < 0 ? baseline - plotTop : plotBottom - baseline;
    const vis = a.peaks.map((p, i) => ({ p, i })).filter(({ p }) => inView(p.mz));
    const vmax = Math.max(1e-12, ...vis.map(({ p }) => p.intensity));
    const tip = (p: MsmsPeak) => baseline + dir * (p.intensity / vmax) * half * HEADROOM;
    const obstacles: Box[] = [];
    for (const { p } of vis) {
      const parent = p.isotope_of != null ? a.peaks[p.isotope_of] : null;
      const kind = p.label ? p.ion_type : parent?.label ? parent.ion_type : null;
      const color = kind ? theme.series[kind] : p.precursor_region ? theme.faint : theme.other;
      const t = tip(p);
      const what = p.label ? `${p.label}${p.ppm != null ? ` · ${p.ppm >= 0 ? "+" : ""}${p.ppm.toFixed(1)} ppm` : ""}${p.alternatives.length ? ` (or ${p.alternatives.join(", ")})` : ""}`
        : parent?.label ? `isotope of ${parent.label}` : p.precursor_region ? "precursor region" : "unassigned";
      sticks.push({ x: sx(p.mz), y0: baseline, y1: t, color, width: p.label ? 1.4 : 1, opacity: p.label || !parent ? 1 : 0.6,
                    title: `m/z ${p.mz.toFixed(4)} · ${(100 * p.intensity / vmax).toFixed(1)}% · ${what}` });
      if (p.intensity / vmax >= 0.02) obstacles.push({ x0: sx(p.mz) - 1, x1: sx(p.mz) + 1, y0: Math.min(t, baseline), y1: Math.max(t, baseline) });
    }
    const want = vis.filter(({ p }) => p.label && p.intensity / vmax >= o.minRel)
      .sort((u, v) => v.p.intensity - u.p.intensity).slice(0, o.topN);
    const reqs = want.map(({ p, i }) => {
      const text = labelText(p, theme);
      return { id: i, x: sx(p.mz), y: tip(p), w: labelWidth(text), h: LABEL_H, text };
    });
    const bounds: Box = dir < 0 ? { x0: left, x1: right, y0: plotTop, y1: baseline - 1 } : { x0: left, x1: right, y0: baseline + 1, y1: plotBottom };
    const res = placeLabels(reqs, bounds, obstacles, dir);
    for (const pl of res.placed) {
      const r = reqs.find((q) => q.id === pl.id)!;
      labels.push({ ...pl, key: `${dir < 0 ? "t" : "b"}${pl.id}`, text: r.text, tipX: r.x, tipY: r.y });
    }
    dropped += res.dropped.length;
  };

  side(top, -1);
  if (bottom === "theoretical") {
    const half = plotBottom - baseline;
    for (const ion of top.ions) {
      if (ion.ion_type === "M" || ion.loss || !inView(ion.mz)) continue;
      sticks.push({ x: sx(ion.mz), y0: baseline, y1: baseline + half * 0.6, color: theme.series[ion.ion_type] ?? theme.other,
                    width: 1.2, opacity: ion.peak != null ? 1 : 0.3, title: `${ion.label} · m/z ${ion.mz.toFixed(4)}${ion.peak != null ? " · matched" : " · not found"}` });
    }
    captions.push({ text: "Theoretical fragments (faded: not found)", x: left + 4, y: plotBottom - 4 });
  } else if (bottom) {
    side(bottom, 1);
    captions.push({ text: `${bottom.sequence ?? bottom.molecule} · ${caption(bottom)}`, x: left + 4, y: plotBottom - 4 });
  }
  // The title already names the upper spectrum.
  if (mirror && !o.title) captions.push({ text: `${top.sequence ?? top.molecule} · ${caption(top)}`, x: left + 4, y: plotTop + 10 });

  const xTicks = niceTicks(range[0], range[1], Math.max(3, Math.round((right - left) / 90)))
    .filter((v) => v >= range[0] && v <= range[1]).map((v) => ({ pos: sx(v), text: String(Math.round(v * 100) / 100) }));
  const yTicks: Tick[] = [];
  for (const v of [0, 25, 50, 75, 100]) {
    yTicks.push({ pos: baseline - (v / 100) * (baseline - plotTop) * HEADROOM, text: String(v) });
    if (mirror && v > 0) yTicks.push({ pos: baseline + (v / 100) * (plotBottom - baseline) * HEADROOM, text: String(v) });
  }

  let ppm: FigureModel["ppm"] = null;
  if (ppmH) {
    const pTop = plotBottom + 12;
    const pBottom = pTop + ppmH;
    const tol = top.tol_ppm;
    const sy = (v: number) => pTop + ((tol - Math.max(-tol, Math.min(tol, v))) / (2 * tol)) * ppmH;
    const points = top.peaks.filter((p) => p.label && p.ppm != null && inView(p.mz))
      .map((p) => ({ x: sx(p.mz), y: sy(p.ppm!), color: theme.series[p.ion_type!] ?? theme.text, title: `${p.label} ${p.ppm! >= 0 ? "+" : ""}${p.ppm!.toFixed(1)} ppm` }));
    ppm = { top: pTop, bottom: pBottom, tol, points, ticks: [tol, 0, -tol].map((v) => ({ pos: sy(v), text: v > 0 ? `+${v}` : String(v) })) };
  }

  return {
    width, height, theme, title, subtitle, legend, stats, ladder,
    plot: { left, right, top: plotTop, bottom: plotBottom, baseline, mirror },
    sticks, labels, dropped, xTicks, yTicks, captions, ppm, range,
  };
}

/** The m/z under a horizontal pixel position of a model's plot. */
export function mzAt(model: FigureModel, x: number): number {
  const { left, right } = model.plot;
  return model.range[0] + ((x - left) / (right - left)) * (model.range[1] - model.range[0]);
}
