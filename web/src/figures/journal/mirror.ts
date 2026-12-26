// Annotated MS/MS at journal size: one spectrum, or two mirrored (A up, B down), with
// fragment labels placed without overlaps (b blue, y vermilion), the sequence with its
// observed cleavages on top, and an optional site highlight.

import type { Annotation, MsmsPeak } from "../msms";
import { fullRange } from "../msms";
import { type Box, placeLabels } from "../layout";
import { ION_COLORS, STYLE } from "./journal";
import { axisBottom, axisLeft, CAP, linear, MZ_LABEL, type PanelBuilder, ticksIn, X_AXIS_H, yAxisWidth } from "./plot";
import { type Prim, type Run, runs, runsWidth } from "./scene";

export interface MirrorInput {
  title: string;
  top: Annotation;
  topName: string;
  bottom: Annotation | null;
  bottomName?: string;
  range?: [number, number] | null;
  /** Labelled peaks per spectrum (most intense first); default scales with the width. */
  topN?: number;
  minRel?: number;
  ladder?: boolean;
  /** 0-based residues to highlight in the sequence (the localised site). */
  site?: number[];
}

const HEADROOM = 0.78;
const LABEL_H = CAP + 2.4;

/** "b₅²⁺", "y₇−H₂O", "[M+2H]²⁺" as runs. */
export function ionRuns(p: Pick<MsmsPeak, "ion_type" | "ordinal" | "charge" | "loss">): Run[] {
  const z = p.charge ?? 1;
  const out: Run[] = p.ion_type === "M" ? [{ s: `[M+${z}H]` }] : [{ s: p.ion_type ?? "?" }, { s: String(p.ordinal ?? ""), sub: true }];
  if (p.loss) {
    out.push({ s: "−" });
    for (const part of p.loss.match(/\d+|\D+/g) ?? []) out.push(/^\d+$/.test(part) ? { s: part, sub: true } : { s: part });
  }
  if (z > 1 || p.ion_type === "M") out.push({ s: `${z}+`, sup: true });
  return out;
}

function sequenceBand(a: Annotation, left: number, right: number, y: number, site: number[]): { items: Prim[]; height: number } {
  const res = a.residues;
  const n = res.length;
  if (n < 2) return { items: [], height: 0 };
  const cell = Math.min(9, (right - left) / n);
  const x0 = left + (right - left - cell * n) / 2;
  const h = 13;
  const mid = y + h / 2;
  const items: Prim[] = [];
  for (const i of site) {
    if (i >= 0 && i < n) items.push({ t: "rect", x: x0 + i * cell + 0.3, y: mid - 4.6, w: cell - 0.6, h: 8, fill: STYLE.wash });
  }
  res.forEach((r, i) => {
    const rr: Run[] = [{ s: r.aa, bold: r.mods.length > 0 }];
    if (r.mods.length) rr.push({ s: "*", sup: true });
    items.push({ t: "text", x: x0 + (i + 0.5) * cell, y: mid + 2.5, runs: rr, size: STYLE.maxText, anchor: "middle" });
  });
  const found = (types: string[]) => new Set(a.ions.filter((i) => types.includes(i.ion_type) && i.peak != null && !i.loss).map((i) => i.ordinal));
  const hook = 0.32 * cell;
  for (const k of found(["a", "b", "c"])) {
    if (k < 1 || k > n - 1) continue;
    const x = x0 + k * cell;
    items.push({ t: "path", d: `M${x} ${mid - 1}L${x} ${y + h}L${x - hook} ${y + h}`, stroke: ION_COLORS.b, w: STYLE.axis });
  }
  for (const k of found(["x", "y", "z"])) {
    const site_ = n - k;
    if (site_ < 1 || site_ > n - 1) continue;
    const x = x0 + site_ * cell;
    items.push({ t: "path", d: `M${x} ${mid + 1}L${x} ${y}L${x + hook} ${y}`, stroke: ION_COLORS.y, w: STYLE.axis });
  }
  return { items, height: h + 3 };
}

export function mirrorPanel(input: MirrorInput): PanelBuilder {
  return (width, height) => {
    const { top, bottom } = input;
    const range = input.range ?? fullRange(top, bottom);
    const mirror = bottom != null;
    const halfTicks = [0, 50, 100];
    const yTicks = mirror ? [-100, -50, 0, 50, 100] : halfTicks;
    const yText = yTicks.map((v) => String(Math.abs(v)));
    const left = yAxisWidth(yTicks, true, yText);
    const right = width - 3;
    const items: Prim[] = [];
    const notes: string[] = [];
    let y = 1;
    if (input.ladder !== false) {
      const band = sequenceBand(top, left, right, y, input.site ?? []);
      items.push(...band.items);
      y += band.height;
    }
    // Which spectrum is which: a header row (up/down triangles drawn, not typed), so
    // nothing inside the plot competes with the fragment labels.
    const header = (dir: -1 | 1, name: string, x: number, anchorEnd: boolean) => {
      const r = runs(name);
      const w = runsWidth(r, STYLE.text);
      const x0 = anchorEnd ? x - w - 5 : x;
      const cy = y + CAP / 2 + 0.6;
      const tri = dir < 0 ? `M${x0} ${cy + 1.5}L${x0 + 3.4} ${cy + 1.5}L${x0 + 1.7} ${cy - 1.6}Z`
        : `M${x0} ${cy - 1.5}L${x0 + 3.4} ${cy - 1.5}L${x0 + 1.7} ${cy + 1.6}Z`;
      items.push({ t: "path", d: tri, fill: STYLE.ink });
      items.push({ t: "text", x: x0 + 5, y: y + CAP + 0.6, runs: r, size: STYLE.text });
    };
    header(-1, input.topName, left + 1, false);
    if (bottom) header(1, input.bottomName ?? bottom.molecule, right, true);
    y += CAP + 3;
    const plotTop = y + 1;
    const plotBottom = height - X_AXIS_H;
    const baseline = mirror ? (plotTop + plotBottom) / 2 : plotBottom;
    const sx = linear(range, [left, right]);
    const topN = input.topN ?? Math.max(6, Math.round((right - left) / 14));
    const minRel = input.minRel ?? 0.03;
    const inView = (mz: number) => mz >= range[0] && mz <= range[1];

    const side = (a: Annotation, dir: -1 | 1, name: string) => {
      const half = dir < 0 ? baseline - plotTop : plotBottom - baseline;
      const vis = a.peaks.map((p, i) => ({ p, i })).filter(({ p }) => inView(p.mz));
      const vmax = Math.max(1e-12, ...vis.map(({ p }) => p.intensity));
      const tip = (p: MsmsPeak) => baseline + dir * (p.intensity / vmax) * half * HEADROOM;
      const obstacles: Box[] = [];
      const sticks: Prim[] = [];
      // Unassigned first so labelled sticks draw on top.
      const order = [...vis].sort((u, v) => Number(!!u.p.label) - Number(!!v.p.label));
      for (const { p } of order) {
        const parent = p.isotope_of != null ? a.peaks[p.isotope_of] : null;
        const kind = p.label ? p.ion_type : parent?.label ? parent.ion_type : null;
        const color = kind ? ION_COLORS[kind] ?? STYLE.muted : STYLE.faint;
        const x = sx(p.mz);
        const t = tip(p);
        sticks.push({ t: "line", x1: x, y1: baseline, x2: x, y2: t, stroke: color, w: p.label ? STYLE.stick : STYLE.faintStick });
        if (p.intensity / vmax >= 0.02) obstacles.push({ x0: x - 0.6, x1: x + 0.6, y0: Math.min(t, baseline), y1: Math.max(t, baseline) });
      }
      items.push(...sticks);

      const want = vis.filter(({ p }) => p.label && p.intensity / vmax >= minRel)
        .sort((u, v) => v.p.intensity - u.p.intensity).slice(0, topN);
      const reqs = want.map(({ p, i }) => {
        const r = ionRuns(p);
        return { id: i, x: sx(p.mz), y: tip(p), w: runsWidth(r, STYLE.text), h: LABEL_H, r, color: ION_COLORS[p.ion_type ?? ""] ?? STYLE.ink };
      });
      const bounds: Box = dir < 0 ? { x0: left, x1: right, y0: plotTop, y1: baseline - 0.5 } : { x0: left, x1: right, y0: baseline + 0.5, y1: plotBottom };
      const res = placeLabels(reqs, bounds, obstacles, dir, 1.2, 3);
      for (const pl of res.placed) {
        const q = reqs.find((r) => r.id === pl.id)!;
        const bx = pl.box;
        if (pl.leader) {
          const ly = dir < 0 ? bx.y1 : bx.y0;
          items.push({ t: "line", x1: q.x, y1: q.y + dir * 0.8, x2: (bx.x0 + bx.x1) / 2, y2: ly, stroke: STYLE.faint, w: STYLE.minLine });
        }
        items.push({ t: "text", x: (bx.x0 + bx.x1) / 2, y: bx.y1 - 1.6, runs: q.r, size: STYLE.text, anchor: "middle", fill: q.color });
      }
      if (res.dropped.length) notes.push(`${name}: ${res.dropped.length} label(s) left out for lack of room`);
      return vmax;
    };

    const vTop = side(top, -1, input.topName);
    const vBottom = bottom ? side(bottom, 1, input.bottomName ?? bottom.molecule) : 0;
    items.push({ t: "line", x1: left, y1: baseline, x2: right, y2: baseline, stroke: STYLE.ink, w: STYLE.axis });

    const half = (dir: -1 | 1) => (dir < 0 ? baseline - plotTop : plotBottom - baseline) * HEADROOM;
    const sy = linear([-100, 100], [baseline + half(1), baseline - half(-1)]);
    const yAxis = mirror ? sy : linear([0, 100], [baseline, baseline - half(-1)]);
    items.push(...axisLeft(yAxis, left, mirror ? yTicks : halfTicks, runs("Relative intensity (%)"), mirror ? yText : undefined));
    // The y axis line runs over the whole plot, not only the tick span.
    items.push({ t: "line", x1: left, y1: plotTop, x2: left, y2: plotBottom, stroke: STYLE.ink, w: STYLE.axis });
    items.push(...axisBottom(sx, plotBottom, ticksIn(range[0], range[1], Math.max(3, Math.round((right - left) / 38))), MZ_LABEL));

    const table = (a: Annotation, vmax: number) => ({
      columns: ["mz", "intensity", "relative_intensity_pct", "annotation", "error_ppm", "isotope_of_mz"],
      rows: a.peaks.filter((p) => inView(p.mz)).map((p) => [p.mz, p.intensity, (100 * p.intensity) / vmax, p.label ?? "",
        p.ppm, p.isotope_of != null ? a.peaks[p.isotope_of]?.mz : null]),
    });
    return {
      kind: "msms", title: input.title, width, height, items, notes,
      data: [
        { name: `spectrum_${input.topName}`, ...table(top, vTop) },
        ...(bottom ? [{ name: `spectrum_${input.bottomName ?? bottom.molecule}`, ...table(bottom, vBottom) }] : []),
      ],
    };
  };
}
