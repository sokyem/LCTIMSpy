// CID-TIMS panels: the relative 1/K0 difference of each in-source fragment between the
// two isomer peaks along the sequence (site-containing filled, site-free open; the
// "differs" threshold shaded), and fragment mobilograms of chosen fragments.

import type { CidFragment, CidTims, Localization } from "../../api/client";
import { siteSegments } from "../../lib/localization";
import { ionRuns } from "./mirror";
import { ION_COLORS, peakColor, STYLE } from "./journal";
import {
  axisBottom, axisLeft, CAP, legend, legendRow, linear, linePath, MOBILITY_LABEL, MZ_LABEL, type PanelBuilder,
  ticksIn, X_AXIS_H, X_AXIS_H_NOLABEL, yAxisWidth,
} from "./plot";
import { type Prim, type Run, runs, runsWidth } from "./scene";

export interface Mobilogram {
  mz: number;
  a: { x: number[]; y: number[] };
  b: { x: number[]; y: number[] };
}

export type CidResult = CidTims & { mobilograms?: Mobilogram[]; replicate_id?: string };

const OBSERVED = new Set(["differs", "same"]);

export function fragmentRuns(f: Pick<CidFragment, "label" | "series" | "mz" | "charge">): Run[] {
  const m = f.label?.match(/^([abcxyz])(\d+)$/);
  if (m) return ionRuns({ ion_type: m[1], ordinal: Number(m[2]), charge: f.charge, loss: null });
  return runs(f.label ?? `m/z ${f.mz.toFixed(2)}`);
}

export const DELTA_K0_LABEL: Run[] = [{ s: "Δ1/" }, { s: "K", italic: true }, { s: "0", sub: true }, { s: " (%)" }];

export interface CidDeltaInput {
  title: string;
  cid: CidResult;
  loc?: Localization | null;
  /** |Δ1/K0| / mean that counts as "differs" (%), shaded. */
  thresholdPct?: number;
}

export function cidDeltaPanel(input: CidDeltaInput): PanelBuilder {
  return (width, height) => {
    const obs = input.cid.fragments.filter((f) => OBSERVED.has(f.verdict) && f.rel_diff_pct != null && Number.isFinite(f.rel_diff_pct));
    const byPrefix = obs.every((f) => f.prefix != null) && input.loc != null;
    const xs = obs.map((f) => (byPrefix ? f.prefix! : f.mz));
    let lo: number;
    let hi: number;
    if (byPrefix) {
      lo = Math.min(0, ...input.loc!.segments.map((s) => s.start));
      hi = Math.max(1, ...input.loc!.segments.map((s) => s.end));
    } else {
      lo = xs.length ? Math.min(...xs) : 0;
      hi = xs.length ? Math.max(...xs) : 1;
      const pad = Math.max(10, (hi - lo) * 0.06);
      lo -= pad;
      hi += pad;
    }
    const thr = input.thresholdPct ?? 0.8;
    const ext = Math.max(thr * 2, ...obs.map((f) => Math.abs(f.rel_diff_pct!)));
    const yTicks = ticksIn(-ext, ext, 4);
    const left = yAxisWidth(yTicks, true);
    const right = width - 3;
    const plotTop = 3;
    const plotBottom = height - X_AXIS_H;
    const sx = linear([lo, hi], [left, right]);
    const sy = linear([-ext * 1.1, ext * 1.1], [plotBottom, plotTop]);
    const items: Prim[] = [];
    items.push({ t: "rect", x: left, y: sy(thr), w: right - left, h: sy(-thr) - sy(thr), fill: STYLE.wash });
    items.push({ t: "line", x1: left, y1: sy(0), x2: right, y2: sy(0), stroke: STYLE.faint, w: STYLE.minLine, dash: [1.5, 1.5] });
    obs.forEach((f, i) => {
      const color = ION_COLORS[f.series ?? ""] ?? STYLE.ink;
      items.push({ t: "circle", cx: sx(xs[i]), cy: sy(f.rel_diff_pct!), r: 1.7, fill: f.contains_site ? color : "#ffffff", stroke: color, sw: STYLE.axis });
    });
    items.push(...axisLeft(sy, left, yTicks, DELTA_K0_LABEL));
    if (byPrefix) {
      const segs = siteSegments(input.loc!);
      const pos: number[] = [];
      const text: string[] = [];
      let lastEnd = -Infinity;
      for (const { seg } of segs) {
        const x = (seg.start + seg.end) / 2;
        const w = runsWidth(runs(seg.label), STYLE.text);
        if (sx(x) - w / 2 < lastEnd + 1) continue;
        pos.push(x);
        text.push(seg.label);
        lastEnd = sx(x) + w / 2;
      }
      items.push(...axisBottom(sx, plotBottom, pos, runs("Cleavage position along the sequence"), text));
    } else {
      items.push(...axisBottom(sx, plotBottom, ticksIn(lo, hi, 4), MZ_LABEL));
    }
    const lg = legend([
      { label: runs("contains the site"), color: STYLE.muted, kind: "dot" },
      { label: runs("site-free"), color: STYLE.muted, kind: "open" },
    ], right - 1, plotTop + 1);
    items.push(...lg.items);
    return {
      kind: "cid-delta", title: input.title, width, height, items, notes: [],
      data: [{ name: "cid_fragments", columns: ["ion", "mz", "charge", "contains_site", "verdict", "coelution", "inv_k0_a", "inv_k0_b",
                                                "delta_inv_k0", "rel_diff_pct", "ccs_a", "ccs_b", "delta_ccs"],
               rows: input.cid.fragments.map((f) => [f.label, f.mz, f.charge, f.contains_site, f.verdict, f.coelution, f.mobility_a,
                                                     f.mobility_b, f.delta_mobility, f.rel_diff_pct, f.ccs_a, f.ccs_b, f.delta_ccs]) }],
    };
  };
}

/** Fragments worth showing: the largest site-containing differences, then site-free controls. */
export function pickFragments(cid: CidResult, n = 4): number[] {
  const idx = cid.fragments.map((f, i) => ({ f, i })).filter(({ f }) => OBSERVED.has(f.verdict));
  const size = (f: CidFragment) => Math.abs(f.rel_diff_pct ?? 0);
  const site = idx.filter(({ f }) => f.contains_site).sort((a, b) => size(b.f) - size(a.f));
  const free = idx.filter(({ f }) => !f.contains_site).sort((a, b) => size(a.f) - size(b.f));
  const k = Math.min(site.length, Math.max(n - Math.min(free.length, Math.floor(n / 2)), Math.ceil(n / 2)));
  return [...site.slice(0, k), ...free.slice(0, n - k)].map(({ i }) => i);
}

export interface CidMobilogramsInput {
  title: string;
  cid: CidResult;
  aName: string;
  bName: string;
  fragments?: number[];
}

export function cidMobilogramsPanel(input: CidMobilogramsInput): PanelBuilder {
  return (width, height) => {
    const { cid } = input;
    const chosen = (input.fragments ?? pickFragments(cid)).filter((i) => cid.mobilograms?.[i]);
    const shared = !!cid.rt_map?.shared;
    const items: Prim[] = [];
    const yTicks = [0, 50, 100];
    const left = yAxisWidth(yTicks, true);
    const legendH = CAP + 4;
    const right = width - 3;
    const gap = 5;
    const n = Math.max(1, chosen.length);
    const cellW = (right - left - gap * (n - 1)) / n;
    const plotTop = legendH + CAP + 4;
    const plotBottom = height - X_AXIS_H_NOLABEL - (CAP + 4);
    const sy = linear([0, 105], [plotBottom, plotTop]);
    const rows: (string | number | null)[][] = [];
    chosen.forEach((fi, k) => {
      const f = cid.fragments[fi];
      const mg = cid.mobilograms![fi];
      const x0 = left + k * (cellW + gap);
      const traces = shared ? [{ s: mg.a, color: STYLE.ink, dash: undefined as number[] | undefined, name: "both" }]
        : [{ s: mg.a, color: peakColor(0), dash: undefined, name: input.aName }, { s: mg.b, color: peakColor(1), dash: [2, 1], name: input.bName }];
      // The 1/K0 span where either trace carries >= 5% of its maximum, padded.
      const xs = traces.flatMap((t) => {
        const m = Math.max(0, ...t.s.y);
        return t.s.x.filter((_, i) => t.s.y[i] > 0 && t.s.y[i] >= 0.05 * m);
      });
      const centre = [f.mobility_a, f.mobility_b].filter((v): v is number => v != null && Number.isFinite(v));
      let lo = xs.length ? Math.min(...xs) : (centre[0] ?? 0.5) - 0.03;
      let hi = xs.length ? Math.max(...xs) : (centre[0] ?? 0.5) + 0.03;
      const pad = Math.max(0.01, (hi - lo) * 0.25);
      lo -= pad;
      hi += pad;
      const sx = linear([lo, hi], [x0, x0 + cellW]);
      const paths: Prim[] = [];
      for (const t of traces) {
        const inView = t.s.y.filter((_, i) => t.s.x[i] >= lo && t.s.x[i] <= hi);
        const m = Math.max(1e-12, ...inView);
        paths.push({ t: "path", d: linePath(t.s.x, t.s.y.map((v) => (100 * v) / m), sx, sy), stroke: t.color, w: STYLE.trace, dash: t.dash });
        t.s.x.forEach((x, i) => rows.push([f.label, f.mz, t.name, x, t.s.y[i]]));
      }
      if (shared) {
        for (const c of centre) items.push({ t: "line", x1: sx(c), y1: plotTop, x2: sx(c), y2: plotTop + 3, stroke: STYLE.ink, w: STYLE.axis });
      }
      items.push({ t: "group", dx: 0, dy: 0, items: paths, clip: { x: x0, y: plotTop - 1, w: cellW, h: plotBottom - plotTop + 1 } });
      const head: Run[] = [...fragmentRuns(f), { s: f.contains_site ? " · site" : " · no site" }];
      items.push({ t: "text", x: x0 + cellW / 2, y: plotTop - 2, runs: head, size: STYLE.text, anchor: "middle" });
      const tk = ticksIn(lo, hi, 3);
      items.push(...axisBottom(sx, plotBottom, tk, null));
      if (k === 0) items.push(...axisLeft(sy, x0, yTicks, runs("Relative intensity (%)")));
      else items.push({ t: "line", x1: x0, y1: plotTop, x2: x0, y2: plotBottom, stroke: STYLE.ink, w: STYLE.axis });
    });
    items.push({ t: "text", x: (left + right) / 2, y: height - 2, runs: MOBILITY_LABEL, size: STYLE.text, anchor: "middle" });
    items.push(...legendRow(shared ? [{ label: runs(`${input.aName} + ${input.bName} (co-eluting)`), color: STYLE.ink, kind: "line" }]
      : [{ label: runs(input.aName), color: peakColor(0), kind: "line" }, { label: runs(input.bName), color: peakColor(1), kind: "line", dash: [2, 1] }],
    left, legendH / 2).items);
    const notes = chosen.length ? [] : ["no fragment mobilograms to show"];
    return {
      kind: "cid-mobilograms", title: input.title, width, height, items, notes,
      data: [{ name: "cid_fragment_mobilograms", columns: ["ion", "fragment_mz", "peak", "inv_k0_vs_cm2", "intensity"], rows }],
    };
  };
}
