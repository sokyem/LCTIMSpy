// Trace panels: overlaid extracted-ion chromatograms (or mobilograms) with each isomer
// peak shaded in its colour and labelled above the plot.

import { STYLE } from "./journal";
import {
  axisBottom, axisLeft, CAP, intensityScale, legend, linear, linePath, MOBILITY_LABEL, type PanelBuilder,
  RT_LABEL, ticksIn, X_AXIS_H, yAxisWidth,
} from "./plot";
import { type Prim, type Run, runs, runsWidth } from "./scene";

export interface TraceSeries {
  label: string;
  x: number[];
  y: number[];
  color: string;
  dash?: number[];
}

export interface TraceRegion {
  label: string;
  x0: number;
  x1: number;
  color: string;
  apex?: number | null;
}

export interface TraceInput {
  kind: "eic" | "mobilogram";
  title: string;
  series: TraceSeries[];
  regions?: TraceRegion[];
  xLabel?: Run[];
  xRange?: [number, number] | null;
  /** y as % of the tallest point in view instead of absolute intensity. */
  relative?: boolean;
  legend?: boolean;
}

function dataRange(input: TraceInput): [number, number] {
  if (input.xRange) return input.xRange;
  // Where each trace carries signal (>= 1% of its own maximum), not its noise floor.
  const xs = input.series.flatMap((s) => {
    const m = Math.max(0, ...s.y.filter(Number.isFinite));
    return s.x.filter((v, i) => Number.isFinite(v) && s.y[i] > 0 && s.y[i] >= 0.01 * m);
  });
  const rs = (input.regions ?? []).flatMap((r) => [r.x0, r.x1]);
  const all = [...xs, ...rs];
  if (!all.length) return [0, 1];
  let lo = Math.min(...rs.length ? rs : all);
  let hi = Math.max(...rs.length ? rs : all);
  const pad = Math.max((hi - lo) * 0.6, input.kind === "eic" ? 0.1 : 0.01);
  lo = Math.max(Math.min(...all), lo - pad);
  hi = Math.min(Math.max(...all), hi + pad);
  return hi > lo ? [lo, hi] : [lo - 0.5, hi + 0.5];
}

export function tracePanel(input: TraceInput): PanelBuilder {
  return (width, height) => {
    const [lo, hi] = dataRange(input);
    const inView = (s: TraceSeries) => s.y.filter((v, i) => s.x[i] >= lo && s.x[i] <= hi && Number.isFinite(v));
    const vmax = Math.max(0, ...input.series.flatMap(inView));
    const [div, yLabel] = input.relative ? [vmax / 100 || 1, runs("Relative intensity (%)")] : intensityScale(vmax);
    const top = vmax / div;
    const yTicks = ticksIn(0, top * 1.05, 4);
    const left = yAxisWidth(yTicks, true);
    const regions = input.regions ?? [];
    const plotTop = regions.length ? CAP + 4 : 3;
    const plotBottom = height - X_AXIS_H;
    const right = width - 3;
    const sx = linear([lo, hi], [left, right]);
    const sy = linear([0, Math.max(top * 1.05, 1e-12)], [plotBottom, plotTop]);
    const items: Prim[] = [];
    const notes: string[] = [];

    for (const r of regions) {
      const a = Math.max(left, sx(Math.max(lo, r.x0)));
      const b = Math.min(right, sx(Math.min(hi, r.x1)));
      if (b > a) items.push({ t: "rect", x: a, y: plotTop, w: b - a, h: plotBottom - plotTop, fill: r.color, fillOpacity: STYLE.shade });
    }
    const paths: Prim[] = input.series.map((s) => ({
      t: "path", d: linePath(s.x, s.y.map((v) => v / div), sx, sy), stroke: s.color, w: STYLE.trace, dash: s.dash,
    }));
    items.push({ t: "group", dx: 0, dy: 0, items: paths, clip: { x: left, y: plotTop - 1, w: right - left, h: plotBottom - plotTop + 1 } });

    // Region labels above the plot, nudged apart left to right.
    let lastEnd = -Infinity;
    const placed = regions.map((r) => {
      const at = r.apex != null && Number.isFinite(r.apex) ? r.apex : (r.x0 + r.x1) / 2;
      return { r, x: sx(Math.min(hi, Math.max(lo, at))), w: runsWidth(runs(r.label), STYLE.text) };
    }).sort((a, b) => a.x - b.x);
    for (const p of placed) {
      let x = Math.max(p.x, lastEnd + 1.5 + p.w / 2);
      x = Math.min(x, width - p.w / 2 - 0.5);
      if (x - p.w / 2 < lastEnd + 1) {
        notes.push(`no room for the label ${p.r.label}`);
        continue;
      }
      items.push({ t: "text", x, y: plotTop - 1.5, runs: runs(p.r.label), size: STYLE.text, anchor: "middle" });
      lastEnd = x + p.w / 2;
    }

    items.push(...axisLeft(sy, left, yTicks, yLabel));
    items.push(...axisBottom(sx, plotBottom, ticksIn(lo, hi, Math.max(3, Math.round((right - left) / 40))),
      input.xLabel ?? (input.kind === "eic" ? RT_LABEL : MOBILITY_LABEL)));
    if (input.legend !== false && input.series.length > 1) {
      const lg = legend(input.series.map((s) => ({ label: runs(s.label), color: s.color, kind: "line", dash: s.dash })), right - 1, plotTop + 1);
      items.push(...lg.items);
    }

    const xName = input.kind === "eic" ? "retention_time_min" : "inv_k0_vs_cm2";
    return {
      kind: input.kind, title: input.title, width, height, items, notes,
      data: [
        { name: input.kind === "eic" ? "chromatograms" : "mobilograms", columns: ["series", xName, "intensity"],
          rows: input.series.flatMap((s) => s.x.map((x, i) => [s.label, x, s.y[i]])) },
        ...(regions.length ? [{ name: "peaks", columns: ["peak", `${xName}_start`, `${xName}_end`, "apex"],
                                rows: regions.map((r) => [r.label, r.x0, r.x1, r.apex ?? null]) }] : []),
      ],
    };
  };
}
