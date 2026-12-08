import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { useMemo } from "react";

import { api } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner } from "../components/ui";
import { SEQ_DARK, SEQ_LIGHT, seriesColor, WINDOW_DASH } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { isomerIndex, isomerName, SelectReplicate, SelectTarget, useFocus } from "./common";

interface MzImMap {
  rt_start: number;
  rt_end: number;
  mz: number[];
  mobility: number[];
  z: number[][];
}

/**
 * m/z x 1/K0 of the selected replicate over its peaks' RT span, around the
 * isotope envelope: the transitions as dotted rules, each isomer's 1/K0 box as
 * a dashed range. Shows what else co-elutes and co-mobilises with the target.
 */
export function MzMobilityMapPane() {
  const { project, shown, replicate, peaks } = useFocus();
  const dark = useDarkMode();
  const pre = shown?.precursor ?? null;

  const req = useMemo(() => {
    if (!pre || !replicate || !peaks.length) return null;
    const ms1 = pre.transitions.filter((t) => t.level === "ms1").map((t) => t.mz);
    return {
      dataset_id: replicate.dataset_id,
      rt_ranges: [{ start: Math.min(...peaks.map((k) => k.rt_start)), end: Math.max(...peaks.map((k) => k.rt_end)) }],
      mz_range: [Math.min(pre.mz, ...ms1) - 1.5 / pre.charge, Math.max(pre.mz, ...ms1) + 1.5 / pre.charge],
      mz_bins: 300, mobility_bins: 120,
    };
  }, [pre, replicate, peaks]);
  const res = useFetch<{ maps: MzImMap[] }>(req && JSON.stringify(req), (signal) => api.post("/signals/mz-mobility-map", req, signal), 200);
  const map = res.data?.maps[0] ?? null;

  const figure = useMemo(() => {
    if (!map || !pre || !shown) return null;
    const text = cssVar("--text");
    const data: Data[] = [{
      type: "heatmap", x: map.mz, y: map.mobility, z: map.z.map((r) => r.map(Math.sqrt)),
      colorscale: dark ? SEQ_DARK : SEQ_LIGHT, showscale: false,
      hovertemplate: "m/z %{x:.4f}<br>1/K0 %{y:.4f}<br>√I %{z:.3s}<extra></extra>",
    } as unknown as Data];
    const ms1 = pre.transitions.filter((t) => t.level === "ms1");
    const shapes: Partial<Shape>[] = ms1.map((t) => ({
      type: "line", xref: "x", yref: "paper", x0: t.mz, x1: t.mz, y0: 0, y1: 1,
      line: { color: seriesColor(t.slot, dark) ?? text, width: 1, dash: "dot" },
    }));
    const annotations: Partial<Annotations>[] = ms1.map((t) => ({
      x: t.mz, xref: "x", y: 1, yref: "paper", yanchor: "bottom", showarrow: false, text: t.label, font: { size: 10, color: text },
    }));
    for (const k of peaks) {
      if (k.im_start == null || k.im_end == null) continue;
      const dash = WINDOW_DASH[isomerIndex(shown.group, k.molecule_id) % WINDOW_DASH.length];
      shapes.push({ type: "rect", xref: "paper", yref: "y", x0: 0, x1: 1, y0: k.im_start, y1: k.im_end,
                    fillcolor: "rgba(0,0,0,0)", line: { color: text, width: 1.2, dash } });
      annotations.push({ x: 1, xref: "paper", xanchor: "right", y: k.im_end, yref: "y", yanchor: "bottom", showarrow: false,
                         text: `${isomerName(shown.group, k.molecule_id)} box`, font: { size: 10, color: text } });
    }
    // Zoom 1/K0 to where the signal is (rows above 2% of the brightest), and the boxes.
    const peak = Math.max(0, ...map.z.map((r) => Math.max(0, ...r)));
    const rows = map.mobility.filter((_, i) => Math.max(0, ...map.z[i]) > 0.02 * peak);
    const ys = [...rows, ...peaks.flatMap((k) => (k.im_start != null ? [k.im_start, k.im_end!] : []))];
    const yRange = ys.length ? [Math.min(...ys) - 0.03, Math.max(...ys) + 0.03] : undefined;
    const layout: Partial<Layout> = {
      margin: { l: 60, r: 8, t: 22, b: 40 }, shapes, annotations,
      xaxis: { title: { text: "m/z" } },
      yaxis: { title: { text: "1/K0 (V·s/cm²)" }, ...(yRange ? { range: yRange } : {}) },
      uirevision: `${replicate?.id}|${pre.id}`,
    };
    return { data, layout };
  }, [map, pre, shown, peaks, dark, replicate?.id]);

  if (!project || !shown) return <SelectTarget what="its m/z × 1/K0 map" />;

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">
          {replicate?.name ?? "–"}{map ? ` · ${map.rt_start.toFixed(2)}–${map.rt_end.toFixed(2)} min` : ""}
        </strong>
        {res.loading && <span className="faint">Loading…</span>}
      </div>
      <div className="pane-scroll">
        {!replicate && <SelectReplicate what="its m/z × 1/K0 map" />}
        {res.error && <Banner kind="err" title="Could not load the map">{res.error.message}</Banner>}
        {replicate && !peaks.length && <p className="faint pad">No peaks in {replicate.name} yet.</p>}
        {figure && (
          <Plot className="plot-fill plot-mzmap" data={figure.data} layout={figure.layout} dark={dark}
                ariaLabel={`m/z by 1/K0 map of ${replicate?.name} over the peaks`} />
        )}
      </div>
    </div>
  );
}
