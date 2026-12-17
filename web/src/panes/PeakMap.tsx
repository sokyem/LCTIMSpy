import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { Eraser, MousePointerSquareDashed } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { api } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner, Segmented } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { newPeak, peakOf, r4, setOps } from "../doc/peaks";
import type { Op } from "../doc/types";
import { SEQ_DARK, SEQ_LIGHT, WINDOW_DASH } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { type Rect, rectEdits } from "../lib/workspace";
import { isomerIndex, isomerName, SelectReplicate, SelectTarget, useFocus } from "./common";

interface RtImMap {
  precursor_id: string;
  replicate_id: string;
  rt: number[];
  mobility: number[];
  z: number[][];
}

/**
 * RT x 1/K0 of the precursor in the selected replicate, with each isomer's peak
 * as a box: drag its sides to change the RT bounds and the 1/K0 box together.
 */
export function PeakMapPane() {
  const { project, shown, replicate, key, peaks, isomerId, selectedPeakId } = useFocus();
  const rev = useDoc((s) => s.status.rev);
  const edit = useDoc((s) => s.edit);
  const select = useDoc((s) => s.select);
  const dark = useDarkMode();
  const [tool, setTool] = useState<"zoom" | "box">("zoom");
  const [nonce, setNonce] = useState(0);
  const plotRef = useRef<HTMLDivElement | null>(null);

  const pid = shown?.precursor.id ?? null;
  const rid = replicate?.id ?? null;
  // The RT extent: the peaks with room around them, on a 0.2 min grid so a small drag
  // does not refetch (the whole run when there are no peaks).
  const rtRange = useMemo<[number, number] | null>(() => {
    if (!peaks.length) return null;
    const lo = Math.min(...peaks.map((k) => k.rt_start));
    const hi = Math.max(...peaks.map((k) => k.rt_end));
    const pad = Math.max(hi - lo, 0.2) * 0.6;
    return [Math.max(0, Math.floor((lo - pad) * 5) / 5), Math.ceil((hi + pad) * 5) / 5];
  }, [peaks]);
  const { data, error, loading } = useFetch<RtImMap>(
    pid && rid ? `${pid}|${rid}|${rtRange?.join(",")}` : null,
    (signal) => api.post<RtImMap>(`/quant/${pid}/rt-im-map`, { replicate_id: rid, rt_range: rtRange, rt_bins: 160, im_bins: 120 }, signal),
    80,
  );
  const map = data && data.precursor_id === pid && data.replicate_id === rid ? data : null;

  const imExtent: [number, number] | null = map?.mobility.length ? [map.mobility[0], map.mobility[map.mobility.length - 1]] : null;
  const rects: Rect[] = useMemo(
    () => peaks.map((k) => ({ x0: k.rt_start, x1: k.rt_end, y0: k.im_start ?? imExtent?.[0] ?? 0, y1: k.im_end ?? imExtent?.[1] ?? 1 })),
    [peaks, imExtent?.[0], imExtent?.[1]],
  );

  const figure = useMemo(() => {
    if (!map || !shown) return null;
    const text = cssVar("--text");
    const edge = cssVar("--text");
    const primary = cssVar("--primary");
    const ring = cssVar("--surface");
    const data: Data[] = [{
      type: "heatmap", x: map.rt, y: map.mobility, z: map.z.map((r) => r.map(Math.sqrt)),
      colorscale: dark ? SEQ_DARK : SEQ_LIGHT, showscale: true,
      colorbar: { title: { text: "√ intensity", side: "right" }, thickness: 10, len: 0.8, outlinewidth: 0, tickfont: { size: 10 } },
      hovertemplate: "RT %{x:.3f} min<br>1/K0 %{y:.4f}<br>√I %{z:.3s}<extra></extra>",
    } as unknown as Data];
    const shapes: Partial<Shape>[] = [];
    const annotations: Partial<Annotations>[] = [];
    peaks.forEach((k, i) => {
      const r = rects[i];
      const sel = k.id === selectedPeakId;
      const dash = WINDOW_DASH[isomerIndex(shown.group, k.molecule_id) % WINDOW_DASH.length];
      shapes.push({
        type: "rect", xref: "x", yref: "y", ...r, fillcolor: "rgba(0,0,0,0)",
        line: { color: sel ? primary : edge, width: sel ? 2.5 : 1.5, dash: k.im_start == null ? "dot" : dash },
      });
      annotations.push({
        x: r.x0, y: r.y1, xref: "x", yref: "y", xanchor: "left", yanchor: "bottom", showarrow: false,
        text: isomerName(shown.group, k.molecule_id), font: { size: 11, color: text }, bgcolor: ring, opacity: 0.9,
      });
    });
    const layout: Partial<Layout> = {
      margin: { l: 60, r: 8, t: 8, b: 40 },
      xaxis: { title: { text: "Retention time (min)" } },
      yaxis: { title: { text: "1/K0 (V·s/cm²)" } },
      shapes, annotations,
      dragmode: tool === "box" ? "select" : "zoom",
      selections: [],
      uirevision: `${pid}|${rid}`,
      editrevision: `${rev}|${nonce}`,
    } as Partial<Layout>;
    return { data, layout };
  }, [map, shown, peaks, rects, selectedPeakId, dark, tool, rev, nonce, pid, rid]);

  if (!project || !shown) return <SelectTarget what="its RT × 1/K0 map" />;

  const peakFor = key ? peakOf(project, key, isomerId) : null;
  const boxOps = (k: (typeof peaks)[number], r: Rect): Op[] => {
    // A box that spans the whole map is no box.
    const whole = imExtent && Math.abs(r.y0 - imExtent[0]) < 1e-3 && Math.abs(r.y1 - imExtent[1]) < 1e-3;
    const im = k.im_start == null && whole ? {} : { im_start: r4(r.y0), im_end: r4(r.y1) };
    return setOps(k, { rt_start: r.x0, rt_end: r.x1, ...im });
  };

  const onRelayout = (payload: Record<string, unknown>) => {
    const ops: Op[] = [];
    for (const [i, r] of rectEdits(payload, rects)) {
      const k = peaks[i];
      if (!k) continue;
      ops.push(...boxOps(k, r));
      select({ peakId: k.id });
    }
    if (ops.length) void edit(ops, "Move peak box");
    else if (Object.keys(payload).some((k) => k.startsWith("shapes"))) setNonce((n) => n + 1);
  };

  const onSelected = (e: unknown) => {
    const range = (e as { range?: { x?: number[]; y?: number[] } } | null)?.range;
    if (tool !== "box" || !key || !range?.x || !range?.y) return;
    const [x0, x1] = [Math.min(...range.x), Math.max(...range.x)];
    const [y0, y1] = [Math.min(...range.y), Math.max(...range.y)];
    if (!(x1 > x0 && y1 > y0)) return;
    const ops: Op[] = peakFor
      ? setOps(peakFor, { rt_start: x0, rt_end: x1, im_start: y0, im_end: y1 })
      : [{ op: "insert", kind: "peak", parent: key, value: newPeak(isomerId, [x0, x1], [y0, y1]) as never }];
    if (ops.length) void edit(ops, `Set ${isomerName(shown.group, isomerId)} peak box`);
  };

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">{replicate?.name ?? "–"}</strong>
        {loading && <span className="faint">Loading…</span>}
        <span className="pane-spacer" />
        <Segmented label="Dragging on the map" value={tool} onChange={setTool}
                   options={[{ value: "zoom", label: "Zoom" }, { value: "box", label: `Set ${isomerName(shown.group, isomerId)} box` }]} />
        <button className="btn btn-ghost btn-sm" disabled={!peakFor || peakFor.im_start == null}
                title="Integrate this isomer over all 1/K0 again"
                onClick={() => peakFor && void edit(setOps(peakFor, { im_start: null, im_end: null }), "Clear 1/K0 box")}>
          <Eraser size={13} aria-hidden /> Clear box
        </button>
      </div>
      <div className="pane-scroll">
        {!replicate ? <SelectReplicate what="the RT × 1/K0 map" /> : null}
        {error && <Banner kind="err" title="Could not load the map">{error.message}</Banner>}
        {figure && (
          <Plot className="plot-fill plot-peakmap" data={figure.data} layout={figure.layout} dark={dark}
                config={tool === "box" ? NO_SHAPE_EDITS : SHAPE_EDITS} plotRef={plotRef}
                ariaLabel={`RT by 1/K0 map of ${shown.molecule?.name ?? shown.group.label} in ${replicate?.name}`}
                onRelayout={onRelayout} onSelected={onSelected}
                onPlotClick={(p) => {
                  const i = rects.findIndex((r) => p.x >= r.x0 && p.x <= r.x1 && p.y >= r.y0 && p.y <= r.y1);
                  select({ peakId: i >= 0 ? peaks[i].id : null });
                }} />
        )}
      </div>
      <div className="plot-hint">
        <MousePointerSquareDashed size={14} aria-hidden />
        {tool === "box"
          ? `Drag a box around the ${isomerName(shown.group, isomerId)} signal to set its RT bounds and 1/K0 box.`
          : "Drag a box's sides to change its RT bounds and 1/K0 range. Dotted boxes have no 1/K0 limit yet."}
      </div>
    </div>
  );
}

const SHAPE_EDITS = { edits: { shapePosition: true } };
const NO_SHAPE_EDITS = { edits: { shapePosition: false } };
