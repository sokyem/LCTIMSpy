import type { Data, Layout, Shape } from "plotly.js";
import { Loader2, Map as MapIcon } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { api, type RtMobilityMap } from "../../api/client";
import { Plot } from "../../components/Plot";
import { Banner, Empty, Segmented } from "../../components/ui";
import { fmtMz } from "../../lib/format";
import { seriesColor, WINDOW_DASH, windowName } from "../../lib/palette";
import { cssVar } from "../../lib/theme";
import { useFetch } from "../../lib/useFetch";
import { shifted } from "../../lib/workspace";
import { useStore } from "../../store";
import { Panel } from "./Panel";
import type { Workspace } from "./useWorkspace";

// Sequential blue (one hue, light -> dark on light surfaces; reversed on dark so
// "near zero" recedes into the surface). Empty bins stay transparent.
export const SEQ_LIGHT: [number, string][] = [[0, "rgba(0,0,0,0)"], [1e-9, "#cce3fd"], [0.35, "#6aabf1"], [0.7, "#2370cd"], [1, "#0e3d7e"]];
export const SEQ_DARK: [number, string][] = [[0, "rgba(0,0,0,0)"], [1e-9, "#0e3d7e"], [0.35, "#1b64be"], [0.7, "#519ced"], [1, "#cce3fd"]];

export function MapPanel({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { samples, focus, tgs, diff, slotOf, labelOf } = ws;
  const windows = useStore((s) => s.windows);
  const query = useStore((s) => s.query);
  const mapTarget = useStore((s) => s.display.mapTarget);
  const cursor = useStore((s) => s.display.cursor);
  const { setDisplay, setActiveSample } = useStore.getState();
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [zoom, setZoom] = useState<"isomers" | "run">("isomers");

  const target = tgs.find((t) => mapTarget != null && Math.abs(t.mz - mapTarget) < 1e-6);
  const mapTargets = target ? [{ mz: target.mz }] : tgs.map((t) => ({ mz: t.mz }));
  const off = focus ? ws.offsetOf(focus.id) : 0;
  const sw = useMemo(() => shifted(windows, off), [windows, off]);
  const means = useMemo(
    () => (diff?.per_window ?? []).filter(
      (r) => r.sample_id === focus?.id && r.avg_mobility != null && (!target || Math.abs(r.target_mz - target.mz) < 1e-6),
    ),
    [diff, focus?.id, target?.mz],
  );

  let rtRange: number[] | null = null;
  let mobRange: number[] | null = null;
  if (zoom === "isomers" && sw.length) {
    const lo = Math.min(...sw.map((w) => w.start));
    const hi = Math.max(...sw.map((w) => w.end));
    const pad = Math.max(0.1, (hi - lo) * 0.35);
    rtRange = [lo - pad, hi + pad];
    if (means.length) {
      const m = means.map((r) => r.avg_mobility as number);
      mobRange = [Math.min(...m) - 0.06, Math.max(...m) + 0.06];
    }
  }
  const req = focus && mapTargets.length
    ? { dataset_id: focus.id, targets: mapTargets, tolerance: query.tolerance, rt_range: rtRange,
        mobility_range: mobRange, rt_bins: 220, mobility_bins: 140 }
    : null;
  const map = useFetch<RtMobilityMap>(req && JSON.stringify(req), (signal) => api.post("/signals/rt-mobility-map", req, signal), 250);

  const data = useMemo<Data[]>(() => {
    if (!map.data?.rt.length) return [];
    const out: Data[] = [{
      type: "heatmap",
      x: map.data.rt,
      y: map.data.mobility,
      z: map.data.z.map((r) => r.map(Math.sqrt)),
      colorscale: dark ? SEQ_DARK : SEQ_LIGHT,
      showscale: true,
      colorbar: { title: { text: "√ intensity", side: "right" }, thickness: 10, len: 0.8, outlinewidth: 0, tickfont: { size: 10 } },
      hovertemplate: "RT %{x:.3f} min<br>1/K0 %{y:.4f}<br>√I %{z:.3s}<extra></extra>",
      name: "signal",
    } as unknown as Data];
    const ring = cssVar("--surface");
    for (const r of means) {
      const w = sw[r.window];
      if (!w) continue;
      out.push({
        type: "scatter",
        mode: "markers",
        x: [(w.start + w.end) / 2],
        y: [r.avg_mobility as number],
        name: `${labelOf(r.target_mz)} · ${windowName(r.window)}`,
        showlegend: false,
        marker: { size: 10, symbol: "diamond", color: seriesColor(slotOf(r.target_mz), dark) ?? undefined, line: { width: 2, color: ring } },
        hovertemplate: `${labelOf(r.target_mz)} · ${windowName(r.window)}<br>mean 1/K0 %{y:.4f}<extra></extra>`,
      } as Data);
    }
    return out;
  }, [map.data, dark, means, sw, tgs]);

  const layout = useMemo<Partial<Layout>>(() => {
    const edge = cssVar("--band-edge");
    const accent = cssVar("--accent");
    const shapes: Partial<Shape>[] = sw.map((w, i) => ({
      type: "rect", xref: "x", yref: "paper", x0: w.start, x1: w.end, y0: 0, y1: 1,
      line: { color: edge, width: 1.3, dash: WINDOW_DASH[i] }, fillcolor: "rgba(0,0,0,0)",
      label: { text: windowName(i), textposition: "top left", font: { size: 11, color: cssVar("--text") } },
    }));
    const rng = query.mobility_range;
    if (rng)
      for (const y of rng)
        shapes.push({ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: y, y1: y, line: { color: accent, width: 1.3, dash: "dot" } });
    if (cursor != null)
      shapes.push({ type: "line", xref: "x", yref: "paper", x0: cursor + off, x1: cursor + off, y0: 0, y1: 1,
                    line: { color: cssVar("--text"), width: 1, dash: "dot" } });
    return {
      shapes: shapes as Layout["shapes"],
      xaxis: { title: { text: "Retention time (min)" } },
      yaxis: { title: { text: "1/K0 (V·s/cm²)" } },
      margin: { t: 8, b: 40, l: 64, r: 8 },
      hovermode: "closest",
      uirevision: `${focus?.id}|${zoom}`,
    };
  }, [sw, query.mobility_range, focus?.id, zoom, dark, cursor, off]);

  return (
    <Panel
      id="ws-map"
      title="RT × mobility map"
      sub={<>{focus?.name} · {target ? labelOf(target.mz) : `${tgs.length} targets summed`} · ◆ = mean 1/K0 per window</>}
      plotRef={plotRef}
      exportName={`rt-mobility-map_${focus?.name ?? ""}`}
      actions={
        <>
          {map.loading && <Loader2 size={14} className="spin faint" aria-label="Loading" />}
          <select className="select input-sm" aria-label="Sample shown in the map" value={focus?.id ?? ""} onChange={(e) => setActiveSample(e.target.value)}>
            {samples.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
          </select>
          <select
            className="select input-sm"
            aria-label="Target shown in the map"
            value={target ? String(target.mz) : ""}
            onChange={(e) => setDisplay({ mapTarget: e.target.value ? Number(e.target.value) : null })}
          >
            <option value="">All targets</option>
            {tgs.map((t) => <option key={t.mz} value={String(t.mz)}>{t.label || `m/z ${fmtMz(t.mz)}`}</option>)}
          </select>
          <Segmented label="Map extent" value={zoom} onChange={setZoom}
                     options={[{ value: "isomers", label: "Isomers" }, { value: "run", label: "Whole run" }]} />
        </>
      }
    >
      {map.error && <Banner kind="err" title="Could not build the map">{map.error.message}</Banner>}
      {map.data && !map.data.rt.length ? (
        <Empty icon={<MapIcon size={28} aria-hidden />} title="No signal">No points with mobility for these targets in this range.</Empty>
      ) : (
        <div className="ws-plot-wrap" style={{ height: 340 }}>
          <Plot className="plot-fill" dark={dark} data={data} layout={layout} plotRef={plotRef}
                ariaLabel={`Retention time by mobility intensity map for ${focus?.name}`} />
        </div>
      )}
    </Panel>
  );
}
