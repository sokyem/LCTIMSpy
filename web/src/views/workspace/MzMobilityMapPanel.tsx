import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { Grid3x3, Loader2, MousePointerClick, ZoomOut } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { api, type MzMobilityMaps } from "../../api/client";
import { Plot } from "../../components/Plot";
import { Banner, Empty, Segmented } from "../../components/ui";
import { fmtMz } from "../../lib/format";
import { seriesColor, windowName } from "../../lib/palette";
import { cssVar } from "../../lib/theme";
import { useFetch } from "../../lib/useFetch";
import { axisRange } from "../../lib/workspace";
import { useStore } from "../../store";
import { SEQ_DARK, SEQ_LIGHT } from "./MapPanel";
import { Panel } from "./Panel";
import { PickChip, SliceSource, useSlices } from "./slices";
import type { Workspace } from "./useWorkspace";

const xId = (i: number) => (i === 0 ? "x" : `x${i + 1}`);
const xKey = (i: number) => (i === 0 ? "xaxis" : `xaxis${i + 1}`);
const round4 = (x: number) => Math.round(x * 1e4) / 1e4;

/**
 * The "4D" view: for each RT slice (an isomer's window, or the RT cursor), the
 * m/z x 1/K0 intensity map. Columns share both axes and one colour scale, so
 * W1 and W2 compare cell by cell: an isomer pair shows as the same m/z at two 1/K0.
 */
export function MzMobilityMapPanel({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { focus, tgs, diff, slotOf, labelOf } = ws;
  const d = useStore((s) => s.display);
  const query = useStore((s) => s.query);
  const { setDisplay, setPicked } = useStore.getState();
  const plotRef = useRef<HTMLDivElement | null>(null);
  const slices = useSlices(ws);
  // What the m/z axis covers: one target's neighbourhood (isotopes included), all targets, or everything.
  const [extent, setExtent] = useState<string>("target0");
  const [mobView, setMobView] = useState<[number, number] | null>(null);

  // Default to one target: over a wide m/z range a bin is wider than an isotope spacing
  // and the isomer's spot shrinks to a pixel.
  const one = extent.startsWith("target") ? tgs[Number(extent.slice(6))] ?? tgs[0] : undefined;
  const extentRange: [number, number] | null = one
    ? [round4(one.mz - 1.5), round4(one.mz + 3.5)]
    : extent === "span" && tgs.length
      ? [round4(Math.min(...tgs.map((t) => t.mz)) - 4), round4(Math.max(...tgs.map((t) => t.mz)) + 6)]
      : null;
  const mzRange = d.mzView ?? extentRange;
  const means = useMemo(
    () => (slices.isCursor ? [] : (diff?.per_window ?? []).filter((r) => r.sample_id === focus?.id && r.avg_mobility != null)),
    [diff, focus?.id, slices.isCursor],
  );
  // 1/K0 axis: around the isomers' mean 1/K0 (a conformer spans ~0.01-0.03), or the whole range.
  const [mobAll, setMobAll] = useState(false);
  const mobDefault: [number, number] | null = !mobAll && means.length
    ? [round4(Math.min(...means.map((r) => r.avg_mobility as number)) - 0.08), round4(Math.max(...means.map((r) => r.avg_mobility as number)) + 0.08)]
    : null;
  const mobRange = mobView ?? mobDefault;
  const n = slices.ranges.length;
  const req = focus && n
    ? {
        dataset_id: focus.id,
        rt_ranges: slices.ranges,
        mz_range: mzRange,
        mobility_range: mobRange,
        mz_bins: n <= 2 ? 360 : 220,
        mobility_bins: 220,
      }
    : null;
  const res = useFetch<MzMobilityMaps>(req && JSON.stringify(req), (signal) => api.post("/signals/mz-mobility-map", req, signal), 250);
  const maps = res.data?.maps ?? [];
  const empty = res.data != null && maps.every((m) => !m.mz.length);

  const { data, layout } = useMemo(() => {
    const text = cssVar("--text");
    const accent = cssVar("--accent");
    const ink = cssVar("--text-muted");
    // One colour scale for every column: sqrt so minor conformers stay visible next to the main one.
    const zs = maps.map((m) => m.z.map((row) => row.map(Math.sqrt)));
    const zmax = Math.max(1e-9, ...zs.flatMap((z) => z.map((row) => Math.max(0, ...row))));
    const gap = 0.03;
    const w = (1 - gap * (maps.length - 1)) / Math.max(1, maps.length);

    const data: Data[] = [];
    const shapes: Partial<Shape>[] = [];
    const annotations: Partial<Annotations>[] = [];
    const l: Record<string, unknown> = {
      hovermode: "closest",
      showlegend: false,
      margin: { t: 26, b: 40, l: 64, r: 8 },
      yaxis: {
        title: { text: "1/K0 (V·s/cm²)" }, anchor: "x",
        ...(mobRange ? { range: mobRange, autorange: false } : { autorange: true }),
      },
      coloraxis: {
        colorscale: dark ? SEQ_DARK : SEQ_LIGHT, cmin: 0, cmax: zmax,
        colorbar: { title: { text: "√ intensity", side: "right" }, thickness: 10, len: 0.8, outlinewidth: 0, tickfont: { size: 10 } },
      },
      uirevision: `${focus?.id}|${n}|${extent}|${mobAll}`,
    };

    maps.forEach((m, i) => {
      const x = xId(i);
      const x0 = i * (w + gap);
      l[xKey(i)] = {
        domain: [x0, x0 + w], anchor: "y",
        title: { text: i === Math.floor((maps.length - 1) / 2) ? "m/z" : "" },
        ...(i > 0 ? { matches: "x" } : {}),
        ...(mzRange ? { range: mzRange, autorange: false } : { autorange: true }),
      };
      if (m.mz.length) {
        data.push({
          type: "heatmap", x: m.mz, y: m.mobility, z: zs[i], xaxis: x, yaxis: "y", coloraxis: "coloraxis",
          name: slices.names[i],
          hovertemplate: `${slices.names[i]}<br>m/z %{x:.3f}<br>1/K0 %{y:.4f}<br>√I %{z:.3s}<extra></extra>`,
        } as unknown as Data);
      }
      annotations.push({
        xref: `${x} domain` as never, yref: "paper", x: 0, y: 1, xanchor: "left", yanchor: "bottom", showarrow: false,
        font: { size: 11, color: text },
        text: `<b>${slices.names[i]}</b> · ${m.rt_start.toFixed(2)}–${m.rt_end.toFixed(2)} min`,
      });
      // Where the targets are: ticks on the top and bottom edges, in the target's colour,
      // so they never cover the signal they point at.
      for (const t of tgs) {
        if (mzRange && (t.mz < mzRange[0] || t.mz > mzRange[1])) continue;
        for (const [y0, y1] of [[0, 0.04], [0.96, 1]])
          shapes.push({
            type: "line", xref: x as never, yref: "paper", x0: t.mz, x1: t.mz, y0, y1, layer: "above",
            line: { color: seriesColor(slotOf(t.mz), dark) ?? ink, width: 2.5 },
          });
      }
      // Mean 1/K0 of each target measured in this window (the statistics' numbers).
      const rows = means.filter((r) => r.window === i);
      if (rows.length) {
        data.push({
          type: "scatter", mode: "markers", xaxis: x, yaxis: "y",
          x: rows.map((r) => r.target_mz), y: rows.map((r) => r.avg_mobility as number),
          text: rows.map((r) => labelOf(r.target_mz)),
          // Open, so the spot it marks stays visible inside it.
          marker: { size: 13, symbol: "diamond-open", color: rows.map((r) => seriesColor(slotOf(r.target_mz), dark) ?? ink), line: { width: 2 } },
          hovertemplate: `%{text} · ${windowName(i)}<br>mean 1/K0 %{y:.4f}<extra></extra>`,
          name: `means ${windowName(i)}`,
        } as Data);
      }
    });

    const rng = query.mobility_range;
    if (rng)
      for (const y of rng)
        shapes.push({ type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: y, y1: y, line: { color: accent, width: 1.2, dash: "dash" } });
    l.shapes = shapes;
    l.annotations = annotations;
    return { data, layout: l as Partial<Layout> };
  }, [maps, means, dark, tgs, mobRange?.join(","), query.mobility_range, slices.names.join("|"), focus?.id, extent, mzRange?.join(",")]);

  return (
    <Panel
      id="ws-4d"
      title="m/z × mobility maps (4D)"
      sub={
        <>
          {focus?.name} · one map per RT slice, shared axes and colour scale · ◆ = mean 1/K0 · edge ticks = targets
          {query.mobility_range && " · dashed = 1/K0 range"}
        </>
      }
      plotRef={plotRef}
      exportName={`mz-mobility-map_${focus?.name ?? ""}`}
      actions={
        <>
          {res.loading && <Loader2 size={14} className="spin faint" aria-label="Loading" />}
          <PickChip from="map" />
          <SliceSource />
          {!d.mzView && (
            <select className="select input-sm" aria-label="m/z range of the maps" value={extent} onChange={(e) => setExtent(e.target.value)}>
              {tgs.map((t, i) => <option key={t.mz} value={`target${i}`}>{labelOf(t.mz)} (−1.5/+3.5)</option>)}
              {tgs.length > 1 && <option value="span">All targets</option>}
              <option value="full">Full m/z</option>
            </select>
          )}
          {!mobView && means.length > 0 && (
            <Segmented label="1/K0 extent" value={mobAll ? "all" : "isomers"} onChange={(v) => setMobAll(v === "all")}
                       options={[{ value: "isomers", label: "Isomers" }, { value: "all", label: "All 1/K0" }]} />
          )}
          {(d.mzView || mobView) && (
            <button className="btn btn-ghost btn-sm" onClick={() => { setDisplay({ mzView: null }); setMobView(null); }} title="Undo the zoom">
              <ZoomOut size={13} aria-hidden /> Reset zoom
            </button>
          )}
        </>
      }
    >
      {res.error && <Banner kind="err" title="Could not build the maps">{res.error.message}</Banner>}
      {!n ? (
        <Empty icon={<MousePointerClick size={28} aria-hidden />} title="Nothing to show yet">
          Set RT windows, or click a chromatogram to place the RT cursor.
        </Empty>
      ) : empty ? (
        <Empty icon={<Grid3x3 size={28} aria-hidden />} title="No signal">No points with mobility in this m/z range and RT slice.</Empty>
      ) : (
        <>
          <div className="ws-plot-wrap" style={{ height: 400 }}>
            <Plot
              className="plot-fill"
              dark={dark}
              data={data}
              layout={layout}
              plotRef={plotRef}
              onRelayout={(p) => {
                const rx = axisRange(p, "x");
                const ry = axisRange(p, "y");
                if (rx !== undefined) setDisplay({ mzView: rx && [round4(rx[0]), round4(rx[1])] });
                if (ry !== undefined) setMobView(ry && [round4(ry[0]), round4(ry[1])]);
              }}
              onClick={(e) => {
                const x = e.points?.[0]?.x;
                if (typeof x === "number") setPicked({ mz: x, from: "map" });
              }}
              ariaLabel={`m/z by mobility intensity maps of ${focus?.name} for ${slices.names.join(", ")}`}
            />
          </div>
          <div className="plot-hint">
            <MousePointerClick size={14} aria-hidden />
            Drag a box to zoom (m/z is shared with the spectra; finer bins are fetched); double-click to reset. Click a spot to add its m/z as a target.
            {mzRange && ` m/z ${fmtMz(mzRange[0])}–${fmtMz(mzRange[1])}.`}
          </div>
        </>
      )}
    </Panel>
  );
}
