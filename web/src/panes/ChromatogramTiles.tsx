import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { ChevronLeft, ChevronRight, ImageDown, LineChart } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { api } from "../api/client";
import { Plot, savePlotImage } from "../components/Plot";
import { Banner, Empty, Segmented } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { displayPrecursor, precursorLabel } from "../doc/tree";
import type { IsomerGroup, Peak, PrecursorRow } from "../doc/types";
import { seriesColor, WINDOW_DASH } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { axisSuffix, fmtSI, tileColumns, tileGrid } from "../lib/tiles";
import { useElementSize } from "../lib/useElementSize";
import { useFetch } from "../lib/useFetch";
import { useStore } from "../store";

interface TraceOut {
  transition_id: string;
  label: string;
  slot: number | null;
  kind: string;
  mz: number;
  quantitative: boolean;
  rt: number[];
  intensity: number[];
}
interface ReplicateTraces {
  replicate_id: string;
  name: string;
  condition_id: string | null;
  excluded: boolean;
  extracted: boolean;
  key: string;
  peaks: Peak[];
  traces: TraceOut[];
}
interface QuantTraces {
  precursor_id: string;
  molecule_id: string;
  group_id: string;
  mz: number;
  charge: number;
  replicates: ReplicateTraces[];
}

const PAGE_SIZES = ["6", "12", "24"] as const;
const MARGIN = { l: 56, r: 12, t: 30, b: 6 };

/** Skyline-style small multiples: the selected precursor's traces in every replicate. */
export function ChromatogramTilesPane() {
  const project = useDoc((s) => s.project);
  const rev = useDoc((s) => s.status.rev);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const selection = useDoc((s) => s.selection);
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const notify = useStore((s) => s.notify);
  const dark = useDarkMode();

  const [imBox, setImBox] = useState(false);
  const [pageSize, setPageSize] = useState<(typeof PAGE_SIZES)[number]>("12");
  const [page, setPage] = useState(0);
  const bodyRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLDivElement | null>(null);
  const { width } = useElementSize(bodyRef);

  const shown = useMemo(() => (project ? displayPrecursor(project, selection.nodeId) : null), [project, selection.nodeId]);
  const pid = shown?.precursor.id ?? null;
  const { data, error, loading } = useFetch<QuantTraces>(
    pid ? `${pid}|${rev}|${resultsVersion}|${imBox}` : null,
    (signal) => api.post<QuantTraces>(`/quant/${pid}/chromatograms`, { max_points: 400, im_box: imBox }, signal),
    60,
  );
  const current = data && data.precursor_id === pid ? data : null;

  const size = Number(pageSize);
  const nReps = current?.replicates.length ?? 0;
  const pages = Math.max(1, Math.ceil(nReps / size));
  const pageNow = Math.min(page, pages - 1);
  const reps = useMemo(() => current?.replicates.slice(pageNow * size, (pageNow + 1) * size) ?? [], [current, pageNow, size]);
  const cols = tileColumns(width || 900, reps.length || 1);

  const figure = useMemo(() => {
    if (!project || !shown || !reps.length) return null;
    return buildFigure(reps, cols, shown.group, shown.molecule?.id ?? null, selection.replicateId, results,
                       shown.precursor.charge, shown.precursor.adduct, project.conditions, dark);
  }, [project, shown, reps, cols, selection.replicateId, results, dark]);

  if (!project) return null;
  if (!shown)
    return (
      <div className="pane">
        <Empty icon={<LineChart size={22} />} title="Select a target">
          <span>Choose a molecule or precursor in the Targets pane to see its chromatograms.</span>
        </Empty>
      </div>
    );

  const title = `${shown.molecule?.name ?? shown.group.label} · ${precursorLabel(shown.precursor)}`;
  const exportName = `chromatograms_${(shown.molecule?.name ?? shown.group.label).replace(/[^\w.-]+/g, "_")}_${shown.precursor.charge}`;
  const save = (fmt: "png" | "svg") =>
    savePlotImage(plotRef.current, exportName, fmt).catch((e) => notify("err", `Could not save the image: ${e}`));

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title" title={title}>{title}</strong>
        {loading && <span className="faint">Loading…</span>}
        <span className="pane-spacer" />
        <label className="check" title="Only the signal inside each isomer's 1/K0 box (for isomers split in mobility)">
          <input type="checkbox" checked={imBox} onChange={(e) => setImBox(e.target.checked)} /> 1/K0 box
        </label>
        <Segmented label="Tiles per page" value={pageSize} onChange={(v) => { setPageSize(v); setPage(0); }}
                   options={PAGE_SIZES.map((v) => ({ value: v, label: v }))} />
        {pages > 1 && (
          <span className="row" style={{ gap: 2 }}>
            <button className="btn btn-ghost btn-icon btn-sm" aria-label="Previous page" disabled={pageNow === 0}
                    onClick={() => setPage(pageNow - 1)}><ChevronLeft size={14} /></button>
            <span className="faint" aria-live="polite">{pageNow + 1} / {pages}</span>
            <button className="btn btn-ghost btn-icon btn-sm" aria-label="Next page" disabled={pageNow >= pages - 1}
                    onClick={() => setPage(pageNow + 1)}><ChevronRight size={14} /></button>
          </span>
        )}
        <span className="row" role="group" aria-label="Save chromatograms" style={{ gap: 2 }}>
          <button className="btn btn-ghost btn-sm" onClick={() => void save("png")} title="Save as PNG (2x resolution)">
            <ImageDown size={14} aria-hidden /> PNG
          </button>
          <button className="btn btn-ghost btn-sm" onClick={() => void save("svg")} title="Save as SVG (vector)">SVG</button>
        </span>
      </div>
      <div className="pane-scroll" ref={bodyRef}>
        {error && <Banner kind="err" title="Could not load the chromatograms">{error.message}</Banner>}
        {current && !nReps && (
          <Empty icon={<LineChart size={22} />} title="No replicates">
            <span>Add replicates to see this precursor's chromatograms.</span>
          </Empty>
        )}
        {figure && (
          <div style={{ height: figure.height }}>
            <Plot
              className="plot-fill plot-tiles"
              data={figure.data}
              layout={figure.layout}
              dark={dark}
              plotRef={plotRef}
              ariaLabel={`Chromatograms of ${title} in ${reps.length} replicates`}
              onPlotClick={(p) => {
                const i = p.xaxis === "x" ? 0 : Number(p.xaxis.slice(1)) - 1;
                const rep = reps[i];
                if (rep) select({ replicateId: rep.replicate_id });
              }}
            />
          </div>
        )}
      </div>
    </div>
  );
}

function buildFigure(
  reps: ReplicateTraces[],
  cols: number,
  group: IsomerGroup,
  moleculeId: string | null,
  selectedRep: string | null,
  results: PrecursorRow[] | null,
  charge: number,
  adduct: string,
  conditions: { id: string; name: string }[],
  dark: boolean,
): { data: Data[]; layout: Partial<Layout>; height: number } {
  const grid = tileGrid(reps.length, cols);
  const band = cssVar("--band");
  const edge = cssVar("--band-edge");
  const muted = cssVar("--text-muted");
  const text = cssVar("--text");
  const faint = cssVar("--text-faint");
  const primary = cssVar("--primary");
  const condName = Object.fromEntries(conditions.map((c) => [c.id, c.name]));
  // Areas of every isomer's peak at this charge state, by peak id.
  const areaByPeak: Record<string, number | null> = {};
  for (const r of results ?? [])
    if (r.peak_id && r.group_id === group.id && r.charge === charge && r.adduct === adduct) areaByPeak[r.peak_id] = r.total_area;
  const isomerName = (id: string | null) => {
    const m = group.molecules.find((x) => x.id === id);
    return m ? (group.molecules.length > 1 ? m.isomer_label || m.name : "peak") : "peak";
  };
  const isomerIndex = (id: string | null) => Math.max(0, group.molecules.findIndex((x) => x.id === id));

  const data: Data[] = [];
  const shapes: Partial<Shape>[] = [];
  const annotations: Partial<Annotations>[] = [];
  const layout: Record<string, unknown> = {};
  const seen = new Set<string>();
  const lastRowStart = (grid.rows - 1) * cols;
  // Like Skyline, zoom to the peaks (all tiles share the x axis); the whole run when there are none.
  const bounds = reps.flatMap((r) => r.peaks.flatMap((k) => [k.rt_start, k.rt_end]));
  let xRange: [number, number] | undefined;
  if (bounds.length) {
    const lo = Math.min(...bounds);
    const hi = Math.max(...bounds);
    const pad = Math.max((hi - lo) * 0.75, 0.15);
    xRange = [Math.max(0, lo - pad), hi + pad];
  }

  reps.forEach((rep, i) => {
    const s = axisSuffix(i);
    const tile = grid.tiles[i];
    const xa = `x${s}`;
    const ya = `y${s}`;
    layout[`xaxis${s}`] = {
      domain: tile.x, anchor: ya, ...(i ? { matches: "x" } : xRange ? { range: xRange } : {}),
      tickfont: { size: 10, color: muted }, nticks: 6,
      title: i >= lastRowStart ? { text: "RT (min)", font: { size: 11, color: muted }, standoff: 4 } : undefined,
    };
    // y fitted to what is in view, with room above the peaks for their labels.
    let yMax = 0;
    for (const t of rep.traces)
      t.rt.forEach((x, j) => {
        if ((!xRange || (x >= xRange[0] && x <= xRange[1])) && t.intensity[j] > yMax) yMax = t.intensity[j];
      });
    layout[`yaxis${s}`] = {
      domain: tile.y, anchor: xa, exponentformat: "SI", nticks: 4,
      ...(yMax > 0 ? { range: [0, yMax * 1.35] } : { rangemode: "tozero" }),
      tickfont: { size: 10, color: muted },
    };
    for (const t of rep.traces) {
      const color = seriesColor(t.slot, dark) ?? faint;
      data.push({
        type: "scatter", mode: "lines", x: t.rt, y: t.intensity, xaxis: xa, yaxis: ya,
        name: t.label || t.mz.toFixed(4), legendgroup: t.transition_id, showlegend: !seen.has(t.transition_id),
        line: { color, width: 1.5, dash: t.quantitative ? "solid" : "dot" },
        hovertemplate: `${t.label} · %{x:.2f} min · %{y:.3s}<extra>${rep.name}</extra>`,
      } as Data);
      seen.add(t.transition_id);
    }
    for (const k of rep.peaks) {
      const mine = !moleculeId || k.molecule_id === moleculeId || group.molecules.length === 1;
      const dash = WINDOW_DASH[isomerIndex(k.molecule_id) % WINDOW_DASH.length];
      shapes.push({ type: "rect", xref: xa as never, yref: `${ya} domain` as never, x0: k.rt_start, x1: k.rt_end, y0: 0, y1: 1,
                    fillcolor: band, line: { width: 0 }, layer: "below", opacity: mine ? 1 : 0.5 });
      for (const x of [k.rt_start, k.rt_end])
        shapes.push({ type: "line", xref: xa as never, yref: `${ya} domain` as never, x0: x, x1: x, y0: 0, y1: 1,
                      line: { color: edge, width: 1, dash }, opacity: mine ? 1 : 0.5 });
      const area = areaByPeak[k.id];
      const flags = [k.source === "manual" ? "manual" : null, k.excluded ? "excluded" : null].filter(Boolean).join(", ");
      // Isomers' labels on staggered lines, so neighbouring peaks' labels never overlap.
      annotations.push({
        x: (k.rt_start + k.rt_end) / 2, y: 1 - 0.14 * (isomerIndex(k.molecule_id) % 3), xref: xa as never, yref: `${ya} domain` as never, yanchor: "top", showarrow: false,
        text: `${isomerName(k.molecule_id)}${area != null ? ` ${fmtSI(area)}` : ""}${flags ? ` (${flags})` : ""}`,
        font: { size: 10, color: mine ? text : muted },
      });
    }
    const cond = rep.condition_id ? condName[rep.condition_id] : null;
    annotations.push({
      x: tile.x[0], y: tile.titleY, xref: "paper", yref: "paper", xanchor: "left", yanchor: "top", showarrow: false,
      text: `<b>${rep.name}</b>${cond ? ` · ${cond}` : ""}${rep.excluded ? " · excluded" : ""}`,
      font: { size: 11, color: text },
    });
    if (!rep.extracted)
      annotations.push({ x: 0.5, y: 0.5, xref: `${xa} domain` as never, yref: `${ya} domain` as never, showarrow: false,
                         text: "not extracted", font: { size: 11, color: muted } });
    if (rep.replicate_id === selectedRep)
      shapes.push({ type: "rect", xref: "paper", yref: "paper", x0: tile.x[0] - 0.006, x1: tile.x[1] + 0.006,
                    y0: Math.max(0, tile.y[0] - 26 / grid.height), y1: tile.titleY + 4 / grid.height,
                    line: { color: primary, width: 1.5 }, fillcolor: "rgba(0,0,0,0)" });
  });

  const height = grid.height + MARGIN.t + MARGIN.b;
  return {
    data,
    layout: {
      ...layout,
      margin: MARGIN,
      shapes,
      annotations,
      showlegend: true,
      legend: { orientation: "h", x: 0, y: 1, yanchor: "bottom", font: { size: 11 } },
      hovermode: "closest",
    } as Partial<Layout>,
    height,
  };
}
