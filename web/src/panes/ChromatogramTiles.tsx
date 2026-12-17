import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { Ban, ChevronLeft, ChevronRight, Copy, ImageDown, LineChart, MousePointerSquareDashed, Split, Trash2 } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { api } from "../api/client";
import { Plot, savePlotImage } from "../components/Plot";
import { Banner, Empty, Segmented } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { levelTransitions, type Ms2Window, windowLabel } from "../doc/fragments";
import { applyToAllOps, findPeak, keysAcross, setBoundsOps, setOps } from "../doc/peaks";
import { displayPrecursor, precursorLabel } from "../doc/tree";
import type { IsomerGroup, Peak, PrecursorRow, Project } from "../doc/types";
import { useDocUi } from "../doc/ui";
import { seriesColor, WINDOW_DASH } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { axisSuffix, fmtSI, tileColumns, tileGrid } from "../lib/tiles";
import { useElementSize } from "../lib/useElementSize";
import { useFetch } from "../lib/useFetch";
import { isMove, shapeEdits } from "../lib/workspace";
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
  /** MS2 level: the isolation window the traces were read in, or why there is none. */
  window?: Ms2Window;
  note?: string;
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

/** What each editable shape of the figure is: shape index -> peak. */
interface ShapeRef {
  peakId: string;
  key: string;
  x: [number, number];
}

/**
 * Skyline-style small multiples: the selected precursor's traces in every
 * replicate, with each isomer's peak as a band whose edges can be dragged.
 */
export function ChromatogramTilesPane() {
  const project = useDoc((s) => s.project);
  const rev = useDoc((s) => s.status.rev);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const selection = useDoc((s) => s.selection);
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const edit = useDoc((s) => s.edit);
  const notify = useStore((s) => s.notify);
  const dark = useDarkMode();

  const [imBox, setImBox] = useState(false);
  const [levelPick, setLevelPick] = useState<"ms1" | "ms2">("ms1");
  const setDialog = useDocUi((s) => s.setDialog);
  const [tool, setTool] = useState<"zoom" | "peak">("zoom");
  const [pageSize, setPageSize] = useState<(typeof PAGE_SIZES)[number]>("12");
  const [page, setPage] = useState(0);
  // Bumped when a drag changed nothing in the document, so Plotly redraws the band where it was.
  const [nonce, setNonce] = useState(0);
  const bodyRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLDivElement | null>(null);
  const { width } = useElementSize(bodyRef);

  const shown = useMemo(() => (project ? displayPrecursor(project, selection.nodeId) : null), [project, selection.nodeId]);
  const pid = shown?.precursor.id ?? null;
  // MS2 fragments (diaPASEF / prm-PASEF) are drawn apart from MS1: other frames, another scale.
  const hasMs2 = !!shown && levelTransitions(shown.precursor, "ms2").length > 0;
  const level = hasMs2 ? levelPick : "ms1";
  const { data, error, loading } = useFetch<QuantTraces & { level?: string }>(
    pid ? `${pid}|${rev}|${resultsVersion}|${imBox}|${level}` : null,
    (signal) => api.post<QuantTraces>(`/quant/${pid}/chromatograms`, { max_points: 400, im_box: imBox, level }, signal),
    60,
  );
  const current = data && data.precursor_id === pid && (data.level ?? "ms1") === level ? data : null;
  const peptides = !!shown && shown.group.molecules.some((m) => m.kind === "peptide");

  // The isomer a new peak is for: the selected molecule, else the group's first.
  const isomers = shown?.group.molecules ?? [];
  const [isomerPick, setIsomerPick] = useState<string | null>(null);
  const isomerId = shown?.molecule?.id ?? (isomers.some((m) => m.id === isomerPick) ? isomerPick : isomers[0]?.id ?? null);

  const size = Number(pageSize);
  const nReps = current?.replicates.length ?? 0;
  const pages = Math.max(1, Math.ceil(nReps / size));
  const pageNow = Math.min(page, pages - 1);
  // Peaks come from the document (not the fetched copy), so an edit shows at once.
  const reps = useMemo(
    () => (current?.replicates.slice(pageNow * size, (pageNow + 1) * size) ?? []).map((r) => ({ ...r, peaks: project?.peaksets[r.key] ?? [] })),
    [current, pageNow, size, project],
  );
  const cols = tileColumns(width || 900, reps.length || 1);

  const figure = useMemo(() => {
    if (!project || !shown || !reps.length) return null;
    return buildFigure(reps, cols, shown.group, shown.molecule?.id ?? null, selection.replicateId, selection.peakId, results,
                       shown.precursor.charge, shown.precursor.adduct, project.conditions, dark, level);
  }, [project, shown, reps, cols, selection.replicateId, selection.peakId, results, dark, level]);

  const layout = useMemo(
    () =>
      figure && ({
        ...figure.layout,
        dragmode: tool === "peak" ? "select" : "zoom",
        selectdirection: "h",
        selections: [],
        editrevision: `${rev}|${nonce}|${pageNow}`,
      } as Partial<Layout>),
    [figure, tool, rev, nonce, pageNow],
  );

  const selectedPeak = useMemo(() => {
    const hit = project ? findPeak(project, selection.peakId) : null;
    return hit && reps.some((r) => r.key === hit.key) ? hit : null;
  }, [project, selection.peakId, reps]);

  if (!project) return null;
  if (!shown)
    return (
      <div className="pane">
        <Empty icon={<LineChart size={22} />} title="Select a target">
          <span>Choose a molecule or precursor in the Targets pane to see its chromatograms.</span>
        </Empty>
      </div>
    );

  const title = `${shown.molecule?.name ?? shown.group.label} · ${precursorLabel(shown.precursor)}${level === "ms2" ? " · MS2" : ""}`;
  const exportName = `chromatograms_${(shown.molecule?.name ?? shown.group.label).replace(/[^\w.-]+/g, "_")}_${shown.precursor.charge}`;
  const save = (fmt: "png" | "svg") =>
    savePlotImage(plotRef.current, exportName, fmt).catch((e) => notify("err", `Could not save the image: ${e}`));
  const tileOf = (axis: string) => reps[axis === "x" ? 0 : Number(axis.replace(/^x/, "")) - 1];
  const isomerName = (id: string | null) => {
    const m = isomers.find((x) => x.id === id);
    return m ? m.isomer_label || m.name : "peak";
  };

  // ---- gestures ------------------------------------------------------------------------------
  const onRelayout = (payload: Record<string, unknown>) => {
    if (!figure) return;
    const ops = [];
    for (const [i, after] of shapeEdits(payload, figure.refs.map((r) => r.x))) {
      const ref = figure.refs[i];
      const peak = ref && project.peaksets[ref.key]?.find((k) => k.id === ref.peakId);
      if (!peak) continue;
      // A drag of the whole band keeps its width exactly; an edge drag moves one bound.
      const moved = isMove(ref.x, after) ? after[0] - ref.x[0] : null;
      ops.push(...setOps(peak, moved != null ? { rt_start: peak.rt_start + moved, rt_end: peak.rt_end + moved }
                                             : { rt_start: after[0], rt_end: after[1] }));
      select({ peakId: peak.id, replicateId: reps.find((r) => r.key === ref.key)?.replicate_id ?? null });
    }
    if (ops.length) void edit(ops, "Move peak");
    else if (Object.keys(payload).some((k) => k.startsWith("shapes"))) setNonce((n) => n + 1);
  };

  const onSelected = (e: unknown) => {
    const range = (e as { range?: Record<string, unknown> } | null)?.range;
    const xk = range && Object.keys(range).find((k) => /^x\d*$/.test(k));
    const x = xk ? range[xk] : null;
    if (tool !== "peak" || !xk || !Array.isArray(x) || x.length !== 2) return;
    const rep = tileOf(xk);
    if (!rep) return;
    const ops = setBoundsOps(project, rep.key, isomerId, [Number(x[0]), Number(x[1])]);
    select({ replicateId: rep.replicate_id });
    if (ops.length) void edit(ops, `Set ${isomerName(isomerId)} peak`);
  };

  const onPlotClick = (p: { x: number; xaxis: string }) => {
    const rep = tileOf(p.xaxis);
    if (!rep) return;
    // The peak under the pointer: the shown isomer's first, then any.
    const under = rep.peaks.filter((k) => p.x >= k.rt_start && p.x <= k.rt_end);
    const hit = under.find((k) => k.molecule_id === shown.molecule?.id) ?? under[0] ?? null;
    select({ replicateId: rep.replicate_id, peakId: hit?.id ?? null });
  };

  const peakActions = selectedPeak && (() => {
    const { peak, key } = selectedPeak;
    const rep = reps.find((r) => r.key === key);
    const prefix = key.split("|").slice(0, 2).join("|");
    return (
      <div className="pane-bar pane-bar-sub" role="toolbar" aria-label="Selected peak">
        <span>
          <strong>{isomerName(peak.molecule_id)}</strong> in {rep?.name} · {peak.rt_start.toFixed(3)}–{peak.rt_end.toFixed(3)} min
          {peak.im_start != null && peak.im_end != null && <> · 1/K0 {peak.im_start.toFixed(3)}–{peak.im_end.toFixed(3)}</>}
          <span className="faint"> · {peak.source}{peak.excluded ? " · excluded" : ""}</span>
        </span>
        <span className="pane-spacer" />
        <button className="btn btn-ghost btn-sm" onClick={() => void edit(setOps(peak, { excluded: !peak.excluded }), peak.excluded ? "Include peak" : "Exclude peak")}
                title="Leave this peak out of the statistics (it is still integrated)">
          <Ban size={13} aria-hidden /> {peak.excluded ? "Include" : "Exclude"}
        </button>
        <button className="btn btn-ghost btn-sm" title="Give this isomer the same bounds (and 1/K0 box) in every replicate"
                onClick={() => {
                  const ops = applyToAllOps(project, peak, keysAcross(project, prefix));
                  if (ops.length) void edit(ops, "Apply peak to all replicates");
                }}>
          <Copy size={13} aria-hidden /> Apply to all
        </button>
        <button className="btn btn-ghost btn-sm" onClick={() => void edit([{ op: "remove", id: peak.id }], "Remove peak").then((ok) => ok && select({ peakId: null }))}
                title="Remove this peak (Delete)">
          <Trash2 size={13} aria-hidden /> Remove
        </button>
      </div>
    );
  })();

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title" title={title}>{title}</strong>
        {loading && <span className="faint">Loading…</span>}
        <span className="pane-spacer" />
        {hasMs2 && (
          <Segmented label="Transitions shown" value={level} onChange={setLevelPick}
                     options={[{ value: "ms1", label: "MS1" }, { value: "ms2", label: "MS2" }]} />
        )}
        {peptides && (
          <button className="btn btn-ghost btn-sm" onClick={() => setDialog("fragments")}
                  title="Add fragment-ion transitions (MS2 windows or CID-TIMS) to this target">
            <Split size={13} aria-hidden /> Fragments…
          </button>
        )}
        <Segmented label="Dragging on a tile" value={tool} onChange={setTool}
                   options={[{ value: "zoom", label: "Zoom" }, { value: "peak", label: "Set peak" }]} />
        {tool === "peak" && isomers.length > 1 && !shown.molecule && (
          <select className="input input-sm" aria-label="Set the peak of" value={isomerId ?? ""} onChange={(e) => setIsomerPick(e.target.value)}>
            {isomers.map((m) => <option key={m.id} value={m.id}>{m.isomer_label || m.name}</option>)}
          </select>
        )}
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
      {peakActions}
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
              layout={layout ?? undefined}
              config={tool === "peak" ? NO_SHAPE_EDITS : SHAPE_EDITS}
              dark={dark}
              plotRef={plotRef}
              ariaLabel={`Chromatograms of ${title} in ${reps.length} replicates`}
              onPlotClick={onPlotClick}
              onRelayout={onRelayout}
              onSelected={onSelected}
            />
          </div>
        )}
      </div>
      <div className="plot-hint">
        <MousePointerSquareDashed size={14} aria-hidden />
        {tool === "peak"
          ? `Drag across a tile to set the ${isomerName(isomerId)} peak in that replicate.`
          : "Drag a peak's edge to move that bound, or the band to move both. Click a peak to select it; Delete removes it. Drag elsewhere to zoom."}
      </div>
    </div>
  );
}

const SHAPE_EDITS = { edits: { shapePosition: true } };
const NO_SHAPE_EDITS = { edits: { shapePosition: false } };

function buildFigure(
  reps: ReplicateTraces[],
  cols: number,
  group: IsomerGroup,
  moleculeId: string | null,
  selectedRep: string | null,
  selectedPeak: string | null,
  results: PrecursorRow[] | null,
  charge: number,
  adduct: string,
  conditions: Project["conditions"],
  dark: boolean,
  level: "ms1" | "ms2" = "ms1",
): { data: Data[]; layout: Partial<Layout>; height: number; refs: ShapeRef[] } {
  const grid = tileGrid(reps.length, cols);
  const band = cssVar("--band");
  const edge = cssVar("--band-edge");
  const muted = cssVar("--text-muted");
  const text = cssVar("--text");
  const faint = cssVar("--text-faint");
  const primary = cssVar("--primary");
  const primarySoft = cssVar("--primary-soft");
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
  const refs: ShapeRef[] = [];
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
      domain: tile.y, anchor: xa, exponentformat: "SI", nticks: 4, fixedrange: true,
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
      const sel = k.id === selectedPeak;
      // One editable band per peak: isomers differ by edge dash and label, never colour.
      shapes.push({
        type: "rect", xref: xa as never, yref: `${ya} domain` as never, x0: k.rt_start, x1: k.rt_end, y0: 0, y1: 1,
        fillcolor: band, layer: "below", opacity: mine || sel ? 1 : 0.55,
        line: { color: sel ? primary : edge, width: sel ? 2 : 1, dash: WINDOW_DASH[isomerIndex(k.molecule_id) % WINDOW_DASH.length] },
      });
      refs.push({ peakId: k.id, key: rep.key, x: [k.rt_start, k.rt_end] });
      // The precursor's area is the MS1 one: not shown over its MS2 fragments.
      const area = level === "ms1" ? areaByPeak[k.id] : undefined;
      const flags = [k.source === "manual" ? "manual" : null, k.excluded ? "excluded" : null].filter(Boolean).join(", ");
      // Isomers' labels on staggered lines, so neighbouring peaks' labels never overlap.
      annotations.push({
        x: (k.rt_start + k.rt_end) / 2, y: 1 - 0.14 * (isomerIndex(k.molecule_id) % 3), xref: xa as never, yref: `${ya} domain` as never, yanchor: "top", showarrow: false,
        text: `${isomerName(k.molecule_id)}${area != null ? ` ${fmtSI(area)}` : ""}${flags ? ` (${flags})` : ""}`,
        font: { size: 10, color: mine || sel ? text : muted },
      });
    }
    const cond = rep.condition_id ? condName[rep.condition_id] : null;
    const isSel = rep.replicate_id === selectedRep;
    // The selected replicate's title is highlighted (a frame shape would be draggable).
    annotations.push({
      x: tile.x[0], y: tile.titleY, xref: "paper", yref: "paper", xanchor: "left", yanchor: "top", showarrow: false,
      text: `<b>${rep.name}</b>${cond ? ` · ${cond}` : ""}${rep.excluded ? " · excluded" : ""}${rep.window ? ` · ${windowLabel(rep.window)}` : ""}`,
      font: { size: 11, color: text },
      ...(isSel ? { bgcolor: primarySoft, bordercolor: primary, borderwidth: 1, borderpad: 2 } : {}),
    });
    if (!rep.extracted)
      annotations.push({ x: 0.5, y: 0.5, xref: `${xa} domain` as never, yref: `${ya} domain` as never, showarrow: false,
                         text: "not extracted", font: { size: 11, color: muted } });
    else if (rep.note)
      annotations.push({ x: 0.5, y: 0.5, xref: `${xa} domain` as never, yref: `${ya} domain` as never, showarrow: false,
                         text: rep.note, font: { size: 11, color: muted } });
  });

  const height = grid.height + MARGIN.t + MARGIN.b;
  return {
    data,
    refs,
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
