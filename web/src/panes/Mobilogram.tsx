import type { Data, Layout, Shape } from "plotly.js";
import { Eraser, MousePointerSquareDashed } from "lucide-react";
import { useMemo, useState } from "react";

import { api } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner, Segmented } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { peakOf, setOps } from "../doc/peaks";
import type { Op } from "../doc/types";
import { WINDOW_DASH } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { shapeEdits } from "../lib/workspace";
import { isomerColor, isomerIndex, isomerName, SelectReplicate, SelectTarget, useFocus } from "./common";

interface Series {
  replicate_id: string;
  peak_id: string;
  molecule_id: string | null;
  im_box: [number, number] | null;
  mobility: number[];
  intensity: number[];
}

/**
 * The summed mobilogram inside each isomer's RT bounds in the selected
 * replicate, with its 1/K0 box: drag the box's edges, or draw a new one.
 */
export function MobilogramPane() {
  const { project, shown, replicate, key, peaks, isomerId, selectedPeakId } = useFocus();
  const rev = useDoc((s) => s.status.rev);
  const edit = useDoc((s) => s.edit);
  const select = useDoc((s) => s.select);
  const dark = useDarkMode();
  const [tool, setTool] = useState<"zoom" | "box">("zoom");
  const [norm, setNorm] = useState(false);
  const [nonce, setNonce] = useState(0);

  const pid = shown?.precursor.id ?? null;
  const rid = replicate?.id ?? null;
  // Refetched when RT bounds change (the revision), not on results.
  const { data, error, loading } = useFetch<{ precursor_id: string; series: Series[] }>(
    pid && rid ? `${pid}|${rid}|${rev}` : null,
    (signal) => api.post(`/quant/${pid}/mobilograms`, { replicate_ids: [rid] }, signal),
    80,
  );
  const series = useMemo(
    () => (data && data.precursor_id === pid ? data.series.filter((s) => s.replicate_id === rid) : []),
    [data, pid, rid],
  );
  const boxed = useMemo(() => peaks.filter((k) => k.im_start != null && k.im_end != null), [peaks]);
  const boxXs = useMemo(() => boxed.map((k) => [k.im_start!, k.im_end!] as [number, number]), [boxed]);

  const figure = useMemo(() => {
    if (!shown || !series.length) return null;
    const band = cssVar("--band");
    const edge = cssVar("--band-edge");
    const primary = cssVar("--primary");
    // Isomers with the same RT bounds share one mobilogram: draw it once, in neutral ink.
    const groups = new Map<string, Series[]>();
    for (const x of series) {
      const k = peaks.find((p) => p.id === x.peak_id);
      const id = k ? `${k.rt_start}|${k.rt_end}` : x.peak_id;
      groups.set(id, [...(groups.get(id) ?? []), x]);
    }
    const data: Data[] = [...groups.values()].map((same) => {
      const s = same[0];
      const top = Math.max(1e-12, ...s.intensity);
      const name = same.map((x) => isomerName(shown.group, x.molecule_id)).join(" + ");
      const shared = same.length > 1;
      return {
        type: "scatter", mode: "lines", x: s.mobility, y: norm ? s.intensity.map((v) => v / top) : s.intensity,
        name: shared ? `${name} (same RT bounds)` : name,
        line: { color: shared ? cssVar("--text-muted") : isomerColor(shown.group, s.molecule_id, dark),
                width: same.some((x) => x.peak_id === selectedPeakId) ? 2.5 : 1.8 },
        hovertemplate: `1/K0 %{x:.4f} · %{y:.3s}<extra>${name}</extra>`,
      } as Data;
    });
    const shapes: Partial<Shape>[] = boxed.map((k) => ({
      type: "rect", xref: "x", yref: "y domain" as never, x0: k.im_start!, x1: k.im_end!, y0: 0, y1: 1,
      fillcolor: band, layer: "below",
      line: { color: k.id === selectedPeakId ? primary : edge, width: k.id === selectedPeakId ? 2 : 1,
              dash: WINDOW_DASH[isomerIndex(shown.group, k.molecule_id) % WINDOW_DASH.length] },
      label: { text: `${isomerName(shown.group, k.molecule_id)} box`, textposition: "top left", font: { size: 10, color: cssVar("--text") } },
    }));
    const layout: Partial<Layout> = {
      margin: { l: 56, r: 8, t: 24, b: 40 },
      xaxis: { title: { text: "1/K0 (V·s/cm²)" } },
      yaxis: { title: { text: norm ? "Normalized intensity" : "Intensity" }, rangemode: "tozero", fixedrange: true },
      shapes, showlegend: true, hovermode: "x unified",
      dragmode: tool === "box" ? "select" : "zoom", selectdirection: "h", selections: [],
      uirevision: `${pid}|${rid}`, editrevision: `${rev}|${nonce}`,
    } as Partial<Layout>;
    return { data, layout };
  }, [shown, series, peaks, boxed, selectedPeakId, dark, norm, tool, pid, rid, rev, nonce]);

  if (!project || !shown) return <SelectTarget what="its mobilograms" />;
  const peakFor = key ? peakOf(project, key, isomerId) : null;

  const onRelayout = (payload: Record<string, unknown>) => {
    const ops: Op[] = [];
    for (const [i, [a, b]] of shapeEdits(payload, boxXs)) {
      const k = boxed[i];
      if (k) ops.push(...setOps(k, { im_start: a, im_end: b }));
    }
    if (ops.length) void edit(ops, "Move 1/K0 box");
    else if (Object.keys(payload).some((k) => k.startsWith("shapes"))) setNonce((n) => n + 1);
  };

  const onSelected = (e: unknown) => {
    const x = (e as { range?: { x?: number[] } } | null)?.range?.x;
    if (tool !== "box" || !x || x.length !== 2 || !peakFor) return;
    const ops = setOps(peakFor, { im_start: Math.min(...x), im_end: Math.max(...x) });
    select({ peakId: peakFor.id });
    if (ops.length) void edit(ops, `Set ${isomerName(shown.group, isomerId)} 1/K0 box`);
  };

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">{replicate?.name ?? "–"}</strong>
        {loading && <span className="faint">Loading…</span>}
        <span className="pane-spacer" />
        <Segmented label="Dragging on the mobilogram" value={tool} onChange={setTool}
                   options={[{ value: "zoom", label: "Zoom" }, { value: "box", label: `Set ${isomerName(shown.group, isomerId)} box` }]} />
        <label className="check"><input type="checkbox" checked={norm} onChange={(e) => setNorm(e.target.checked)} /> Normalize</label>
        <button className="btn btn-ghost btn-sm" disabled={!peakFor || peakFor.im_start == null}
                onClick={() => peakFor && void edit(setOps(peakFor, { im_start: null, im_end: null }), "Clear 1/K0 box")}>
          <Eraser size={13} aria-hidden /> Clear box
        </button>
      </div>
      <div className="pane-scroll">
        {!replicate && <SelectReplicate what="its mobilograms" />}
        {error && <Banner kind="err" title="Could not load the mobilograms">{error.message}</Banner>}
        {replicate && data && !series.length && !loading && (
          <p className="faint pad">No peaks in {replicate.name} yet: pick or set one in the chromatograms.</p>
        )}
        {figure && (
          <Plot className="plot-fill plot-mobilogram" data={figure.data} layout={figure.layout} dark={dark}
                config={tool === "box" ? NO_SHAPE_EDITS : SHAPE_EDITS}
                ariaLabel={`Mobilograms of ${shown.molecule?.name ?? shown.group.label} in ${replicate?.name}`}
                onRelayout={onRelayout} onSelected={onSelected} />
        )}
      </div>
      <div className="plot-hint">
        <MousePointerSquareDashed size={14} aria-hidden />
        {tool === "box"
          ? !peakFor
            ? `${isomerName(shown.group, isomerId)} has no peak in this replicate yet.`
            : `Drag across the mobilogram to set the ${isomerName(shown.group, isomerId)} 1/K0 box.`
          : "Each line sums the isomer's signal inside its RT bounds. Drag a box's edges to change its 1/K0 range."}
      </div>
    </div>
  );
}

const SHAPE_EDITS = { edits: { shapePosition: true } };
const NO_SHAPE_EDITS = { edits: { shapePosition: false } };
