import type { Data, Layout, Shape } from "plotly.js";
import { Download, Loader2, MoveHorizontal, X } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { download } from "../../api/client";
import { Plot } from "../../components/Plot";
import { Banner, Empty, Segmented } from "../../components/ui";
import { fmtMobility } from "../../lib/format";
import { seriesColor, WINDOW_DASH, windowName } from "../../lib/palette";
import { breakGaps, normalize } from "../../lib/relayout";
import { cssVar } from "../../lib/theme";
import { sameKey, stackedDomains, yId, yKey } from "../../lib/workspace";
import { useStore } from "../../store";
import { Panel } from "./Panel";
import type { Workspace } from "./useWorkspace";

const ROW_PX = 140;
const r4 = (x: number) => Math.round(x * 1e4) / 1e4;

export function MobilogramPanel({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { samples, tgs, mob, diff, slotOf, labelOf } = ws;
  const windows = useStore((s) => s.windows);
  const display = useStore((s) => s.display);
  const query = useStore((s) => s.query);
  const stats = useStore((s) => s.stats);
  const excluded = useStore((s) => s.excluded);
  const { setDisplay, setQuery, notify } = useStore.getState();
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [picking, setPicking] = useState(false);

  // Rows: one per sample (check each replicate), or one per target (the isomer
  // view: every replicate's W1 and W2 curves of a fragment overlaid).
  const byTarget = display.mobFacet === "targets";
  const rowLabels = byTarget ? tgs.map((t) => labelOf(t.mz)) : samples.map((d) => d.name);
  const n = Math.max(1, rowLabels.length);
  const domains = useMemo(() => stackedDomains(n, n > 1 ? 0.06 / Math.max(1, n / 3) : 0), [n]);
  const rowOf = (id: string, mz: number) =>
    byTarget ? tgs.findIndex((t) => Math.abs(t.mz - mz) < 1e-6) : samples.findIndex((d) => d.id === id);
  const nameOf = (id: string) => samples.find((d) => d.id === id)?.name ?? id;
  const usePeak = stats.metric === "peak_mobility_difference";

  // A measurement is "out" if the user excluded it or an automatic check did.
  const isOut = (id: string, mz: number) =>
    excluded.some((k) => sameKey(k, { dataset_id: id, target_mz: mz })) ||
    (diff?.excluded ?? []).some((r) => r.sample_id === id && Math.abs(r.target_mz - mz) < 1e-6);

  const { data, xr } = useMemo(() => {
    const out: Data[] = [];
    let lo = Infinity;
    let hi = -Infinity;
    const tops = new Map<string, number>();
    const legendShown = new Set<string>();
    const series = [...(mob.data?.series ?? [])].sort(
      (a, b) => Number(isOut(a.dataset_id, a.target_mz)) - Number(isOut(b.dataset_id, b.target_mz)),
    );
    for (const s of series) {
      const row = rowOf(s.dataset_id, s.target_mz);
      if (row < 0) continue;
      const y = display.normMob ? normalize(s.y) : s.y;
      // Default x extent: where there is signal (>= 1% of this curve's maximum),
      // not every non-empty bin, so narrow peaks are not squashed.
      const peak = Math.max(...s.y, 0);
      s.x.forEach((v, j) => {
        if (s.y[j] < 0.01 * peak) return;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      });
      const group = `${s.target_mz}|${s.window}`;
      tops.set(`${s.dataset_id}|${s.target_mz}|${s.window}`, Math.max(...y, 0));
      const name = `${labelOf(s.target_mz)} · ${windowName(s.window)}`;
      const out_ = isOut(s.dataset_id, s.target_mz);
      out.push({
        type: "scatter",
        mode: "lines",
        ...breakGaps(s.x, y),
        connectgaps: false,
        xaxis: "x",
        yaxis: yId(row),
        name,
        legendgroup: group,
        legendrank: 1000 + tgs.findIndex((t) => Math.abs(t.mz - s.target_mz) < 1e-6) * 10 + s.window,
        // Included curves come first, so the legend swatch is never a dimmed one.
        showlegend: !legendShown.has(group) && !!legendShown.add(group),
        opacity: out_ ? 0.28 : 1,
        line: { color: seriesColor(slotOf(s.target_mz), dark) ?? undefined, width: 1.8, dash: WINDOW_DASH[s.window % WINDOW_DASH.length] },
        hovertemplate: `${nameOf(s.dataset_id)} · ${name}${out_ ? " (excluded)" : ""}<br>1/K0 %{x:.4f}<br>%{y:.3~g}<extra></extra>`,
      });
    }
    // The value the statistics use, drawn on its own curve: a vertical tick per
    // (sample, target, window) at the mean (or peak) 1/K0.
    for (const r of diff?.per_window ?? []) {
      const row = rowOf(r.sample_id, r.target_mz);
      const x = usePeak ? r.peak_mobility : r.avg_mobility;
      if (row < 0 || x == null) continue;
      const top = tops.get(`${r.sample_id}|${r.target_mz}|${r.window}`) ?? 1;
      out.push({
        type: "scatter",
        mode: "lines+markers",
        x: [x, x],
        y: [0, top * 1.06],
        xaxis: "x",
        yaxis: yId(row),
        showlegend: false,
        hoverinfo: "text",
        hovertext: `${r.sample_name} · ${labelOf(r.target_mz)} · ${windowName(r.window)}<br>${usePeak ? "peak" : "mean"} 1/K0 ${fmtMobility(x)}${r.included ? "" : " (not used)"}`,
        opacity: r.included ? 0.9 : 0.3,
        line: { color: seriesColor(slotOf(r.target_mz), dark) ?? undefined, width: 1, dash: "dot" },
        marker: { size: [0, 7], symbol: "triangle-down", color: seriesColor(slotOf(r.target_mz), dark) ?? undefined },
      } as Data);
    }
    const rng = query.mobility_range;
    if (Number.isFinite(lo) && rng) {
      lo = Math.min(lo, rng[0]);
      hi = Math.max(hi, rng[1]);
    }
    const pad = (hi - lo) * 0.08 || 0.01;
    return { data: out, xr: Number.isFinite(lo) ? [lo - pad, hi + pad] : null };
  }, [mob.data, diff, display.normMob, dark, tgs, samples, excluded, usePeak, query.mobility_range, byTarget]);

  const layout = useMemo<Partial<Layout>>(() => {
    const shade = dark ? "rgba(11,18,32,0.72)" : "rgba(248,250,252,0.78)";
    const edge = cssVar("--accent");
    const rng = query.mobility_range;
    const shapes: Partial<Shape>[] = [];
    if (rng && xr) {
      // Far past the axis on purpose: the shade must cover whatever the user zooms out to.
      const span = xr[1] - xr[0];
      const [a, b] = [xr[0] - 10 * span, xr[1] + 10 * span];
      shapes.push(
        { type: "rect", xref: "x", yref: "paper", x0: a, x1: rng[0], y0: 0, y1: 1, fillcolor: shade, line: { width: 0 }, layer: "above" },
        { type: "rect", xref: "x", yref: "paper", x0: rng[1], x1: b, y0: 0, y1: 1, fillcolor: shade, line: { width: 0 }, layer: "above" },
        { type: "line", xref: "x", yref: "paper", x0: rng[0], x1: rng[0], y0: 0, y1: 1, line: { color: edge, width: 1.5 } },
        { type: "line", xref: "x", yref: "paper", x0: rng[1], x1: rng[1], y0: 0, y1: 1, line: { color: edge, width: 1.5 } },
      );
    }
    const text = cssVar("--text");
    const l: Record<string, unknown> = {
      dragmode: picking ? "select" : "zoom",
      selectdirection: "h",
      selections: [],
      shapes,
      hovermode: "closest",
      showlegend: true,
      margin: { t: 8, b: 40, l: 64, r: 12 },
      xaxis: { title: { text: "Mobility 1/K0 (V·s/cm²)" }, anchor: yId(n - 1), range: xr ?? undefined, autorange: xr ? false : true },
      annotations: rowLabels.map((text_, row) => ({
        xref: "paper", yref: `${yId(row)} domain`, x: 1, y: 1, xanchor: "right", yanchor: "top",
        showarrow: false, text: text_, font: { color: text, size: 11 },
        bgcolor: dark ? "rgba(17,26,46,0.85)" : "rgba(255,255,255,0.85)",
      })),
      uirevision: `mob|${display.mobFacet}`,
    };
    domains.forEach((dom, row) => {
      l[yKey(row)] = {
        domain: dom, anchor: "x", rangemode: "tozero", nticks: 4, exponentformat: "SI",
        title: row === Math.floor((n - 1) / 2) ? { text: display.normMob ? "Normalized" : "Intensity" } : undefined,
      };
    });
    return l as Partial<Layout>;
  }, [rowLabels.join("|"), domains, query.mobility_range, xr, picking, display.normMob, display.mobFacet, dark]);

  const onSelected = (e: unknown) => {
    if (!picking) return;
    const x = (e as { range?: { x?: unknown[] } } | null)?.range?.x;
    if (!Array.isArray(x) || x.length !== 2) return;
    const [a, b] = [Number(x[0]), Number(x[1])].sort((p, q) => p - q);
    if (!(b > a)) return;
    setQuery({ mobility_range: [r4(a), r4(b)] });
    setPicking(false);
  };

  const rng = query.mobility_range;
  const exportReq = {
    dataset_ids: samples.map((d) => d.id), targets: ws.apiTargets, windows, query,
    rt_offsets: Object.fromEntries(samples.map((d) => [d.id, ws.offsetOf(d.id)])),
  };

  return (
    <Panel
      id="ws-mob"
      title="Mobilograms"
      sub={
        <>
          {byTarget ? "One row per target, every sample overlaid" : "One row per sample"} · line style = window · ▼ = {usePeak ? "peak" : "mean"} 1/K0 used in the statistics
          {rng && <> · range {fmtMobility(rng[0])}–{fmtMobility(rng[1])}</>}
        </>
      }
      plotRef={plotRef}
      exportName="mobilograms"
      actions={
        <>
          {mob.loading && <Loader2 size={14} className="spin faint" aria-label="Loading" />}
          <Segmented label="Mobilogram rows" value={display.mobFacet} onChange={(v) => setDisplay({ mobFacet: v })}
                     options={[{ value: "samples", label: "By sample" }, { value: "targets", label: "By isomer" }]} />
          <label className="check">
            <input type="checkbox" checked={display.normMob} onChange={(e) => setDisplay({ normMob: e.target.checked })} />
            Normalize
          </label>
          <button
            className="btn btn-sm"
            aria-pressed={picking}
            onClick={() => setPicking(!picking)}
            title="Drag across the mobilograms to limit the 1/K0 range used for mean and peak mobility"
          >
            <MoveHorizontal size={13} aria-hidden /> {picking ? "Drag to set range…" : "Limit 1/K0 range"}
          </button>
          {rng && (
            <button className="btn btn-ghost btn-sm" onClick={() => setQuery({ mobility_range: null })} title="Use every mobility bin again">
              <X size={13} aria-hidden /> Clear range
            </button>
          )}
          <button
            className="btn btn-ghost btn-sm"
            disabled={!windows.length}
            onClick={() => void download("mobilograms", "csv", exportReq).catch((e) => notify("err", String(e)))}
          >
            <Download size={13} aria-hidden /> CSV
          </button>
        </>
      }
    >
      {mob.error && <Banner kind="err" title="Could not load mobilograms">{mob.error.message}</Banner>}
      {!windows.length ? (
        <Empty icon={<MoveHorizontal size={28} aria-hidden />} title="No RT windows yet">
          Drag across a chromatogram, or use Detect peaks.
        </Empty>
      ) : (
        <div className="ws-plot-wrap" style={{ height: Math.max(260, 70 + n * ROW_PX) }}>
          <Plot
            className="plot-fill"
            dark={dark}
            data={data}
            layout={layout}
            onSelected={onSelected}
            plotRef={plotRef}
            ariaLabel={`Mobilograms for ${samples.length} samples in ${windows.length} windows, one row per ${byTarget ? "target" : "sample"}`}
          />
        </div>
      )}
    </Panel>
  );
}
