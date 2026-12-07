import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { Download, MousePointerClick, RotateCcw } from "lucide-react";
import { useMemo, useRef } from "react";

import { download } from "../../api/client";
import { Plot } from "../../components/Plot";
import { Empty } from "../../components/ui";
import { stars } from "../../lib/format";
import { seriesColor, windowName } from "../../lib/palette";
import { cssVar } from "../../lib/theme";
import { jitter, quartiles, sameKey } from "../../lib/workspace";
import { useStore } from "../../store";
import { Panel } from "./Panel";
import type { Workspace } from "./useWorkspace";

export const METRIC_LABEL = {
  mobility_difference: "Δ mean 1/K0",
  peak_mobility_difference: "Δ peak 1/K0",
} as const;

export interface Point {
  dataset_id: string;
  sample: string;
  target_mz: number;
  value: number;
  manual: boolean;
}

/** One value per (sample, target) for the W1-W2 pair, including hand-excluded ones. */
export function usePoints(ws: Workspace): Point[] {
  const excluded = useStore((s) => s.excluded);
  const metric = useStore((s) => s.stats.metric);
  return useMemo(() => {
    const out: Point[] = [];
    for (const r of ws.diff?.differences ?? []) {
      if (r.window_a !== 0 || r.window_b !== 1) continue;
      const v = r[metric];
      if (v != null) out.push({ dataset_id: r.sample_id, sample: r.sample_name, target_mz: r.target_mz, value: v, manual: false });
    }
    // Hand-excluded measurements are gone from the differences; rebuild their
    // values from the per-window rows so they stay on the plot, hollow.
    const pw = ws.diff?.per_window ?? [];
    for (const k of excluded) {
      const rows = pw.filter((r) => sameKey({ dataset_id: r.sample_id, target_mz: r.target_mz }, k));
      const a = rows.find((r) => r.window === 0);
      const b = rows.find((r) => r.window === 1);
      if (!a || !b) continue;
      const v = metric === "mobility_difference"
        ? a.avg_mobility != null && b.avg_mobility != null ? Math.abs(b.avg_mobility - a.avg_mobility) : null
        : Math.abs(b.peak_mobility - a.peak_mobility);
      if (v != null) out.push({ dataset_id: a.sample_id, sample: a.sample_name, target_mz: a.target_mz, value: v, manual: true });
    }
    return out;
  }, [ws.diff, excluded, metric]);
}

export function DifferencePanel({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { tgs, compare, slotOf, labelOf, diffReq } = ws;
  const metric = useStore((s) => s.stats.metric);
  const stats = useStore((s) => s.stats);
  const excluded = useStore((s) => s.excluded);
  const windows = useStore((s) => s.windows);
  const { toggleExcluded, clearExcluded, notify } = useStore.getState();
  const plotRef = useRef<HTMLDivElement | null>(null);
  const points = usePoints(ws);

  const order = tgs.map((t) => t.mz).filter((mz) => points.some((p) => Math.abs(p.target_mz - mz) < 1e-6));
  const idx = (mz: number) => order.findIndex((o) => Math.abs(o - mz) < 1e-6);

  const { data, layout } = useMemo(() => {
    const ring = cssVar("--surface");
    const faint = cssVar("--text-faint");
    const data: Data[] = [];
    for (const mz of order) {
      const i = idx(mz);
      const color = seriesColor(slotOf(mz), dark) ?? undefined;
      const mine = points.filter((p) => Math.abs(p.target_mz - mz) < 1e-6);
      const used = mine.filter((p) => !p.manual);
      const q = quartiles(used.map((p) => p.value));
      if (q) {
        // Box over the included points only, drawn as shapes-free scatter so it never steals clicks.
        const w = 0.22;
        data.push({
          type: "scatter", mode: "lines", hoverinfo: "skip", showlegend: false,
          x: [i - w, i + w, i + w, i - w, i - w, null, i - w, i + w, null, i, i, null, i, i],
          y: [q.q1, q.q1, q.q3, q.q3, q.q1, null, q.median, q.median, null, q.lo, q.q1, null, q.q3, q.hi],
          line: { color, width: 1.5 },
        } as Data);
      }
      for (const manual of [false, true]) {
        const ps = mine.filter((p) => p.manual === manual);
        if (!ps.length) continue;
        data.push({
          type: "scatter",
          mode: "markers",
          name: manual ? `${labelOf(mz)} (excluded)` : labelOf(mz),
          legendgroup: String(mz),
          showlegend: !manual,
          x: ps.map((p) => i + 0.16 * jitter(`${p.dataset_id}|${mz}`)),
          y: ps.map((p) => p.value),
          customdata: ps.map((p) => [p.dataset_id, p.target_mz]) as never,
          text: ps.map((p) => p.sample),
          marker: manual
            ? { size: 10, symbol: "x-thin-open", color: faint, line: { width: 2, color: faint } }
            : { size: 10, color, line: { width: 2, color: ring } },
          hovertemplate: `%{text}<br>${METRIC_LABEL[metric]} %{y:.5f}<br>${manual ? "excluded · click to restore" : "click to exclude"}<extra>${labelOf(mz)}</extra>`,
        } as Data);
      }
    }

    // Brackets for significant pairs (included points only).
    const values = points.filter((p) => !p.manual).map((p) => p.value);
    const shapes: Partial<Shape>[] = [];
    const annotations: Partial<Annotations>[] = [];
    if (compare && values.length) {
      const top = Math.max(...values);
      const span = top - Math.min(...values) || Math.abs(top) || 1;
      const ink = cssVar("--text-muted");
      compare.pairs.filter((p) => p.reject).forEach((p, level) => {
        const a = idx(p.group_a);
        const b = idx(p.group_b);
        if (a < 0 || b < 0) return;
        const y = top + span * (0.12 + 0.12 * level);
        shapes.push({ type: "path", xref: "x", yref: "y", path: `M ${a},${y - span * 0.03} L ${a},${y} L ${b},${y} L ${b},${y - span * 0.03}`, line: { width: 1, color: ink } });
        annotations.push({ x: (a + b) / 2, y, xref: "x", yref: "y", text: stars(p.adjusted_p_value), showarrow: false, yanchor: "bottom", font: { size: 12, color: cssVar("--text") } });
      });
    }
    const layout: Partial<Layout> = {
      xaxis: { tickvals: order.map((_, i) => i), ticktext: order.map(labelOf), range: [-0.6, order.length - 0.4], zeroline: false, title: { text: "Target" } },
      yaxis: { title: { text: METRIC_LABEL[metric] }, tickformat: ".4f" },
      shapes: shapes as Layout["shapes"],
      annotations,
      hovermode: "closest",
      showlegend: order.length > 1,
      margin: { t: 8, b: 44, l: 70, r: 8 },
    };
    return { data, layout };
  }, [points, compare, dark, tgs, metric]);

  const nManual = excluded.filter((k) => ws.samples.some((d) => d.id === k.dataset_id)).length;
  const err = (e: unknown) => notify("err", String(e));

  return (
    <Panel
      id="ws-diff"
      title={`${METRIC_LABEL[metric]} by target`}
      sub={<>{windowName(0)} vs {windowName(1)} · one point per sample{windows.length > 2 ? ` · tests use ${windowName(0)}–${windowName(1)} only` : ""}</>}
      plotRef={plotRef}
      exportName="mobility-difference"
      actions={
        <>
          {nManual > 0 && (
            <button className="btn btn-ghost btn-sm" onClick={clearExcluded} title="Put every hand-excluded measurement back">
              <RotateCcw size={13} aria-hidden /> Restore {nManual}
            </button>
          )}
          <button className="btn btn-ghost btn-sm" disabled={!diffReq} onClick={() => void download("mobility-difference", "csv", diffReq).catch(err)}>
            <Download size={13} aria-hidden /> Differences CSV
          </button>
          {compare && (
            <>
              <button className="btn btn-ghost btn-sm" onClick={() => void download("compare", "csv", diffReq).catch(err)}>
                <Download size={13} aria-hidden /> Stats CSV
              </button>
              <button className="btn btn-ghost btn-sm" onClick={() => void download("compare", "html", diffReq).catch(err)}>
                <Download size={13} aria-hidden /> Figure HTML
              </button>
            </>
          )}
        </>
      }
    >
      {!points.length ? (
        <Empty icon={<MousePointerClick size={28} aria-hidden />} title="No differences yet">
          {windows.length < 2 ? "Set at least two RT windows." : "No target passed the checks in both windows. See the measurements table."}
        </Empty>
      ) : (
        <>
          <div className="ws-plot-wrap" style={{ height: 340 }}>
            <Plot
              className="plot-fill plot-box"
              dark={dark}
              data={data}
              layout={layout}
              plotRef={plotRef}
              onClick={(e) => {
                const cd = e.points?.[0]?.customdata as [string, number] | undefined;
                if (cd) toggleExcluded({ dataset_id: cd[0], target_mz: cd[1] });
              }}
              ariaLabel={`${METRIC_LABEL[metric]} per sample for ${order.length} targets`}
            />
          </div>
          <div className="plot-hint">
            <MousePointerClick size={14} aria-hidden />
            Click a point to leave that sample out of the statistics (✕); click again to restore it.
            {!ws.withStats && ` Statistics need at least ${stats.min_samples} samples.`}
          </div>
        </>
      )}
    </Panel>
  );
}

