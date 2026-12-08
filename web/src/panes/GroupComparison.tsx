import type { Data, Layout } from "plotly.js";
import { Download, Sigma } from "lucide-react";
import { useMemo, useState } from "react";

import { ApiError, downloadPost } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner, Empty, Segmented } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { type Change, classify, type Cutoffs, DEFAULT_CUTOFFS, type GroupRow, volcanoY } from "../doc/stats";
import { seriesColor } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { useStore } from "../store";
import { controlOf, type GroupMetric, NormalizationSelect, useFocus, useGroupStats, usedConditions } from "./common";

const METRICS: { value: GroupMetric; label: string }[] = [
  { value: "normalized_area", label: "Normalized area" },
  { value: "total_area", label: "Area" },
];
const FC_CUTOFFS = [{ v: 0.585, label: "1.5×" }, { v: 1, label: "2×" }, { v: 2, label: "4×" }];
const ALPHAS = [0.01, 0.05, 0.1];
/** Significant points named on the plot (the rest by hover): a few, never every point. */
const MAX_LABELS = 6;

const fp = (p: number | null) => (p == null || !Number.isFinite(p) ? "–" : p < 1e-4 ? p.toExponential(1) : p.toFixed(4));
const ff = (v: number | null) => (v == null || !Number.isFinite(v) ? "–" : `${v >= 0 ? "+" : ""}${v.toFixed(2)}`);
const target = (r: GroupRow) => `${r.molecule} ${r.charge}+`;
const ARROW: Record<Change, string> = { up: "▲ up", down: "▼ down", ns: "–" };

/**
 * Volcano plot of every precursor: log2 fold change of each condition against the
 * control, by −log10 of the (BH-adjusted) Welch p. Colour = condition, grey = not
 * significant; the selected target is ringed. Clicking a point or row selects it.
 */
export function GroupComparisonPane() {
  const { project, shown } = useFocus();
  const reveal = useDoc((s) => s.reveal);
  const notify = useStore((s) => s.notify);
  const dark = useDarkMode();
  const [metric, setMetric] = useState<GroupMetric>("normalized_area");
  const [chosen, setChosen] = useState<string | null>(null);
  const [cut, setCut] = useState<Cutoffs>(DEFAULT_CUTOFFS);
  const control = controlOf(project, chosen);
  const used = usedConditions(project);
  const { data, error } = useGroupStats(project ? metric : null, control?.id ?? null);

  const rows = useMemo(() => (data?.rows ?? []).filter((r) => r.log2_fc != null && volcanoY(r, cut.useQ) != null), [data, cut.useQ]);
  const sorted = useMemo(
    () => [...(data?.rows ?? [])].sort((a, b) => (a.p_value ?? 2) - (b.p_value ?? 2)),
    [data],
  );
  const counts = useMemo(() => {
    const n = { up: 0, down: 0 };
    for (const r of rows) {
      const c = classify(r, cut);
      if (c !== "ns") n[c]++;
    }
    return n;
  }, [rows, cut]);

  const figure = useMemo(() => {
    if (!project || !rows.length) return null;
    const ink = cssVar("--text-faint");
    const surface = cssVar("--surface");
    const point = (rs: GroupRow[]) => ({
      x: rs.map((r) => r.log2_fc), y: rs.map((r) => volcanoY(r, cut.useQ)),
      customdata: rs.map((r) => r.precursor_id),
      text: rs.map((r) => `${target(r)}<br>${r.condition} vs ${r.control}<br>p ${fp(r.p_value)} · q ${fp(r.q_value)}`),
      hovertemplate: "%{text}<br>log2 FC %{x:+.2f}<extra></extra>",
    });
    const ns = rows.filter((r) => classify(r, cut) === "ns");
    const data: Data[] = [{
      type: "scatter", mode: "markers", name: "Not significant", ...point(ns),
      marker: { color: ink, size: 7, opacity: 0.55, line: { color: surface, width: 1 } },
    } as Data];
    for (const c of project.conditions) {
      if (c.id === control?.id) continue;
      const sig = rows.filter((r) => r.condition_id === c.id && classify(r, cut) !== "ns");
      if (!sig.length && !rows.some((r) => r.condition_id === c.id)) continue;
      data.push({
        type: "scatter", mode: "markers", name: `${c.name} vs ${control?.name}`, ...point(sig),
        marker: { color: seriesColor(c.slot, dark) ?? ink, size: 9, line: { color: surface, width: 2 } },
      } as Data);
    }
    const mine = rows.filter((r) => shown && r.group_id === shown.group.id && (!shown.molecule || r.molecule_id === shown.molecule.id)
      && r.charge === shown.precursor.charge);
    if (mine.length)
      data.push({
        type: "scatter", mode: "markers", name: "Selected", showlegend: false, hoverinfo: "skip", ...point(mine),
        marker: { color: "rgba(0,0,0,0)", size: 16, line: { color: cssVar("--primary"), width: 2 } },
      } as Data);

    const top = rows.filter((r) => classify(r, cut) !== "ns")
      .sort((a, b) => (volcanoY(b, cut.useQ) ?? 0) - (volcanoY(a, cut.useQ) ?? 0)).slice(0, MAX_LABELS);
    const xmax = Math.max(cut.log2fc * 1.6, ...rows.map((r) => Math.abs(r.log2_fc ?? 0))) * 1.12;
    const ymax = Math.max(-Math.log10(cut.alpha) * 1.3, ...rows.map((r) => volcanoY(r, cut.useQ) ?? 0)) * 1.1;
    const line = { color: ink, width: 1, dash: "dash" };
    const layout: Partial<Layout> = {
      margin: { l: 56, r: 12, t: 12, b: 44 },
      xaxis: { title: { text: `log2 fold change (vs ${control?.name ?? "control"})` }, range: [-xmax, xmax], zeroline: false },
      yaxis: { title: { text: cut.useQ ? "−log10 q" : "−log10 p" }, range: [-0.04 * ymax, ymax], zeroline: false },
      hovermode: "closest", showlegend: true, legend: { orientation: "h", y: 1.02, yanchor: "bottom", x: 0 },
      shapes: [
        { type: "line", xref: "x", yref: "paper", x0: -cut.log2fc, x1: -cut.log2fc, y0: 0, y1: 1, line, layer: "below" },
        { type: "line", xref: "x", yref: "paper", x0: cut.log2fc, x1: cut.log2fc, y0: 0, y1: 1, line, layer: "below" },
        { type: "line", xref: "paper", yref: "y", x0: 0, x1: 1, y0: -Math.log10(cut.alpha), y1: -Math.log10(cut.alpha), line, layer: "below" },
      ],
      annotations: top.map((r) => ({
        // Anchored toward the centre so a name at the edge stays inside the plot.
        x: r.log2_fc, y: volcanoY(r, cut.useQ), text: target(r), showarrow: false, yshift: 11,
        xanchor: (r.log2_fc ?? 0) > 0 ? "right" : "left", xshift: (r.log2_fc ?? 0) > 0 ? 6 : -6,
        font: { size: 10, color: cssVar("--text-muted") },
      })),
    } as Partial<Layout>;
    return { data, layout };
  }, [project, rows, cut, control, shown, dark]);

  if (!project) return null;
  if (used.length < 2)
    return (
      <div className="pane">
        <Empty icon={<Sigma size={22} />} title="Needs two conditions">
          <span>Put replicates in at least two conditions (Replicates › Design) to compare them.</span>
        </Empty>
      </div>
    );

  const exportCsv = () =>
    downloadPost("/results/export", { table: "groups", format: "csv", metric, control_id: control?.id ?? null }, "group_comparison.csv")
      .catch((e) => notify("err", e instanceof ApiError ? e.message : String(e)));

  return (
    <div className="pane">
      <div className="pane-bar">
        <select className="input input-sm" aria-label="Quantity" value={metric} onChange={(e) => setMetric(e.target.value as GroupMetric)}>
          {METRICS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
        </select>
        <label className="row" style={{ gap: 6 }}>
          <span className="faint">vs</span>
          <select className="input input-sm" aria-label="Control" value={control?.id ?? ""} onChange={(e) => setChosen(e.target.value)}>
            {project.conditions.map((c) => <option key={c.id} value={c.id}>{c.name}{c.is_control ? " (control)" : ""}</option>)}
          </select>
        </label>
        {metric === "normalized_area" && <NormalizationSelect />}
      </div>
      <div className="pane-bar pane-bar-sub">
        <Segmented label="Significance from" value={cut.useQ ? "q" : "p"} onChange={(v) => setCut({ ...cut, useQ: v === "q" })}
                   options={[{ value: "q", label: "q (BH)" }, { value: "p", label: "p" }]} />
        <label className="row" style={{ gap: 6 }}>
          <span className="faint">{cut.useQ ? "q" : "p"} &lt;</span>
          <select className="input input-sm" aria-label="Significance cutoff" value={cut.alpha} onChange={(e) => setCut({ ...cut, alpha: Number(e.target.value) })}>
            {ALPHAS.map((a) => <option key={a} value={a}>{a}</option>)}
          </select>
        </label>
        <label className="row" style={{ gap: 6 }}>
          <span className="faint">fold ≥</span>
          <select className="input input-sm" aria-label="Fold change cutoff" value={cut.log2fc} onChange={(e) => setCut({ ...cut, log2fc: Number(e.target.value) })}>
            {FC_CUTOFFS.map((f) => <option key={f.v} value={f.v}>{f.label}</option>)}
          </select>
        </label>
        <span className="pane-spacer" />
        <span className="faint pane-count" aria-live="polite">{counts.up} up · {counts.down} down</span>
        <button className="btn btn-ghost btn-sm" onClick={() => void exportCsv()} disabled={!sorted.length}>
          <Download size={14} aria-hidden /> CSV
        </button>
      </div>
      <div className="pane-scroll">
        {error && <Banner kind="err" title="Could not compare the conditions">{error.message}</Banner>}
        {data && !rows.length ? (
          <Empty icon={<Sigma size={22} />} title="No results to compare">
            <span>Pick peaks so every condition has at least two replicates with an area.</span>
          </Empty>
        ) : figure ? (
          <>
            <div style={{ height: 300 }}>
              <Plot className="plot-fill plot-volcano" data={figure.data} layout={figure.layout} dark={dark}
                    ariaLabel={`Volcano plot: ${rows.length} comparisons, ${counts.up} up and ${counts.down} down`}
                    onClick={(e) => {
                      const id = e.points?.[0]?.customdata;
                      if (typeof id === "string") reveal(id);
                    }} />
            </div>
            <table className="grid-table" aria-label="Group comparison">
              <thead>
                <tr>
                  <th>Target</th><th>Condition</th><th className="num">n</th>
                  <th className="num" title="log2 of the condition's mean over the control's (geometric means)">log2 FC</th>
                  <th className="num" title="Welch t-test on log2 values">p</th>
                  <th className="num" title="Benjamini-Hochberg adjusted p over every comparison">q</th>
                  <th className="num" title="One-way ANOVA over all conditions (3 or more)">ANOVA p</th>
                  <th>Change</th>
                </tr>
              </thead>
              <tbody>
                {sorted.map((r) => {
                  const ch = classify(r, cut);
                  const sel = shown?.group.id === r.group_id && shown.precursor.charge === r.charge && (!shown.molecule || shown.molecule.id === r.molecule_id);
                  return (
                    <tr key={`${r.precursor_id}|${r.condition_id}`} className={sel ? "sel" : ""} onClick={() => reveal(r.precursor_id)}>
                      <td>{target(r)}</td>
                      <td>{r.condition}</td>
                      <td className="num">{r.n_condition}/{r.n_control}</td>
                      <td className="num">{ff(r.log2_fc)}</td>
                      <td className="num">{fp(r.p_value)}</td>
                      <td className="num">{fp(r.q_value)}</td>
                      <td className="num">{fp(r.anova_p)}</td>
                      <td>{ARROW[ch]}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </>
        ) : null}
      </div>
    </div>
  );
}
