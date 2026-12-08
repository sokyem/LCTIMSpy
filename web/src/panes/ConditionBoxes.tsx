import type { Data, Layout } from "plotly.js";
import { BoxSelect } from "lucide-react";
import { useMemo, useState } from "react";

import { Plot } from "../components/Plot";
import { Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { summarize } from "../doc/stats";
import type { Condition } from "../doc/types";
import { seriesColor } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { controlOf, GROUP_METRICS, type GroupMetric, isomerName, SelectTarget, useFocus, useGroupStats } from "./common";
import { COMPARE_METRICS } from "./ReplicateComparison";

type Metric = (typeof COMPARE_METRICS)[number]["value"];
const fp = (p: number | null | undefined) => (p == null || !Number.isFinite(p) ? "–" : p < 1e-4 ? p.toExponential(1) : p.toFixed(4));

/**
 * The selected target's values per condition: a box (median, quartiles) with every
 * included replicate as a point, one panel per isomer on a shared axis. Colour =
 * condition. Below: n, mean, CV% and the fold change and q against the control.
 */
export function ConditionBoxesPane() {
  const { project, shown } = useFocus();
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const dark = useDarkMode();
  const [metric, setMetric] = useState<Metric>("normalized_area");
  const def = COMPARE_METRICS.find((m) => m.value === metric)!;
  const control = controlOf(project, null);
  const tested = (GROUP_METRICS as string[]).includes(metric) ? (metric as GroupMetric) : null;
  const stats = useGroupStats(project && shown ? tested : null, control?.id ?? null);

  const rows = useMemo(
    () => (results ?? []).filter((r) => shown && r.group_id === shown.group.id && r.charge === shown.precursor.charge
      && r.adduct === shown.precursor.adduct && !r.excluded),
    [results, shown],
  );
  const conds = useMemo(() => {
    if (!project) return [];
    const list: (Pick<Condition, "name" | "slot"> & { id: string | null })[] = project.conditions.filter((c) => rows.some((r) => r.condition_id === c.id));
    if (rows.some((r) => !r.condition_id)) list.push({ id: null, name: "No condition", slot: null });
    return list;
  }, [project, rows]);
  const molecules = shown?.group.molecules ?? [];

  const figure = useMemo(() => {
    if (!project || !shown || !rows.length) return null;
    const surface = cssVar("--surface");
    const ink = cssVar("--text-faint");
    const k = molecules.length;
    const data: Data[] = [];
    molecules.forEach((m, i) => {
      const ax = i ? String(i + 1) : "";
      for (const c of conds) {
        const sub = rows.filter((r) => r.molecule_id === m.id && r.condition_id === c.id)
          .map((r) => ({ r, v: r[metric] as number | null }))
          .filter((x) => x.v != null && Number.isFinite(x.v) && (!def.bars || x.v > 0));
        const color = seriesColor(c.slot, dark) ?? ink;
        data.push({
          type: "box", name: c.name, legendgroup: c.id ?? "-", showlegend: i === 0,
          x: sub.map(() => c.name), y: sub.map((x) => x.v), xaxis: `x${ax}`, yaxis: `y${ax}`,
          boxpoints: "all", jitter: 0.45, pointpos: 0, whiskerwidth: 0.4,
          customdata: sub.map((x) => x.r.replicate_id), text: sub.map((x) => x.r.replicate),
          hovertemplate: `%{text}: %{y:.4~s}<extra>${isomerName(shown.group, m.id)} · ${c.name}</extra>`,
          marker: { color, size: 8, line: { color: surface, width: 1.5 } },
          line: { color, width: 1.5 }, fillcolor: "rgba(0,0,0,0)",
        } as unknown as Data);
      }
    });
    const layout: Partial<Layout> = {
      margin: { l: 60, r: 8, t: k > 1 ? 26 : 8, b: 40 },
      grid: { rows: 1, columns: k, pattern: "independent", xgap: 0.08 },
      showlegend: conds.length > 1, legend: { orientation: "h", y: -0.12, yanchor: "top", x: 0 },
      hovermode: "closest", boxmode: "overlay",
      annotations: k > 1
        ? molecules.map((m, i) => ({
            text: isomerName(shown.group, m.id), xref: `x${i ? i + 1 : ""} domain`, yref: "paper", x: 0.5, y: 1,
            yanchor: "bottom", showarrow: false, font: { size: 11, color: cssVar("--text-muted") },
          }))
        : [],
    } as Partial<Layout>;
    molecules.forEach((_, i) => {
      const ax = i ? String(i + 1) : "";
      (layout as Record<string, unknown>)[`xaxis${ax}`] = { fixedrange: true, showticklabels: false };
      (layout as Record<string, unknown>)[`yaxis${ax}`] = {
        fixedrange: true, ...(def.bars ? { type: "log", exponentformat: "SI" } : {}),
        ...(i ? { matches: "y", showticklabels: false } : { title: { text: def.label } }),
      };
    });
    return { data, layout };
  }, [project, shown, rows, conds, molecules, metric, def, dark]);

  const summary = useMemo(
    () => (shown ? summarize(rows, metric, conds.map((c) => ({ id: c.id, name: c.name })), molecules.map((m) => m.id)).filter((s) => s.n > 0) : []),
    [rows, metric, conds, molecules, shown],
  );
  const vsControl = useMemo(() => {
    const out = new Map<string, { fc: number | null; q: number | null }>();
    for (const r of stats.data?.rows ?? []) {
      if (shown && r.group_id === shown.group.id && r.charge === shown.precursor.charge)
        out.set(`${r.condition}|${r.molecule_id}`, { fc: r.log2_fc, q: r.q_value });
    }
    return out;
  }, [stats.data, shown]);

  if (!project || !shown) return <SelectTarget what="its values per condition" />;

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">{shown.group.label} · {shown.precursor.charge}+</strong>
        <span className="pane-spacer" />
        <select className="input input-sm" aria-label="Value" value={metric} onChange={(e) => setMetric(e.target.value as Metric)}>
          {COMPARE_METRICS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
        </select>
      </div>
      <div className="pane-scroll">
        {!figure ? (
          <Empty icon={<BoxSelect size={22} />} title="No results yet">
            <span>Pick peaks to compare conditions.</span>
          </Empty>
        ) : (
          <>
            <div style={{ height: 260 }}>
              <Plot className="plot-fill plot-boxes" data={figure.data} layout={figure.layout} dark={dark}
                    ariaLabel={`${def.label} of ${shown.group.label} ${shown.precursor.charge}+ per condition`}
                    onClick={(e) => {
                      const id = e.points?.[0]?.customdata;
                      if (typeof id === "string") select({ replicateId: id });
                    }} />
            </div>
            <table className="grid-table" aria-label="Condition statistics">
              <thead>
                <tr>
                  {molecules.length > 1 && <th>Isomer</th>}
                  <th>Condition</th><th className="num">n</th><th className="num">Mean</th><th className="num">CV%</th>
                  {tested && <th className="num" title={`log2 fold change against ${control?.name ?? "the control"}`}>log2 FC</th>}
                  {tested && <th className="num" title="Benjamini-Hochberg adjusted Welch p">q</th>}
                </tr>
              </thead>
              <tbody>
                {summary.map((s) => {
                  const fc = vsControl.get(`${s.condition}|${s.moleculeId}`);
                  return (
                    <tr key={`${s.moleculeId}|${s.condition}`}>
                      {molecules.length > 1 && <td>{isomerName(shown.group, s.moleculeId)}</td>}
                      <td>{s.condition}{s.condition === control?.name && <span className="faint"> (control)</span>}</td>
                      <td className="num">{s.n}</td>
                      <td className="num">{s.mean != null ? def.fmt(s.mean) : "–"}</td>
                      <td className={`num ${s.cv != null && s.cv > 20 && def.bars ? "warn-text" : ""}`}>{s.cv != null ? s.cv.toFixed(1) : "–"}</td>
                      {tested && <td className="num">{fc?.fc != null ? `${fc.fc >= 0 ? "+" : ""}${fc.fc.toFixed(2)}` : "–"}</td>}
                      {tested && <td className="num">{fp(fc?.q)}</td>}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  );
}
