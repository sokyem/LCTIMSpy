import type { Data, Layout } from "plotly.js";
import { BarChart3 } from "lucide-react";
import { useMemo, useState } from "react";

import { Plot } from "../components/Plot";
import { Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { summarize } from "../doc/stats";
import { cssVar, useDarkMode } from "../lib/theme";
import { fmtSI } from "../lib/tiles";
import { isomerColor, isomerName, SelectTarget, useFocus } from "./common";

export const COMPARE_METRICS = [
  { value: "total_area", label: "Area", bars: true, fmt: (v: number) => fmtSI(v) },
  { value: "normalized_area", label: "Normalized area", bars: true, fmt: (v: number) => fmtSI(v) },
  { value: "apex_rt", label: "RT (min)", bars: false, fmt: (v: number) => v.toFixed(3) },
  { value: "mean_im", label: "1/K0", bars: false, fmt: (v: number) => v.toFixed(4) },
  { value: "ccs", label: "CCS (Å²)", bars: false, fmt: (v: number) => v.toFixed(1) },
  { value: "fwhm", label: "FWHM (min)", bars: false, fmt: (v: number) => v.toFixed(3) },
  { value: "idotp", label: "idotp", bars: false, fmt: (v: number) => v.toFixed(3) },
] as const;
type Metric = (typeof COMPARE_METRICS)[number]["value"];

/**
 * One value per replicate for every isomer of the selected charge state (Skyline's
 * replicate comparison), with CV% per condition below.
 */
export function ReplicateComparisonPane() {
  const { project, shown, replicate } = useFocus();
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const dark = useDarkMode();
  const [metric, setMetric] = useState<Metric>("total_area");
  const def = COMPARE_METRICS.find((m) => m.value === metric)!;

  const rows = useMemo(
    () => (results ?? []).filter((r) => shown && r.group_id === shown.group.id && r.charge === shown.precursor.charge && r.adduct === shown.precursor.adduct),
    [results, shown],
  );

  const figure = useMemo(() => {
    if (!project || !shown || !rows.length) return null;
    const names = project.replicates.map((r) => r.name);
    const surface = cssVar("--surface");
    const data: Data[] = shown.group.molecules.map((m) => {
      const byRep = Object.fromEntries(rows.filter((r) => r.molecule_id === m.id).map((r) => [r.replicate_id, r]));
      const vals = project.replicates.map((r) => (byRep[r.id]?.[metric] as number | null | undefined) ?? null);
      const excluded = project.replicates.map((r) => !!byRep[r.id]?.excluded);
      const color = isomerColor(shown.group, m.id, dark);
      const common = {
        x: names, y: vals, name: isomerName(shown.group, m.id), customdata: project.replicates.map((r) => r.id),
        hovertemplate: `%{x}: %{y:.4~s}${excluded.some(Boolean) ? "%{text}" : ""}<extra>${isomerName(shown.group, m.id)}</extra>`,
        text: excluded.map((e) => (e ? " (excluded)" : "")),
      };
      return def.bars
        ? ({ type: "bar", ...common, textposition: "none",
             marker: { color, line: { color: surface, width: 2 }, opacity: excluded.map((e) => (e ? 0.35 : 1)),
                       pattern: { shape: excluded.map((e) => (e ? "/" : "")), fgcolor: surface } } } as unknown as Data)
        : ({ type: "scatter", mode: "markers", ...common,
             marker: { color, size: 9, line: { color: surface, width: 2 }, opacity: excluded.map((e) => (e ? 0.35 : 1)) } } as Data);
    });
    const sel = project.replicates.findIndex((r) => r.id === replicate?.id);
    const layout: Partial<Layout> = {
      margin: { l: 60, r: 8, t: 28, b: 64 },
      yaxis: { title: { text: def.label }, ...(def.bars ? { rangemode: "tozero" } : {}), exponentformat: "SI", fixedrange: true },
      xaxis: { tickangle: names.length > 8 ? -45 : 0, fixedrange: true },
      barmode: "group", bargap: 0.3, bargroupgap: 0.08,
      showlegend: shown.group.molecules.length > 1, hovermode: "closest",
      shapes: sel >= 0 ? [{ type: "rect", xref: "x", yref: "paper", x0: sel - 0.5, x1: sel + 0.5, y0: 0, y1: 1,
                            fillcolor: cssVar("--band"), line: { width: 0 }, layer: "below" }] : [],
    } as Partial<Layout>;
    return { data, layout };
  }, [project, shown, rows, metric, def, replicate?.id, dark]);

  const summary = useMemo(() => {
    if (!project || !shown) return [];
    const conds: { id: string | null; name: string }[] = project.conditions.map((c) => ({ id: c.id, name: c.name }));
    if (project.replicates.some((r) => !r.condition_id)) conds.push({ id: null, name: "No condition" });
    return summarize(rows, metric, conds, shown.group.molecules.map((m) => m.id)).filter((s) => s.n > 0);
  }, [project, shown, rows, metric]);

  if (!project || !shown) return <SelectTarget what="its replicate comparison" />;

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">{shown.group.label} · {shown.precursor.charge}+</strong>
        <span className="pane-spacer" />
        <select className="input input-sm" aria-label="Compare" value={metric} onChange={(e) => setMetric(e.target.value as Metric)}>
          {COMPARE_METRICS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
        </select>
      </div>
      <div className="pane-scroll">
        {!figure ? (
          <Empty icon={<BarChart3 size={22} />} title="No results yet">
            <span>Pick peaks to compare replicates.</span>
          </Empty>
        ) : (
          <>
            <div style={{ height: 240 }}>
              <Plot className="plot-fill plot-repcompare" data={figure.data} layout={figure.layout} dark={dark}
                    ariaLabel={`${def.label} of ${shown.group.label} ${shown.precursor.charge}+ in every replicate`}
                    onClick={(e) => {
                      const id = e.points?.[0]?.customdata;
                      if (typeof id === "string") select({ replicateId: id });
                    }} />
            </div>
            <table className="grid-table" aria-label="Replicate summary">
              <thead>
                <tr><th>Condition</th><th>Isomer</th><th className="num">n</th><th className="num">Mean</th><th className="num">SD</th><th className="num">CV%</th></tr>
              </thead>
              <tbody>
                {summary.map((s) => (
                  <tr key={`${s.condition}|${s.moleculeId}`}>
                    <td>{s.condition}</td>
                    <td>
                      <span className="row" style={{ gap: 6 }}>
                        <span className="swatch" style={{ background: isomerColor(shown.group, s.moleculeId, dark) }} aria-hidden />
                        {isomerName(shown.group, s.moleculeId)}
                      </span>
                    </td>
                    <td className="num">{s.n}</td>
                    <td className="num">{s.mean != null ? def.fmt(s.mean) : "–"}</td>
                    <td className="num">{s.sd != null ? def.fmt(s.sd) : "–"}</td>
                    <td className={`num ${s.cv != null && s.cv > 20 && def.bars ? "warn-text" : ""}`}>{s.cv != null ? s.cv.toFixed(1) : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        )}
      </div>
    </div>
  );
}
