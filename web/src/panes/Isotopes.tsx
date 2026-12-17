import type { Data, Layout } from "plotly.js";
import { useMemo } from "react";

import { api } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { seriesColor } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { isomerName, SelectReplicate, SelectTarget, useFocus } from "./common";

interface IsotopesOut {
  precursor_id: string;
  labels: string[];
  expected: number[];
  replicates: {
    replicate_id: string;
    peak_id: string;
    idotp: number | null;
    observed: { isotope: number; transition_id: string; area: number | null }[];
  }[];
}

const fraction = (v: (number | null)[]) => {
  const s = v.reduce<number>((a, b) => a + (b ?? 0), 0);
  return v.map((x) => (s > 0 && x != null ? x / s : null));
};

/**
 * The isotope envelope: measured areas of M, M+1, ... in the selected replicate
 * against the pattern expected from the formula, and the idotp of every replicate.
 */
export function IsotopesPane() {
  const { project, shown, replicate } = useFocus();
  const rev = useDoc((s) => s.status.rev);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const select = useDoc((s) => s.select);
  const dark = useDarkMode();

  const pid = shown?.precursor.id ?? null;
  const { data, error } = useFetch<IsotopesOut>(
    pid ? `${pid}|${rev}|${resultsVersion}` : null,
    (signal) => api.post(`/quant/${pid}/isotopes`, {}, signal),
    80,
  );
  const iso = data && data.precursor_id === pid ? data : null;
  const mine = iso?.replicates.find((r) => r.replicate_id === replicate?.id) ?? null;

  const figure = useMemo(() => {
    if (!iso || !shown || !mine) return null;
    const slotOf = Object.fromEntries(shown.precursor.transitions.map((t) => [t.id, t.slot]));
    const observed = fraction(mine.observed.map((o) => o.area));
    const expected = fraction(iso.expected);
    const ink = cssVar("--text");
    const data: Data[] = [
      {
        type: "bar", x: iso.labels, y: observed, name: "Measured",
        marker: { color: mine.observed.map((o) => seriesColor(slotOf[o.transition_id], dark) ?? cssVar("--text-faint")),
                  line: { color: cssVar("--surface"), width: 2 } },
        hovertemplate: "%{x}: %{y:.1%} measured<extra></extra>",
      } as Data,
      {
        type: "scatter", mode: "markers", x: iso.labels, y: expected, name: "Expected",
        marker: { symbol: "line-ew-open", size: 34, line: { width: 2.5, color: ink }, color: ink },
        hovertemplate: "%{x}: %{y:.1%} expected<extra></extra>",
      } as Data,
    ];
    const layout: Partial<Layout> = {
      margin: { l: 52, r: 8, t: 24, b: 32 },
      yaxis: { title: { text: "Fraction of envelope" }, tickformat: ".0%", rangemode: "tozero", fixedrange: true },
      xaxis: { fixedrange: true },
      bargap: 0.35, showlegend: true,
    };
    return { data, layout };
  }, [iso, shown, mine, dark]);

  if (!project || !shown) return <SelectTarget what="its isotope envelope" />;
  const names = Object.fromEntries(project.replicates.map((r) => [r.id, r.name]));

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">
          {isomerName(shown.group, shown.molecule?.id ?? null)} · {replicate?.name ?? "–"}
        </strong>
        <span className="pane-spacer" />
        {mine && (
          <span className="pane-count" title="Isotope dot product: 1 means the measured envelope matches the expected one">
            idotp <strong>{mine.idotp != null ? mine.idotp.toFixed(3) : "–"}</strong>
          </span>
        )}
      </div>
      <div className="pane-scroll">
        {error && <Banner kind="err" title="Could not load the isotopes">{error.message}</Banner>}
        {!replicate && <SelectReplicate what="its isotope envelope" />}
        {replicate && iso && !mine && <p className="faint pad">No integrated peak in {replicate.name} yet.</p>}
        {figure && (
          <div style={{ height: 220 }}>
            <Plot className="plot-fill plot-isotopes" data={figure.data} layout={figure.layout} dark={dark}
                  ariaLabel={`Measured and expected isotope envelope of ${shown.molecule?.name ?? shown.group.label} in ${replicate?.name}`} />
          </div>
        )}
        {iso && iso.replicates.length > 0 && (
          <table className="grid-table" aria-label="idotp per replicate">
            <thead>
              <tr><th>Replicate</th>{iso.labels.map((l) => <th key={l} className="num">{l}</th>)}<th className="num">idotp</th></tr>
            </thead>
            <tbody>
              {iso.replicates.map((r) => {
                const f = fraction(r.observed.map((o) => o.area));
                return (
                  <tr key={r.peak_id} className={r.replicate_id === replicate?.id ? "sel" : ""} onClick={() => select({ replicateId: r.replicate_id })}>
                    <td>{names[r.replicate_id]}</td>
                    {f.map((v, i) => <td key={i} className="num">{v != null ? `${(100 * v).toFixed(1)}%` : "–"}</td>)}
                    <td className={`num ${r.idotp != null && r.idotp < 0.9 ? "warn-text" : ""}`}>{r.idotp != null ? r.idotp.toFixed(3) : "–"}</td>
                  </tr>
                );
              })}
              <tr className="row-ref">
                <td className="faint">Expected</td>
                {fraction(iso.expected).map((v, i) => <td key={i} className="num faint">{v != null ? `${(100 * v).toFixed(1)}%` : "–"}</td>)}
                <td />
              </tr>
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
