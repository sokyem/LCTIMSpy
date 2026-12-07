import { AlertTriangle, CheckCircle2, MinusCircle } from "lucide-react";

import type { PairRow, PerWindowRow } from "../../api/client";
import { fmtMobility, fmtP, stars } from "../../lib/format";
import { seriesColor, windowName } from "../../lib/palette";
import { sameKey } from "../../lib/workspace";
import { useStore } from "../../store";
import { METRIC_LABEL } from "./DifferencePanel";
import { Panel } from "./Panel";
import type { Workspace } from "./useWorkspace";

interface Row {
  dataset_id: string;
  sample: string;
  target_mz: number;
  byWindow: Map<number, PerWindowRow>;
  manual: boolean;
  reason: string | null;
}

export function MeasurementsTable({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { samples, tgs, diff, slotOf, labelOf, focus } = ws;
  const windows = useStore((s) => s.windows);
  const excluded = useStore((s) => s.excluded);
  const metric = useStore((s) => s.stats.metric);
  const { toggleExcluded, setActiveSample } = useStore.getState();

  const rows: Row[] = [];
  for (const d of samples) {
    for (const t of tgs) {
      const key = { dataset_id: d.id, target_mz: t.mz };
      const near = (mz: number) => Math.abs(mz - t.mz) < 1e-6;
      const byWindow = new Map((diff?.per_window ?? []).filter((r) => r.sample_id === d.id && near(r.target_mz)).map((r) => [r.window, r]));
      const manual = excluded.some((k) => sameKey(k, key));
      const auto = (diff?.excluded ?? []).find((r) => r.sample_id === d.id && near(r.target_mz) && r.reason !== "excluded manually");
      rows.push({ dataset_id: d.id, sample: d.name, target_mz: t.mz, byWindow, manual, reason: auto?.reason ?? null });
    }
  }

  const delta = (r: Row) => {
    const a = r.byWindow.get(0);
    const b = r.byWindow.get(1);
    if (!a || !b) return null;
    if (metric === "mobility_difference") return a.avg_mobility != null && b.avg_mobility != null ? Math.abs(b.avg_mobility - a.avg_mobility) : null;
    return Math.abs(b.peak_mobility - a.peak_mobility);
  };

  return (
    <Panel
      id="ws-table"
      title="Measurements"
      sub="One row per sample and target · untick to leave a measurement out of the statistics · click a row to focus its sample"
    >
      <div className="table-wrap" style={{ maxHeight: 420, margin: "-16px" }}>
        <table className="data">
          <thead>
            <tr>
              <th style={{ width: 56 }}>Use</th>
              <th>Sample</th>
              <th>Target</th>
              {windows.map((_, i) => (
                <th key={i} className="r" title="Mean 1/K0 (peak 1/K0 below)">{windowName(i)} 1/K0</th>
              ))}
              <th className="r">{METRIC_LABEL[metric]}</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const c = seriesColor(slotOf(r.target_mz), dark);
              const d = delta(r);
              return (
                <tr
                  key={`${r.dataset_id}|${r.target_mz}`}
                  aria-selected={r.dataset_id === focus?.id}
                  onClick={() => setActiveSample(r.dataset_id)}
                  style={{ cursor: "pointer", opacity: r.manual || r.reason ? 0.62 : 1 }}
                >
                  <td onClick={(e) => e.stopPropagation()}>
                    <input
                      type="checkbox"
                      checked={!r.manual}
                      disabled={!!r.reason && !r.manual}
                      onChange={() => toggleExcluded({ dataset_id: r.dataset_id, target_mz: r.target_mz })}
                      aria-label={`Use ${r.sample} ${labelOf(r.target_mz)} in the statistics`}
                    />
                  </td>
                  <td>{r.sample}</td>
                  <td>
                    <span className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
                      <span className={`swatch ${c ? "" : "swatch-empty"}`} style={c ? { background: c } : undefined} aria-hidden />
                      {labelOf(r.target_mz)}
                    </span>
                  </td>
                  {windows.map((_, i) => {
                    const w = r.byWindow.get(i);
                    return (
                      <td key={i} className="r num" title={w ? `peak ${fmtMobility(w.peak_mobility)} · max ${w.max_intensity.toFixed(0)}` : "no data"}>
                        {w ? fmtMobility(w.avg_mobility) : "–"}
                        {w && <div className="faint" style={{ fontSize: 11 }}>{fmtMobility(w.peak_mobility)}</div>}
                      </td>
                    );
                  })}
                  <td className="r num"><strong>{fmtMobility(d, 5)}</strong></td>
                  <td>
                    {r.manual ? (
                      <span className="badge">excluded by you</span>
                    ) : r.reason ? (
                      <span className="row" style={{ gap: 4, flexWrap: "nowrap", fontSize: 12 }} title={r.reason}>
                        <AlertTriangle size={13} aria-hidden style={{ color: "var(--accent)", flex: "none" }} /> {r.reason}
                      </span>
                    ) : (
                      <span className="badge badge-ok">used</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

export function PairsPanel({ ws }: { ws: Workspace }) {
  const { compare, labelOf, withStats } = ws;
  const stats = useStore((s) => s.stats);
  return (
    <Panel id="ws-pairs" title="Pairwise tests" sub={`${stats.equal_var ? "Student's" : "Welch's"} t-test · ${stats.correction} · α = ${stats.alpha}`}>
      {!compare ? (
        <p className="muted" style={{ fontSize: 13 }}>
          {withStats ? "Needs at least two targets each measured in enough samples." : `Needs at least ${stats.min_samples} samples.`}
        </p>
      ) : !compare.pairs.length ? (
        <p className="muted" style={{ fontSize: 13 }}>Only one target has enough samples; nothing to compare.</p>
      ) : (
        <div className="table-wrap" style={{ maxHeight: 300, margin: "-16px" }}>
          <table className="data">
            <thead>
              <tr>
                <th>Pair</th>
                <th className="r">n</th>
                <th className="r">p (adj.)</th>
                <th>Result</th>
              </tr>
            </thead>
            <tbody>
              {compare.pairs.map((p: PairRow, i) => (
                <tr key={i}>
                  <td>{labelOf(p.group_a)} <span className="faint">vs</span> {labelOf(p.group_b)}</td>
                  <td className="r num">{p.n_a}/{p.n_b}</td>
                  <td className="r num" title={`raw p = ${fmtP(p.raw_p_value)}`}>{fmtP(p.adjusted_p_value)}</td>
                  <td>
                    {p.reject ? (
                      <span className="row" style={{ gap: 4, flexWrap: "nowrap", whiteSpace: "nowrap", color: "var(--success)" }}>
                        <CheckCircle2 size={14} aria-hidden /> {stars(p.adjusted_p_value)}
                      </span>
                    ) : (
                      <span className="row faint" style={{ gap: 4, flexWrap: "nowrap" }}>
                        <MinusCircle size={14} aria-hidden /> ns
                      </span>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
