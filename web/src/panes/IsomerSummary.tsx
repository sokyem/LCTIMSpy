import { Download, GitCompareArrows } from "lucide-react";

import { api, ApiError, downloadPost } from "../api/client";
import { Banner, Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { P_SEPARATED, RS_SEPARATED, separatedBy } from "../doc/stats";
import { useFetch } from "../lib/useFetch";
import { useStore } from "../store";
import { useFocus } from "./common";

export interface IsomerRow {
  group_id: string;
  group: string;
  charge: number;
  adduct: string;
  isomer_a: string;
  isomer_b: string;
  n: number;
  delta_rt_mean: number | null;
  delta_rt_sd: number | null;
  delta_im_mean: number | null;
  delta_im_sd: number | null;
  delta_ccs_mean: number | null;
  delta_ccs_sd: number | null;
  resolution_mean: number | null;
  area_ratio_mean: number | null;
  delta_im_p: number | null;
}

const f = (v: number | null, d: number) => (v != null && Number.isFinite(v) ? v.toFixed(d) : "–");
const pm = (m: number | null, sd: number | null, d: number) =>
  m == null || !Number.isFinite(m) ? "–" : `${m >= 0 ? "+" : ""}${m.toFixed(d)}${sd != null && Number.isFinite(sd) ? ` ± ${sd.toFixed(d)}` : ""}`;
const fp = (p: number | null) => (p == null || !Number.isFinite(p) ? "–" : p < 1e-4 ? p.toExponential(1) : p.toFixed(4));

/**
 * Every isomer pair, paired across replicates: how far apart in RT, 1/K0 and CCS,
 * the chromatographic resolution, the area ratio, and whether mobility separates them.
 */
export function IsomerSummaryPane() {
  const { project, shown } = useFocus();
  const rev = useDoc((s) => s.status.rev);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const reveal = useDoc((s) => s.reveal);
  const notify = useStore((s) => s.notify);
  const { data, error } = useFetch<{ rows: IsomerRow[] }>(
    project ? `${rev}|${resultsVersion}` : null,
    (signal) => api.post("/stats/isomers", {}, signal),
    150,
  );
  if (!project) return null;
  const rows = data?.rows ?? [];
  const exportCsv = () =>
    downloadPost("/results/export", { table: "isomers", format: "csv" }, "isomers.csv").catch((e) =>
      notify("err", e instanceof ApiError ? e.message : String(e)));

  return (
    <div className="pane">
      <div className="pane-bar">
        <span className="faint pane-count">{rows.length} isomer pair{rows.length === 1 ? "" : "s"}</span>
        <span className="pane-spacer" />
        <button className="btn btn-ghost btn-sm" onClick={() => void exportCsv()} disabled={!rows.length}>
          <Download size={14} aria-hidden /> CSV
        </button>
      </div>
      <div className="pane-scroll">
        {error && <Banner kind="err" title="Could not compare the isomers">{error.message}</Banner>}
        {data && !rows.length ? (
          <Empty icon={<GitCompareArrows size={22} />} title="No isomer pairs with results">
            <span>Add targets with isomers (e.g. <code>PEPDGK | PEPD[isoAsp]GK</code>) and pick peaks.</span>
          </Empty>
        ) : (
          <table className="grid-table" aria-label="Isomer pairs">
            <thead>
              <tr>
                <th>Group</th><th className="num">z</th><th>Pair (B − A)</th><th className="num">n</th>
                <th className="num" title="Apex RT difference, mean ± SD over replicates">ΔRT (min)</th>
                <th className="num" title="Chromatographic resolution 1.18·ΔRT / (FWHM_A + FWHM_B)">Rs</th>
                <th className="num" title="Mean 1/K0 difference, mean ± SD">Δ1/K0</th>
                <th className="num" title="Paired t-test of Δ1/K0 against 0">p (Δ1/K0)</th>
                <th className="num" title="CCS difference, mean ± SD (Å²)">ΔCCS</th>
                <th className="num" title="Area of B over area of A">B/A area</th>
                <th title={`RT when Rs ≥ ${RS_SEPARATED}; 1/K0 when p < ${P_SEPARATED}`}>Separated by</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={i} className={shown?.group.id === r.group_id && shown.precursor.charge === r.charge ? "sel" : ""}
                    onClick={() => reveal(r.group_id)}>
                  <td>{r.group}</td>
                  <td className="num">{r.charge}</td>
                  <td>{r.isomer_b} − {r.isomer_a}</td>
                  <td className="num">{r.n}</td>
                  <td className="num">{pm(r.delta_rt_mean, r.delta_rt_sd, 3)}</td>
                  <td className="num">{f(r.resolution_mean, 2)}</td>
                  <td className="num">{pm(r.delta_im_mean, r.delta_im_sd, 4)}</td>
                  <td className="num">{fp(r.delta_im_p)}</td>
                  <td className="num">{pm(r.delta_ccs_mean, r.delta_ccs_sd, 2)}</td>
                  <td className="num">{f(r.area_ratio_mean, 2)}</td>
                  <td>{separatedBy(r)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
