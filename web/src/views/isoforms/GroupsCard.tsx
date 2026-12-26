// Step 3: the sequence groups in the project, their MS/MS analysis (similarity, the
// mass-shift site, the isomer site from MS2 and CID-TIMS; a worker job), the report of
// the chosen group and its journal figure.

import { Download, FolderKanban, Loader2, Microscope } from "lucide-react";
import { useEffect, useMemo, useState } from "react";

import { api, ApiError, type Job, type LocalizationMode, saveBlob } from "../../api/client";
import { Banner } from "../../components/ui";
import { useDoc } from "../../doc/docStore";
import type { IsomerGroup, Project } from "../../doc/types";
import { fmtP } from "../../lib/format";
import {
  cidOf,
  isoformGroups,
  peakLabel,
  peakStats,
  reportCsv,
  type SiteComparison,
  type SiteResult,
  type SiteSummary,
  siteLabel,
} from "../../lib/isoforms";
import { CID_BADGE, CONFIDENCE_BADGE } from "../../lib/localization";
import { useFetch } from "../../lib/useFetch";
import { useStore } from "../../store";
import { SitePanel } from "../Localization";
import { FigureBuilder } from "./FigureBuilder";

const MODES: { id: LocalizationMode; name: string }[] = [
  { id: "auto", name: "Auto (isoAsp when the Asn/Asp family is seen)" },
  { id: "isoasp", name: "isoAsp / Asp (site at N or D)" },
  { id: "epimer", name: "Epimer (D-amino acid, any residue)" },
  { id: "any", name: "Any residue" },
];

async function siteResult(groupId: string, signal?: AbortSignal): Promise<SiteResult | null> {
  try {
    return await api.get<SiteResult>(`/sites/${encodeURIComponent(groupId)}`, signal);
  } catch (e) {
    if (e instanceof ApiError && e.status === 404) return null;
    throw e;
  }
}

export function GroupsCard({ project, focus }: { project: Project; focus: string | null }) {
  const groups = isoformGroups(project);
  const [gid, setGid] = useState<string | null>(null);
  const [mode, setMode] = useState<LocalizationMode>("auto");
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const job = useStore((s) => (jobId ? s.jobs[jobId] : undefined));
  const sitesVersion = useDoc((s) => s.sitesVersion);
  const rev = useDoc((s) => s.status.rev);
  const rows = useDoc((s) => s.results);

  useEffect(() => {
    if (focus) setGid(focus);
  }, [focus]);
  const group = groups.find((g) => g.id === gid) ?? groups[0] ?? null;

  const summaries = useFetch(groups.length ? `sites:${project.id}:${rev}:${sitesVersion}` : null, (s) => api.get<SiteSummary[]>("/sites", s));
  const byGroup = useMemo(() => new Map((summaries.data ?? []).map((x) => [x.group_id, x])), [summaries.data]);
  // Only groups the list says were analysed (no 404 for the "not analysed" state).
  const analysed = !!group && byGroup.has(group.id);
  const result = useFetch(analysed ? `site:${group!.id}:${rev}:${sitesVersion}` : null, (s) => siteResult(group!.id, s));

  const running = !!job && ["queued", "running", "cancelling"].includes(job.state);
  useEffect(() => {
    if (!job) return;
    if (job.state === "failed") setError(String(job.error?.message ?? "the MS/MS analysis failed"));
    if (["done", "failed", "cancelled"].includes(job.state) && (job.state !== "done" || job.result?.merged !== undefined)) setJobId(null);
  }, [job]);

  const analyse = async () => {
    setError(null);
    try {
      const j = await api.post<Job>("/sites/compute", { group_ids: groups.map((g) => g.id), mode });
      useStore.getState().upsertJob(j);
      setJobId(j.id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const exportReport = async () => {
    try {
      const all = Object.fromEntries(await Promise.all(groups.map(async (g) => [g.id, byGroup.has(g.id) ? await siteResult(g.id) : null] as const)));
      saveBlob(new Blob([reportCsv(groups, all, rows)], { type: "text/csv" }), "lctimspy_sequence_isomers.csv");
    } catch (e) {
      useStore.getState().notify("err", e instanceof ApiError ? e.message : String(e));
    }
  };

  if (!groups.length) {
    return (
      <section className="card" aria-labelledby="iso-groups-h">
        <div className="card-head"><h2 id="iso-groups-h">3 · Isomers</h2></div>
        <p className="muted card-body">No sequence added yet: find peaks above and add them.</p>
      </section>
    );
  }

  return (
    <>
      <section className="card" aria-labelledby="iso-groups-h">
        <div className="card-head">
          <h2 id="iso-groups-h">3 · Isomers</h2>
          <button className="btn btn-sm" onClick={() => void exportReport()}>
            <Download size={13} aria-hidden /> Report CSV
          </button>
        </div>
        <div className="card-body stack" style={{ gap: 12 }}>
          <div className="row" style={{ gap: 8, alignItems: "flex-end" }}>
            <label className="field" style={{ minWidth: 300 }}>
              <span>Isomer type</span>
              <select className="select" value={mode} onChange={(e) => setMode(e.target.value as LocalizationMode)}>
                {MODES.map((m) => <option key={m.id} value={m.id}>{m.name}</option>)}
              </select>
            </label>
            <button className="btn btn-primary" disabled={running} onClick={() => void analyse()}>
              {running ? <Loader2 size={14} className="spin" aria-hidden /> : <Microscope size={14} aria-hidden />}
              {running ? "Analysing MS/MS…" : "Analyse MS/MS and sites"}
            </button>
            <span className="faint" style={{ fontSize: 12, flex: 1 }}>
              Compares the peaks' DDA-PASEF spectra, finds which residue carries a mass shift, localises the isomer site
              against the most intense peak, and checks it with the paired CID-TIMS runs.
            </span>
          </div>
          {error && <Banner kind="err" title="MS/MS analysis failed">{error}</Banner>}
          <table className="data" aria-label="Sequence isomer groups" style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>Group</th>
                <th className="num">Peaks</th>
                <th>Mass-shift site</th>
                <th>Isomer site</th>
                <th>MS/MS distinct</th>
                <th>Analysis</th>
              </tr>
            </thead>
            <tbody>
              {groups.map((g) => {
                const s = byGroup.get(g.id);
                const shift = s ? Object.entries(s.shift_site).filter(([, v]) => v.best != null) : [];
                return (
                  <tr key={g.id} className={g.id === group?.id ? "sel" : ""} onClick={() => setGid(g.id)} style={{ cursor: "pointer" }}
                      aria-selected={g.id === group?.id}>
                    <td>{g.label}</td>
                    <td className="num">{g.molecules.length}</td>
                    <td>{shift.map(([mid, v]) => `${peakLabel(g, mid)}: ${g.origin?.forms.find((f) => f.position === v.best)?.residue ?? ""}${v.best}`).join(" · ") || "–"}</td>
                    <td>
                      {s?.sites.filter((x) => x.label).map((x, i) => (
                        <span key={i} style={{ marginRight: 6 }}>
                          <span className="mono">{x.label}</span>{" "}
                          {x.confidence && <span className={`badge ${CONFIDENCE_BADGE[x.confidence] ?? ""}`}>{x.confidence}</span>}
                        </span>
                      ))}
                      {!s?.sites.some((x) => x.label) && "–"}
                    </td>
                    <td>{s?.distinct.length ? s.distinct.map((d) => (d == null ? "?" : d ? "yes" : "no")).join(", ") : "–"}</td>
                    <td>{!s ? <span className="badge">not analysed</span> : s.stale ? <span className="badge badge-warn">out of date</span> : <span className="badge badge-ok">current</span>}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
      {group && <GroupReport key={group.id} group={group} project={project} result={analysed ? result.data ?? null : null} loading={result.loading || summaries.loading} />}
      {group && <FigureBuilder key={`fig-${group.id}`} group={group} project={project} result={analysed ? result.data ?? null : null} />}
    </>
  );
}

function GroupReport({ group, project, result, loading }: { group: IsomerGroup; project: Project; result: SiteResult | null; loading: boolean }) {
  const rows = useDoc((s) => s.results);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const rev = useDoc((s) => s.status.rev);
  const stats = peakStats(group, rows, result?.charge ?? null);
  const pairs = useFetch(`isomers:${rev}:${resultsVersion}`, (s) => api.post<{ rows: PairRow[] }>("/stats/isomers", {}, s));
  const mine = (pairs.data?.rows ?? []).filter((r) => r.group_id === group.id && r.n > 0);
  const open = () => {
    useDoc.getState().reveal(group.id);
    useStore.getState().setView("document");
  };
  const replicateName = (id: string) => project.replicates.find((r) => r.id === id)?.name ?? id;

  return (
    <section className="card" aria-labelledby="iso-report-h">
      <div className="card-head">
        <h2 id="iso-report-h">{group.label}</h2>
        {result?.stale && <span className="badge badge-warn">peaks changed since the analysis: run it again</span>}
        <button className="btn btn-sm" onClick={open}>
          <FolderKanban size={13} aria-hidden /> Open in project
        </button>
      </div>
      <div className="card-body stack" style={{ gap: 12 }}>
        <table className="data" aria-label="Peaks">
          <thead>
            <tr>
              <th>Peak</th>
              <th>Sequence</th>
              <th className="num">Runs</th>
              <th className="num">RT (min)</th>
              <th className="num">1/K0</th>
              <th className="num">CCS (Å²)</th>
              <th className="num">Area</th>
              <th className="num">MS/MS used</th>
              <th>Mass-shift site</th>
            </tr>
          </thead>
          <tbody>
            {stats.map((p) => {
              const sp = result?.peaks.find((x) => x.molecule_id === p.molecule_id);
              const shift = result?.shift_site[p.molecule_id];
              const best = shift?.candidates.find((c) => c.position === shift.best);
              return (
                <tr key={p.molecule_id}>
                  <td>{p.label}{result?.reference === p.molecule_id && <span className="badge" style={{ marginLeft: 6 }}>reference</span>}</td>
                  <td className="mono">{p.sequence}</td>
                  <td className="num">{p.n}</td>
                  <td className="num">{p.rt?.toFixed(2) ?? "–"}</td>
                  <td className="num">{p.im?.toFixed(4) ?? "–"}</td>
                  <td className="num">{p.ccs?.toFixed(1) ?? "–"}</td>
                  <td className="num">{p.area?.toExponential(2) ?? "–"}</td>
                  <td className="num">{sp ? `${sp.n_used} / ${sp.n_spectra}` : "–"}</td>
                  <td>{best ? `${best.label} (${shift!.candidates.length > 1 ? `${((best.posterior ?? 0) * 100).toFixed(0)}%` : "only candidate"})` : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {mine.length > 0 && (
          <table className="data" aria-label="Isomer pairs" style={{ marginTop: 10 }}>
            <thead>
              <tr>
                <th>Pair</th>
                <th className="num">z</th>
                <th className="num">n</th>
                <th className="num">ΔRT (min)</th>
                <th className="num">Rs</th>
                <th className="num">Δ1/K0</th>
                <th className="num">p (Δ1/K0)</th>
                <th className="num">ΔCCS (Å²)</th>
              </tr>
            </thead>
            <tbody>
              {mine.map((r, i) => (
                <tr key={i}>
                  <td>{short(r.isomer_a)} · {short(r.isomer_b)}</td>
                  <td className="num">{r.charge}</td>
                  <td className="num">{r.n}</td>
                  <td className="num">{fmt(r.delta_rt_mean, 3)}</td>
                  <td className="num">{fmt(r.resolution_mean, 2)}</td>
                  <td className="num">{fmt(r.delta_im_mean, 4)}</td>
                  <td className="num">{fmtP(r.delta_im_p)}</td>
                  <td className="num">{fmt(r.delta_ccs_mean, 2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {loading && !result && <p className="faint">Loading the MS/MS analysis…</p>}
        {!loading && !result && <p className="muted" style={{ marginTop: 10 }}>Not analysed yet: press “Analyse MS/MS and sites”.</p>}
        {result && (
          <div className="stack" style={{ gap: 14, marginTop: 12 }}>
            <p className="faint" style={{ fontSize: 12 }}>
              MS/MS at {result.charge ?? "?"}+{result.mode && <> · {result.mode} mode{result.mode_reason ? ` (${result.mode_reason})` : ""}</>}
              {result.similarity && <> · {simText(group, result)}</>}
            </p>
            {result.notes.map((n) => <p key={n} className="faint" style={{ fontSize: 12 }}>{n}</p>)}
            {result.comparisons.map((c) => <ComparisonReport key={c.other} group={group} c={c} replicateName={replicateName} />)}
          </div>
        )}
      </div>
    </section>
  );
}

interface PairRow {
  group_id: string;
  charge: number;
  isomer_a: string;
  isomer_b: string;
  n: number;
  delta_rt_mean: number | null;
  delta_im_mean: number | null;
  delta_ccs_mean: number | null;
  resolution_mean: number | null;
  delta_im_p: number | null;
}

const fmt = (v: number | null | undefined, d: number) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));
const short = (name: string) => name.split(" ").slice(-1)[0];

function simText(g: IsomerGroup, r: SiteResult): string {
  const pairs = r.similarity?.pairs ?? [];
  if (!pairs.length) return "one peak with MS/MS";
  return pairs.map((p) => `${peakLabel(g, p.a)}–${peakLabel(g, p.b)} cosine ${p.cosine?.toFixed(3) ?? "–"}${p.distinct == null ? "" : p.distinct ? " (distinct)" : " (within replicate spread)"}`).join("; ");
}

function ComparisonReport({ group, c, replicateName }: { group: IsomerGroup; c: SiteComparison; replicateName: (id: string) => string }) {
  const loc = c.localization;
  const cids = c.cid_tims ?? [];
  const cid = cidOf(c);
  return (
    <div className="stack" style={{ gap: 8, borderTop: "1px solid var(--border)", paddingTop: 10 }}>
      <div className="row" style={{ gap: 8 }}>
        <h3 style={{ fontSize: 14 }}>{peakLabel(group, c.other)} vs {peakLabel(group, c.reference)}</h3>
        {loc && <span className={`badge ${CONFIDENCE_BADGE[loc.confidence] ?? ""}`}>{loc.confidence}</span>}
        {siteLabel(loc) && <span className="faint">MS2 site <span className="mono">{siteLabel(loc)}</span></span>}
        {cid && <span className={`badge ${CID_BADGE[cid.verdict] ?? ""}`} title={cid.summary ?? ""}>CID-TIMS {cid.verdict}</span>}
      </div>
      {loc ? <SitePanel loc={loc} /> : <p className="muted">No ladder: too few fragments changed or matched.</p>}
      {cids.length === 0 && <p className="faint" style={{ fontSize: 12 }}>No CID-TIMS run paired with these runs: pair one in step 1 for a fragment-mobility check.</p>}
      {cids.map((x, i) => (
        <div key={i} className="stack" style={{ gap: 4 }}>
          <p style={{ fontSize: 13 }}>
            CID-TIMS ({replicateName(x.replicate_id ?? "")}): <strong>{x.verdict}</strong>
            {x.summary && <span className="faint"> · {x.summary}</span>}
          </p>
          {x.fragments.length > 0 && (
            <table className="data" aria-label="CID-TIMS fragments">
              <thead>
                <tr>
                  <th>Fragment</th>
                  <th className="num">m/z</th>
                  <th>Contains the site</th>
                  <th className="num">Δ1/K0 (%)</th>
                  <th className="num">ΔCCS (Å²)</th>
                  <th>Verdict</th>
                </tr>
              </thead>
              <tbody>
                {x.fragments.map((f, k) => (
                  <tr key={k}>
                    <td className="mono">{f.label ?? "–"}</td>
                    <td className="num">{f.mz.toFixed(4)}</td>
                    <td>{f.contains_site ? "yes" : "no"}</td>
                    <td className="num">{fmt(f.rel_diff_pct, 2)}</td>
                    <td className="num">{fmt(f.delta_ccs, 2)}</td>
                    <td>{f.verdict}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {x.notes.map((n) => <p key={n} className="faint" style={{ fontSize: 12 }}>{n}</p>)}
        </div>
      ))}
    </div>
  );
}
