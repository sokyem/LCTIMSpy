// Step 2: typed sequences -> each one's family and every peak of it in the runs (a worker
// job), then the chosen peaks into the project as isomer groups (one undo step).

import { Loader2, Plus, Search } from "lucide-react";
import { useEffect, useState } from "react";

import { api, ApiError, type Job } from "../../api/client";
import { Banner, NumberInput } from "../../components/ui";
import { useDoc } from "../../doc/docStore";
import type { DocStatus, Project } from "../../doc/types";
import { fmtMz } from "../../lib/format";
import {
  defaultSelection,
  type IsoformGroupPreview,
  type IsoformPreview,
  parseCharges,
  type PeakSelection,
  selectedCount,
  selectionKey,
  sequenceLines,
} from "../../lib/isoforms";
import { useStore } from "../../store";

const EXAMPLE = "VYPNGAGVDK 2+ 3+";

export function FindCard({ project, searchIds, onAdded }: {
  project: Project;
  searchIds: string[] | null;
  onAdded: (groupIds: string[]) => void;
}) {
  const [text, setText] = useState("");
  const [chargeText, setChargeText] = useState("2 3");
  const [family, setFamily] = useState(true);
  const [minSnr, setMinSnr] = useState(5);
  const [maxPeaks, setMaxPeaks] = useState(6);
  const [jobId, setJobId] = useState<string | null>(null);
  const job = useStore((s) => (jobId ? s.jobs[jobId] : undefined));
  const [preview, setPreview] = useState<IsoformPreview | null>(null);
  const [sel, setSel] = useState<PeakSelection>({});
  const [error, setError] = useState<string | null>(null);
  const [adding, setAdding] = useState(false);

  const charges = parseCharges(chargeText);
  const lines = sequenceLines(text);
  const running = !!job && ["queued", "running", "cancelling"].includes(job.state);

  // The job's end: load its preview (or show why it failed).
  useEffect(() => {
    if (!job) return;
    if (job.state === "done" && job.result?.preview_id) {
      const id = String(job.result.preview_id);
      setJobId(null);
      api.get<IsoformPreview>(`/isoforms/previews/${encodeURIComponent(id)}`).then(
        (p) => {
          setPreview(p);
          setSel(defaultSelection(p));
        },
        (e) => setError(e instanceof ApiError ? e.message : String(e)),
      );
    } else if (job.state === "failed" || job.state === "cancelled") {
      setJobId(null);
      setError(job.state === "failed" ? String(job.error?.message ?? "the search failed") : "cancelled");
    }
  }, [job]);

  const find = async () => {
    setError(null);
    setPreview(null);
    try {
      const j = await api.post<Job>("/isoforms/preview", {
        text: lines.join("\n"), charges, include_family: family,
        replicate_ids: searchIds && searchIds.length ? searchIds : null,
        overrides: { min_snr: minSnr, max_peaks: maxPeaks },
      });
      useStore.getState().upsertJob(j);
      setJobId(j.id);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    }
  };

  const add = async () => {
    if (!preview) return;
    setAdding(true);
    try {
      // Adding groups does not depend on the rest of the document: use the server's revision.
      const { rev } = await api.get<DocStatus>("/project/status");
      const r = await api.post<{ group_ids: string[]; integrated: number; deferred: number }>("/isoforms/add", {
        base_rev: rev, preview_id: preview.preview_id, selection: sel,
      });
      await useDoc.getState().load();
      useStore.getState().notify("ok", `Added ${r.group_ids.length} isomer group${r.group_ids.length === 1 ? "" : "s"}${r.deferred ? "; press Integrate in Project for their results" : ""}`);
      setPreview(null);
      onAdded(r.group_ids);
    } catch (e) {
      setError(e instanceof ApiError ? e.message : String(e));
    } finally {
      setAdding(false);
    }
  };

  const nRuns = searchIds ? searchIds.length : project.replicates.filter((r) => !r.excluded).length;

  return (
    <section className="card" aria-labelledby="iso-find-h">
      <div className="card-head">
        <h2 id="iso-find-h">2 · Sequences</h2>
        <span className="faint" style={{ fontSize: 12 }}>{nRuns} run{nRuns === 1 ? "" : "s"} searched</span>
      </div>
      <div className="card-body stack" style={{ gap: 12 }}>
        <div className="row" style={{ gap: 16, alignItems: "flex-start" }}>
          <label className="field" style={{ flex: 2, minWidth: 280 }}>
            <span>Peptide sequences, one per line</span>
            <textarea className="input mono" rows={4} value={text} placeholder={EXAMPLE} spellCheck={false}
                      onChange={(e) => setText(e.target.value)} />
            <small>
              Charges after the sequence (e.g. {EXAMPLE}); modifications in brackets as in the project, e.g. VYP[isoAsp]GAGVDK.
            </small>
          </label>
          <div className="stack" style={{ gap: 10, flex: 1, minWidth: 220 }}>
            <label className="field">
              <span>Default charges</span>
              <input className="input" value={chargeText} onChange={(e) => setChargeText(e.target.value)} aria-invalid={!charges} />
            </label>
            <label className="row" style={{ gap: 6, flexWrap: "nowrap", alignItems: "flex-start" }}>
              <input type="checkbox" checked={family} onChange={(e) => setFamily(e.target.checked)} />
              <span>Include the Asn/Asp family (deamidated +0.984 Da, succinimide −17.027 / −18.011 Da)</span>
            </label>
            <div className="row" style={{ gap: 10 }}>
              <label className="field">
                <span>Min S/N</span>
                <NumberInput label="Minimum signal to noise" value={minSnr} step={1} min={1} onCommit={setMinSnr} width={70} />
              </label>
              <label className="field">
                <span>Max peaks per form</span>
                <NumberInput label="Maximum peaks per form" value={maxPeaks} step={1} min={1} max={12} onCommit={setMaxPeaks} width={70} />
              </label>
            </div>
          </div>
        </div>
        <div className="row" style={{ gap: 8, marginTop: 10 }}>
          <button className="btn btn-primary" disabled={!lines.length || !charges || running || nRuns === 0} onClick={() => void find()}>
            {running ? <Loader2 size={14} className="spin" aria-hidden /> : <Search size={14} aria-hidden />}
            {running ? "Finding peaks…" : "Find peaks"}
          </button>
          {running && job?.progress && <span className="faint" style={{ fontSize: 12 }}>{String(job.progress.message ?? "")}</span>}
        </div>
        {error && <Banner kind="err" title="Cannot find the peaks">{error}</Banner>}
        {preview && (
          <div className="stack" style={{ gap: 14, marginTop: 14 }} aria-label="Peaks found">
            {preview.sequences.map((s, i) => (
              <div key={i} className="stack" style={{ gap: 8 }}>
                <h3 style={{ fontSize: 14 }}>
                  <span className="mono">{s.sequence ?? s.input}</span>
                  {s.charges.length > 0 && <span className="faint"> · {s.charges.map((z) => `${z}+`).join(" ")}</span>}
                </h3>
                {s.error ? (
                  <Banner kind="err" title={`Cannot read “${s.input}”`}>{s.error}</Banner>
                ) : (
                  s.groups.map((g) => (
                    <GroupPreview key={g.key} g={g} chosen={sel[selectionKey(i, g.key)] ?? []}
                                  onChange={(ids) => setSel({ ...sel, [selectionKey(i, g.key)]: ids })} />
                  ))
                )}
              </div>
            ))}
            <div className="row" style={{ gap: 8 }}>
              <button className="btn btn-primary" disabled={!selectedCount(sel) || adding} onClick={() => void add()}>
                {adding ? <Loader2 size={14} className="spin" aria-hidden /> : <Plus size={14} aria-hidden />}
                Add {selectedCount(sel)} peak{selectedCount(sel) === 1 ? "" : "s"} to the project
              </button>
              <span className="faint" style={{ fontSize: 12 }}>One isomer group per form; each peak becomes a molecule with its peaks picked.</span>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

function GroupPreview({ g, chosen, onChange }: { g: IsoformGroupPreview; chosen: string[]; onChange: (ids: string[]) => void }) {
  const on = new Set(chosen);
  const set = (id: string, v: boolean) => onChange(g.peaks.map((p) => p.id).filter((x) => (x === id ? v : on.has(x))));
  const mz = Object.entries(g.mz).map(([z, v]) => `${fmtMz(v)} (${z}+)`).join(" · ");
  const sites = g.forms.filter((f) => f.position != null).map((f) => f.label);
  return (
    <div className="stack" style={{ gap: 4 }}>
      <div className="row" style={{ gap: 8 }}>
        <strong style={{ fontSize: 13 }}>{g.label}</strong>
        <span className="faint mono" style={{ fontSize: 12 }}>m/z {mz}</span>
        {sites.length > 0 && <span className="faint" style={{ fontSize: 12 }}>candidate sites: {sites.join(", ")}</span>}
      </div>
      {g.flags.map((f) => <span key={f} className="faint" style={{ fontSize: 12 }}>{f}</span>)}
      {g.peaks.length > 0 && (
        <table className="data" aria-label={`Peaks of ${g.label}`}>
          <thead>
            <tr>
              <th style={{ width: 60 }}>Add</th>
              <th>Peak</th>
              <th className="num">RT (min)</th>
              <th className="num">1/K0</th>
              <th className="num">Area</th>
              <th className="num">Rel. area</th>
              <th className="num">S/N</th>
              <th className="num">Runs</th>
              <th>Charges</th>
            </tr>
          </thead>
          <tbody>
            {g.peaks.map((p) => (
              <tr key={p.id}>
                <td><input type="checkbox" checked={on.has(p.id)} aria-label={`Add ${g.label} ${p.id}`} onChange={(e) => set(p.id, e.target.checked)} /></td>
                <td>{p.id}{p.mobility_split && <span className="badge badge-info" style={{ marginLeft: 6 }}>mobility split</span>}</td>
                <td className="num">{p.rt.toFixed(2)}</td>
                <td className="num">{p.im == null ? "–" : p.im.toFixed(4)}</td>
                <td className="num">{p.area.toExponential(2)}</td>
                <td className="num">{(p.rel_area * 100).toFixed(0)}%</td>
                <td className="num">{p.snr.toFixed(0)}</td>
                <td className="num">{p.n_runs}</td>
                <td>{p.charges.map((z) => `${z}+`).join(" ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
}
