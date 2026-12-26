// Step 1: the DDA-PASEF runs to search (the project's replicates) and, per run, its
// CID-TIMS run of the same sample and LC gradient.

import { Plus } from "lucide-react";
import { useState } from "react";

import { api, ApiError } from "../../api/client";
import { useDoc } from "../../doc/docStore";
import type { DocStatus, EditResponse, Project } from "../../doc/types";
import { useStore } from "../../store";

export function RunsCard({ project, searchIds, onSearchIds }: {
  project: Project;
  searchIds: string[] | null;
  onSearchIds: (ids: string[]) => void;
}) {
  const datasets = useStore((s) => s.datasets);
  const cached = Object.values(datasets).filter((d) => d.cache.status === "cached").sort((a, b) => a.name.localeCompare(b.name));
  const inProject = new Set(project.replicates.map((r) => r.dataset_id));
  const addable = cached.filter((d) => !inProject.has(d.id));
  const [toAdd, setToAdd] = useState("");
  const chosen = new Set(searchIds ?? project.replicates.filter((r) => !r.excluded).map((r) => r.id));

  const toggle = (id: string, on: boolean) => {
    const next = new Set(chosen);
    if (on) next.add(id);
    else next.delete(id);
    onSearchIds(project.replicates.map((r) => r.id).filter((x) => next.has(x)));
  };
  const pairCid = (replicateId: string, datasetId: string) =>
    void useDoc.getState().edit([{ op: "set", id: replicateId, field: "cid_dataset_id", value: datasetId || null }],
                                datasetId ? "Pair a CID-TIMS run" : "Unpair a CID-TIMS run");
  const add = async () => {
    if (!toAdd) return;
    try {
      // The server's revision: this view may not have caught up with an edit made elsewhere.
        const { rev } = await api.get<DocStatus>("/project/status");
        await api.post<EditResponse>("/project/replicates", { base_rev: rev, dataset_ids: [toAdd] });
      await useDoc.getState().load();
      setToAdd("");
    } catch (e) {
      useStore.getState().notify("err", e instanceof ApiError ? e.message : String(e));
    }
  };

  return (
    <section className="card" aria-labelledby="iso-runs-h">
      <div className="card-head">
        <h2 id="iso-runs-h">1 · Runs</h2>
        <span className="faint" style={{ fontSize: 12 }}>DDA-PASEF runs of the project; CID-TIMS runs are paired, not searched</span>
      </div>
      <div className="card-body stack" style={{ gap: 12 }}>
        {project.replicates.length === 0 ? (
          <p className="muted">No runs in the project yet: add an extracted DDA-PASEF run below.</p>
        ) : (
          <table className="data" aria-label="Runs to search">
            <thead>
              <tr>
                <th style={{ width: 70 }}>Search</th>
                <th>Run</th>
                <th>CID-TIMS run (same sample, same LC)</th>
              </tr>
            </thead>
            <tbody>
              {project.replicates.map((r) => {
                const ds = datasets[r.dataset_id];
                return (
                  <tr key={r.id}>
                    <td>
                      <input type="checkbox" checked={chosen.has(r.id)} aria-label={`Search ${r.name}`}
                             onChange={(e) => toggle(r.id, e.target.checked)} />
                    </td>
                    <td>
                      {r.name}
                      {ds && ds.name !== r.name && <span className="faint"> · {ds.name}</span>}
                      {r.excluded && <span className="badge" style={{ marginLeft: 6 }}>excluded</span>}
                    </td>
                    <td>
                      <select className="select input-sm" aria-label={`CID-TIMS run of ${r.name}`} value={r.cid_dataset_id ?? ""}
                              onChange={(e) => pairCid(r.id, e.target.value)}>
                        <option value="">None</option>
                        {cached.filter((d) => d.id !== r.dataset_id).map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
                      </select>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        )}
        <div className="row" style={{ gap: 8, marginTop: 10 }}>
          <label className="field" style={{ minWidth: 280 }}>
            <span>Add a run to the project</span>
            <select className="select" value={toAdd} onChange={(e) => setToAdd(e.target.value)} disabled={!addable.length}>
              <option value="">{addable.length ? "Choose an extracted run…" : "Every extracted run is in the project"}</option>
              {addable.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
          </label>
          <button className="btn" disabled={!toAdd} onClick={() => void add()} style={{ alignSelf: "flex-end" }}>
            <Plus size={14} aria-hidden /> Add run
          </button>
        </div>
      </div>
    </section>
  );
}
