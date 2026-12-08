import { FolderOpen, Loader2 } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";

import { api, ApiError, type FsEntry } from "../../api/client";
import { FsBrowser } from "../../components/FsBrowser";
import { Modal } from "../../components/Modal";
import { Banner } from "../../components/ui";
import { closeProject, newProject, openProject, type OpenResult, saveProject } from "../../doc/actions";
import { useDoc } from "../../doc/docStore";
import type { EditResponse, IsomerGroup } from "../../doc/types";
import { useDocUi } from "../../doc/ui";
import { useFetch } from "../../lib/useFetch";
import { useStore } from "../../store";
import { FragmentsDialog } from "./FragmentsDialog";

const errText = (e: unknown) => (e instanceof ApiError ? e.message : String(e));

/** Shown when an action would replace a project with unsaved changes. */
function UnsavedWarning() {
  const dirty = useDoc((s) => s.status.open && s.status.dirty);
  const name = useDoc((s) => s.status.name);
  if (!dirty) return null;
  return (
    <Banner kind="warn" title={`${name ?? "The open project"} has unsaved changes`}>
      They stay in its autosave and are offered back the next time it is opened, but are not in the file.
    </Banner>
  );
}

export function DocDialogs() {
  const dialog = useDocUi((s) => s.dialog);
  const setDialog = useDocUi((s) => s.setDialog);
  const close = () => setDialog(null);
  if (dialog === "new") return <NewProjectDialog onClose={close} />;
  if (dialog === "open") return <OpenProjectDialog onClose={close} />;
  if (dialog === "saveAs") return <SaveAsDialog onClose={close} />;
  if (dialog === "targets") return <AddTargetsDialog onClose={close} />;
  if (dialog === "replicates") return <AddReplicatesDialog onClose={close} />;
  if (dialog === "close") return <CloseProjectDialog onClose={close} />;
  if (dialog === "fragments") return <FragmentsDialog onClose={close} />;
  return null;
}

function NewProjectDialog({ onClose }: { onClose: () => void }) {
  const [name, setName] = useState("Untitled");
  const [busy, setBusy] = useState(false);
  const submit = async () => {
    setBusy(true);
    if (await newProject(name.trim() || "Untitled")) onClose();
    setBusy(false);
  };
  return (
    <Modal title="New project" onClose={onClose}
           footer={<>
             <button className="btn" onClick={onClose}>Cancel</button>
             <button className="btn btn-primary" disabled={busy} onClick={() => void submit()}>Create</button>
           </>}>
      <div className="stack modal-pad">
        <UnsavedWarning />
        <label className="field">
          <span>Name</span>
          <input className="input" value={name} onChange={(e) => setName(e.target.value)}
                 onKeyDown={(e) => e.key === "Enter" && void submit()} />
        </label>
      </div>
    </Modal>
  );
}

function OpenProjectDialog({ onClose }: { onClose: () => void }) {
  const openPath = useDocUi((s) => s.openPath);
  const [path, setPath] = useState(openPath ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [browse, setBrowse] = useState(false);
  const [recoverable, setRecoverable] = useState<OpenResult | null>(null);
  const recent = useFetch<{ path: string; name: string; exists: boolean }[]>("recent", (s) => api.get("/project/recent", s));

  const open = async (p: string, recover = false) => {
    setBusy(true);
    setError(null);
    try {
      const r = await openProject(p, recover);
      if (r.recoverable && !recover) {
        setPath(p);
        setRecoverable(r);
      } else {
        if (r.recovered) useStore.getState().notify("ok", "Recovered the unsaved changes from the autosave");
        onClose();
      }
    } catch (e) {
      setError(errText(e));
    } finally {
      setBusy(false);
    }
  };

  // A recent project picked elsewhere: open it now (the dialog stays for recovery or errors).
  const started = useRef(false);
  useEffect(() => {
    if (openPath && !started.current) {
      started.current = true;
      void open(openPath);
    }
  }, [openPath]);

  if (browse)
    return (
      <FsBrowser mode="file" extensions={[".lctims"]} title="Open a project file" onClose={() => setBrowse(false)}
                 onAdd={async ([p]) => {
                   setBrowse(false);
                   await open(p);
                 }} />
    );

  return (
    <Modal title="Open project" onClose={onClose}
           footer={recoverable ? (
             <>
               <button className="btn" onClick={onClose}>Keep the saved version</button>
               <button className="btn btn-primary" disabled={busy} onClick={() => void open(path, true)}>Recover changes</button>
             </>
           ) : (
             <>
               <button className="btn" onClick={onClose}>Cancel</button>
               <button className="btn btn-primary" disabled={busy || !path.trim()} onClick={() => void open(path.trim())}>Open</button>
             </>
           )}>
      <div className="stack modal-pad">
        {recoverable ? (
          <Banner kind="warn" title="This project has unsaved changes from an earlier session">
            The autosave is newer than the file. Recover those changes, or keep the version saved in the file.
          </Banner>
        ) : (
          <>
            <UnsavedWarning />
            {error && <Banner kind="err" title="Could not open the project">{error}</Banner>}
            <div className="row">
              <input className="input" style={{ flex: 1 }} placeholder="C:\path\to\study.lctims" aria-label="Project file path"
                     value={path} onChange={(e) => setPath(e.target.value)}
                     onKeyDown={(e) => e.key === "Enter" && path.trim() && void open(path.trim())} />
              <button className="btn" onClick={() => setBrowse(true)}><FolderOpen size={14} aria-hidden /> Browse…</button>
            </div>
            {!!recent.data?.length && (
              <div className="stack" style={{ gap: 4 }}>
                <span className="faint">Recent</span>
                {recent.data.map((r) => (
                  <button key={r.path} className="recent-item" disabled={!r.exists || busy} onClick={() => void open(r.path)}
                          title={r.exists ? r.path : `${r.path} (missing)`}>
                    <strong>{r.name}</strong>
                    <span className="faint">{r.exists ? r.path : "missing"}</span>
                  </button>
                ))}
              </div>
            )}
          </>
        )}
      </div>
    </Modal>
  );
}

function SaveAsDialog({ onClose }: { onClose: () => void }) {
  const status = useDoc((s) => s.status);
  const [path, setPath] = useState(status.path ?? "");
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (status.path) return;
    api.get<FsEntry[]>("/fs/roots").then(
      (roots) => {
        const home = roots[0]?.path;
        const name = (status.name ?? "Untitled").replace(/[\\/:*?"<>|]+/g, "_");
        if (home) setPath((p) => p || `${home}${home.includes("\\") ? "\\" : "/"}${name}.lctims`);
      },
      () => {},
    );
  }, [status.path, status.name]);
  const submit = async () => {
    setBusy(true);
    if (await saveProject(path.trim())) onClose();
    setBusy(false);
  };
  return (
    <Modal title="Save project as" onClose={onClose}
           footer={<>
             <button className="btn" onClick={onClose}>Cancel</button>
             <button className="btn btn-primary" disabled={busy || !path.trim()} onClick={() => void submit()}>Save</button>
           </>}>
      <div className="stack modal-pad">
        <label className="field">
          <span>File</span>
          <input className="input" value={path} onChange={(e) => setPath(e.target.value)} aria-label="Save to"
                 onKeyDown={(e) => e.key === "Enter" && path.trim() && void submit()} />
        </label>
        <span className="faint">
          Results are saved next to it, in a <code>.lctims.data</code> folder.
        </span>
      </div>
    </Modal>
  );
}

function CloseProjectDialog({ onClose }: { onClose: () => void }) {
  const name = useDoc((s) => s.status.name);
  const close = async (discard: boolean) => {
    if (await closeProject(discard)) onClose();
  };
  const saveAndClose = async () => {
    if (await saveProject()) await close(false);
    else onClose(); // no path yet: Save as opens instead
  };
  return (
    <Modal title="Close project" onClose={onClose}
           footer={<>
             <button className="btn" onClick={onClose}>Cancel</button>
             <button className="btn btn-danger" onClick={() => void close(true)}>Discard changes</button>
             <button className="btn btn-primary" onClick={() => void saveAndClose()}>Save and close</button>
           </>}>
      <p className="modal-pad">{name ?? "The project"} has unsaved changes.</p>
    </Modal>
  );
}

const ADDUCTS = ["[M+H]", "[M+Na]", "[M+K]", "[M+NH4]", "[M-H]"];

function parseCharges(text: string): number[] | null {
  const out = text.split(/[\s,;]+/).filter(Boolean).map((s) => Number(s.replace(/\+$/, "")));
  return out.length && out.every((z) => Number.isInteger(z) && z >= 1 && z <= 10) ? out : null;
}

interface Parsed {
  groups: IsomerGroup[];
  errors: { line: number; text: string; message: string }[];
  notes: string[];
}

function AddTargetsDialog({ onClose }: { onClose: () => void }) {
  const [text, setText] = useState("");
  const [format, setFormat] = useState<"lines" | "csv">("lines");
  const [charges, setCharges] = useState("2, 3");
  const [formulaCharges, setFormulaCharges] = useState("1");
  const [adduct, setAdduct] = useState("[M+H]");
  const [isotopes, setIsotopes] = useState(3);
  const [group, setGroup] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const applyResponse = useDoc((s) => s.applyResponse);

  const z = parseCharges(charges);
  const fz = parseCharges(formulaCharges);
  const body = useMemo(
    () => ({ text, format, charges: z ?? [2], formula_charges: fz ?? [1], adduct, n_isotopes: isotopes, group_isomers: group }),
    [text, format, charges, formulaCharges, adduct, isotopes, group],
  );
  const preview = useFetch<Parsed>(text.trim() && z && fz ? JSON.stringify(body) : null,
                                   (s) => api.post("/targets/parse", body, s), 300);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await api.post<EditResponse & { errors: Parsed["errors"] }>("/targets/add",
                                                                             { ...body, base_rev: useDoc.getState().status.rev });
      applyResponse(r);
      const n = r.ops.length;
      useStore.getState().notify(r.errors.length ? "err" : "ok",
        `Added ${n} target group${n === 1 ? "" : "s"}${r.errors.length ? `; ${r.errors.length} line(s) skipped` : ""}`);
      onClose();
    } catch (e) {
      setError(errText(e));
      if (e instanceof ApiError && e.status === 409) void useDoc.getState().load();
    } finally {
      setBusy(false);
    }
  };

  const groups = preview.data?.groups ?? [];
  const nPrec = groups.reduce((n, g) => n + g.molecules.reduce((k, m) => k + m.precursors.length, 0), 0);

  return (
    <Modal title="Add targets" onClose={onClose}
           footer={<>
             <span className="faint" style={{ marginRight: "auto" }}>
               {preview.loading ? "Checking…" : groups.length ? `${groups.length} groups · ${nPrec} precursors` : ""}
             </span>
             <button className="btn" onClick={onClose}>Cancel</button>
             <button className="btn btn-primary" disabled={busy || !groups.length} onClick={() => void submit()}>
               {busy && <Loader2 size={14} className="spin" aria-hidden />} Add {groups.length || ""}
             </button>
           </>}>
      <div className="stack add-targets modal-pad">
        <textarea className="input mono" rows={8} value={text} onChange={(e) => setText(e.target.value)} aria-label="Targets to add"
                  placeholder={format === "lines"
                    ? "VYPDGAGVK | VYPD[isoAsp]GAGVK\nHLVDEPQNLIK 2+ 3+\nglucose: C6H12O6 [M+Na]\n500.2500 2+"
                    : "name,sequence,charge,group,isomer_label\nAsp,VYPDGAGVK,2;3,VYPD,Asp"} />
        <div className="row wrap" style={{ gap: 12 }}>
          <label className="field-inline">Format
            <select className="input input-sm" value={format} onChange={(e) => setFormat(e.target.value as "lines" | "csv")}>
              <option value="lines">One per line</option>
              <option value="csv">CSV with header</option>
            </select>
          </label>
          <label className="field-inline">Peptide charges
            <input className="input input-sm" style={{ width: 70 }} value={charges} aria-invalid={!z}
                   onChange={(e) => setCharges(e.target.value)} />
          </label>
          <label className="field-inline">Formula charges
            <input className="input input-sm" style={{ width: 50 }} value={formulaCharges} aria-invalid={!fz}
                   onChange={(e) => setFormulaCharges(e.target.value)} />
          </label>
          <label className="field-inline">Adduct
            <select className="input input-sm" value={adduct} onChange={(e) => setAdduct(e.target.value)}>
              {ADDUCTS.map((a) => <option key={a}>{a}</option>)}
            </select>
          </label>
          <label className="field-inline">Isotopes
            <input className="input input-sm num" type="number" min={1} max={10} style={{ width: 56 }} value={isotopes}
                   onChange={(e) => setIsotopes(Math.max(1, Math.min(10, Number(e.target.value) || 1)))} />
          </label>
          <label className="check">
            <input type="checkbox" checked={group} onChange={(e) => setGroup(e.target.checked)} /> Group same-mass molecules as isomers
          </label>
        </div>
        <span className="faint">
          Lines given without a charge use the charges above; <code>2+</code>, <code>z=2,3</code> or <code>[M+Na]</code> on a line override them.
          Isomers on one line are separated by <code>|</code>.
        </span>
        {error && <Banner kind="err" title="Could not add the targets">{error}</Banner>}
        {preview.error && <Banner kind="err" title="Could not read the targets">{preview.error.message}</Banner>}
        {!!preview.data?.errors.length && (
          <Banner kind="warn" title={`${preview.data.errors.length} line(s) will be skipped`}>
            <ul className="plain-list">
              {preview.data.errors.slice(0, 8).map((e) => (
                <li key={`${e.line}-${e.text}`}>Line {e.line}: <code>{e.text}</code> — {e.message}</li>
              ))}
            </ul>
          </Banner>
        )}
        {preview.data?.notes.map((n) => <span key={n} className="faint">{n}</span>)}
        {!!groups.length && (
          <div className="table-wrap preview-table">
            <table className="grid-table">
              <thead>
                <tr><th>Group</th><th>Molecule</th><th>Isomer</th><th className="num">Precursors (m/z)</th></tr>
              </thead>
              <tbody>
                {groups.slice(0, 200).flatMap((g) =>
                  g.molecules.map((m, i) => (
                    <tr key={m.id}>
                      <td>{i === 0 ? g.label : ""}</td>
                      <td>{m.name}</td>
                      <td>{m.isomer_label ?? ""}</td>
                      <td className="num mono">
                        {m.precursors.map((p) => `${p.mz.toFixed(4)} (${p.charge}${p.charge_assumed ? "?" : ""}+)`).join("  ")}
                      </td>
                    </tr>
                  )),
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </Modal>
  );
}

function AddReplicatesDialog({ onClose }: { onClose: () => void }) {
  const datasets = useStore((s) => s.datasets);
  const project = useDoc((s) => s.project);
  const applyResponse = useDoc((s) => s.applyResponse);
  const have = new Set(project?.replicates.map((r) => r.dataset_id));
  const list = Object.values(datasets).sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
  const [picked, setPicked] = useState<string[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const submit = async () => {
    setBusy(true);
    setError(null);
    try {
      const r = await api.post<EditResponse>("/project/replicates", { base_rev: useDoc.getState().status.rev, dataset_ids: picked });
      applyResponse(r);
      onClose();
    } catch (e) {
      setError(errText(e));
      if (e instanceof ApiError && e.status === 409) void useDoc.getState().load();
    } finally {
      setBusy(false);
    }
  };

  return (
    <Modal title="Add replicates" onClose={onClose}
           footer={<>
             <span className="faint" style={{ marginRight: "auto" }}>{picked.length} selected</span>
             <button className="btn" onClick={onClose}>Cancel</button>
             <button className="btn btn-primary" disabled={busy || !picked.length} onClick={() => void submit()}>Add</button>
           </>}>
      <div className="stack modal-pad">
        <span className="faint">
          Each dataset becomes a replicate; its group (set on the Datasets page) becomes its condition.
        </span>
        {error && <Banner kind="err" title="Could not add the replicates">{error}</Banner>}
        {!list.length && <span>No datasets yet. Add them on the Datasets page first.</span>}
        <div className="pick-list">
          {list.map((d) => {
            const inProject = have.has(d.id);
            const extracted = d.cache.status === "cached";
            return (
              <label key={d.id} className={`check pick-row ${inProject ? "faint" : ""}`}>
                <input type="checkbox" disabled={inProject} checked={inProject || picked.includes(d.id)}
                       onChange={(e) => setPicked((p) => (e.target.checked ? [...p, d.id] : p.filter((x) => x !== d.id)))} />
                <span style={{ flex: 1 }}>{d.name}</span>
                {d.group && <span className="faint">{d.group}</span>}
                {inProject ? <span className="badge">in project</span>
                  : !extracted && <span className="badge badge-warn">not extracted</span>}
              </label>
            );
          })}
        </div>
        {list.some((d) => !have.has(d.id)) && (
          <button className="btn btn-ghost btn-sm" style={{ alignSelf: "flex-start" }}
                  onClick={() => setPicked(list.filter((d) => !have.has(d.id)).map((d) => d.id))}>
            Select all
          </button>
        )}
      </div>
    </Modal>
  );
}
