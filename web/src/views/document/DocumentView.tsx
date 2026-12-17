import {
  FilePlus2,
  FolderOpen,
  Import,
  LayoutPanelLeft,
  Play,
  Redo2,
  RotateCcw,
  Save,
  Sigma,
  Undo2,
  X,
} from "lucide-react";

import { api } from "../../api/client";
import { Empty } from "../../components/ui";
import { importWorkspaceSession, runIntegrateJob, saveProject } from "../../doc/actions";
import { useDoc } from "../../doc/docStore";
import { useDocUi } from "../../doc/ui";
import { DockShell, getDockApi, resetLayout } from "../../layout/DockShell";
import { PANES, showPane } from "../../layout/panes";
import { useDocHotkeys } from "../../layout/useHotkeys";
import { useFetch } from "../../lib/useFetch";
import { useStore } from "../../store";
import { DocDialogs } from "./dialogs";

const ACTIVE = new Set(["queued", "running", "cancelling"]);

export function DocumentView() {
  const status = useDoc((s) => s.status);
  const loaded = useDoc((s) => s.loaded);
  useDocHotkeys(status.open);

  return (
    <div className="doc-view">
      {status.open ? <DocToolbar /> : null}
      {status.open ? <DockShell /> : loaded ? <StartScreen /> : null}
      <DocDialogs />
    </div>
  );
}

function DocToolbar() {
  const status = useDoc((s) => s.status);
  const project = useDoc((s) => s.project);
  const undo = useDoc((s) => s.undo);
  const redo = useDoc((s) => s.redo);
  const setDialog = useDocUi((s) => s.setDialog);
  const jobs = useStore((s) => s.jobs);
  const running = Object.values(jobs).some((j) => j.kind === "integrate" && ACTIVE.has(j.state));
  const canQuant = !!project?.groups.length && !!project?.replicates.length;

  return (
    <div className="doc-toolbar" role="toolbar" aria-label="Project">
      <div className="doc-title" title={status.path ?? "Not saved yet"}>
        <strong>{status.name ?? "Untitled"}</strong>
        {status.dirty && <span className="dirty-dot" aria-label="unsaved changes" title="Unsaved changes" />}
        <span className="faint doc-path">{status.path ?? "not saved"}</span>
      </div>
      <span className="tb-sep" />
      <button className="btn btn-ghost btn-sm" onClick={() => setDialog("new")} title="New project">
        <FilePlus2 size={14} aria-hidden /> New
      </button>
      <button className="btn btn-ghost btn-sm" onClick={() => setDialog("open")} title="Open a project">
        <FolderOpen size={14} aria-hidden /> Open
      </button>
      <button className="btn btn-ghost btn-sm" onClick={() => void saveProject()} title="Save (Ctrl+S)">
        <Save size={14} aria-hidden /> Save
      </button>
      <button className="btn btn-ghost btn-sm" onClick={() => setDialog("saveAs")}>Save as…</button>
      <span className="tb-sep" />
      <button className="btn btn-ghost btn-icon btn-sm" disabled={!status.can_undo} onClick={() => void undo()}
              aria-label={status.undo_label ? `Undo ${status.undo_label}` : "Undo"}
              title={status.undo_label ? `Undo ${status.undo_label} (Ctrl+Z)` : "Nothing to undo"}>
        <Undo2 size={15} />
      </button>
      <button className="btn btn-ghost btn-icon btn-sm" disabled={!status.can_redo} onClick={() => void redo()}
              aria-label={status.redo_label ? `Redo ${status.redo_label}` : "Redo"}
              title={status.redo_label ? `Redo ${status.redo_label} (Ctrl+Y)` : "Nothing to redo"}>
        <Redo2 size={15} />
      </button>
      <span className="tb-sep" />
      <button className="btn btn-primary btn-sm" disabled={!canQuant || running} onClick={() => void runIntegrateJob(true)}
              title="Pick a peak per isomer in every replicate (manual peaks are kept), then integrate">
        <Play size={14} aria-hidden /> {running ? "Running…" : "Pick peaks"}
      </button>
      <button className="btn btn-sm" disabled={!canQuant || running} onClick={() => void runIntegrateJob(false)}
              title="Integrate the current peaks again">
        <Sigma size={14} aria-hidden /> Integrate
      </button>
      <span className="pane-spacer" />
      <details className="menu menu-right">
        <summary className="btn btn-ghost btn-sm"><LayoutPanelLeft size={14} aria-hidden /> Panes</summary>
        <div className="menu-list" role="menu">
          {PANES.map((p) => (
            <button key={p.id} role="menuitem" className="menu-item" onClick={(e) => {
              const api = getDockApi();
              if (api) showPane(api, p.id);
              (e.currentTarget.closest("details") as HTMLDetailsElement | null)?.removeAttribute("open");
            }}>{p.title}</button>
          ))}
          <hr />
          <button role="menuitem" className="menu-item" onClick={(e) => {
            resetLayout();
            (e.currentTarget.closest("details") as HTMLDetailsElement | null)?.removeAttribute("open");
          }}><RotateCcw size={13} aria-hidden /> Reset layout</button>
        </div>
      </details>
      <button className="btn btn-ghost btn-icon btn-sm" aria-label="Close project" title="Close project"
              onClick={() => (status.dirty ? setDialog("close") : void api.post("/project/close", {}).then(() => useDoc.getState().load()))}>
        <X size={15} />
      </button>
    </div>
  );
}

function StartScreen() {
  const setDialog = useDocUi((s) => s.setDialog);
  const hasSession = useStore((s) => s.targets.length > 0);
  const recent = useFetch<{ path: string; name: string; exists: boolean }[]>("recent", (s) => api.get("/project/recent", s));
  return (
    <div className="view">
      <div className="card start-card">
        <Empty icon={<FolderOpen size={26} />} title="No project open">
          <span>
            A project holds targets (peptides, formulas or m/z values with their isomers), the runs to measure
            them in, and a peak per isomer in every run.
          </span>
          <div className="row" style={{ justifyContent: "center", marginTop: 8 }}>
            <button className="btn btn-primary" onClick={() => setDialog("new")}><FilePlus2 size={15} aria-hidden /> New project</button>
            <button className="btn" onClick={() => setDialog("open")}><FolderOpen size={15} aria-hidden /> Open…</button>
            {hasSession && (
              <button className="btn" onClick={() => void importWorkspaceSession()}
                      title="Turn the targets and RT windows of the step-by-step workspace into a project">
                <Import size={15} aria-hidden /> Import workspace
              </button>
            )}
          </div>
        </Empty>
        {!!recent.data?.length && (
          <div className="stack start-recent">
            <span className="faint">Recent projects</span>
            {recent.data.map((r) => (
              <button key={r.path} className="recent-item" disabled={!r.exists} title={r.path}
                      onClick={() => setDialog("open", r.path)}>
                <strong>{r.name}</strong>
                <span className="faint">{r.exists ? r.path : "missing"}</span>
              </button>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
