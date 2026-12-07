import { Database, FlaskConical, FolderKanban, LayoutDashboard, Radar, Settings, Waves } from "lucide-react";

import { useServerState } from "./api/events";
import { JobBar } from "./components/JobBar";
import { Banner } from "./components/ui";
import { useDarkMode } from "./lib/theme";
import { useDoc } from "./doc/docStore";
import { enabledTargets, useReadySamples, useStore, type View } from "./store";
import { DatasetsView } from "./views/DatasetsView";
import { DiscoveryView } from "./views/DiscoveryView";
import { DocumentView } from "./views/document/DocumentView";
import { SettingsView } from "./views/SettingsView";
import { TargetsView } from "./views/TargetsView";
import { WorkspaceView } from "./views/workspace/WorkspaceView";

const STEPS: { view: View; label: string; icon: typeof Database }[] = [
  { view: "datasets", label: "Datasets", icon: Database },
  { view: "targets", label: "Targets", icon: FlaskConical },
  { view: "workspace", label: "Workspace", icon: LayoutDashboard },
];

export function App() {
  useServerState();
  useDarkMode();
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const toast = useStore((s) => s.toast);
  const ready = useReadySamples().length;
  const targets = useStore((s) => s.targets);
  const windows = useStore((s) => s.windows);
  const doc = useDoc((s) => s.status);

  const done: Record<View, boolean> = {
    datasets: ready > 0,
    targets: enabledTargets(targets).length > 0,
    workspace: windows.length >= 2,
    settings: false,
    discovery: false,
    document: false,
  };
  const hint: Partial<Record<View, string>> = {
    datasets: ready ? `${ready} ready` : undefined,
    targets: targets.length ? `${enabledTargets(targets).length}` : undefined,
    workspace: windows.length ? `${windows.length} win` : undefined,
  };

  return (
    <div className="shell">
      <nav className="sidebar" aria-label="Workflow">
        <div className="brand">
          <span className="brand-mark" aria-hidden>
            <Waves size={16} />
          </span>
          LCTIMSpy
        </div>
        <button
          className="nav-item"
          aria-current={view === "document" ? "page" : undefined}
          onClick={() => setView("document")}
          title="Targets, replicates and peaks in one project (Skyline-style)"
        >
          <FolderKanban size={16} aria-hidden style={{ marginLeft: 2, marginRight: 2 }} />
          Project
          {doc.open && <span className="nav-hint">{doc.dirty ? "unsaved" : "open"}</span>}
        </button>
        <div className="nav-section" aria-hidden>Step by step</div>
        {STEPS.map((s, i) => (
          <button
            key={s.view}
            className={`nav-item ${done[s.view] && view !== s.view ? "nav-done" : ""}`}
            aria-current={view === s.view ? "page" : undefined}
            onClick={() => setView(s.view)}
          >
            <span className="nav-step" aria-hidden>
              {i + 1}
            </span>
            {s.label}
            {hint[s.view] && <span className="nav-hint">{hint[s.view]}</span>}
          </button>
        ))}
        <div className="nav-section" aria-hidden>Untargeted</div>
        <button
          className="nav-item"
          aria-current={view === "discovery" ? "page" : undefined}
          onClick={() => setView("discovery")}
        >
          <Radar size={16} aria-hidden style={{ marginLeft: 2, marginRight: 2 }} />
          Isomer discovery
        </button>
        <div className="nav-spacer" />
        <button
          className="nav-item"
          aria-current={view === "settings" ? "page" : undefined}
          onClick={() => setView("settings")}
        >
          <Settings size={16} aria-hidden style={{ marginLeft: 2, marginRight: 2 }} />
          Settings
        </button>
      </nav>
      <main className={`main ${view === "document" ? "main-fill" : ""}`} id="main">
        {view === "document" && <DocumentView />}
        {view === "datasets" && <DatasetsView />}
        {view === "targets" && <TargetsView />}
        {view === "workspace" && <WorkspaceView />}
        {view === "settings" && <SettingsView />}
        {view === "discovery" && <DiscoveryView />}
      </main>
      <JobBar />
      {toast && (
        <div className="toast" role="status" aria-live="polite">
          <Banner kind={toast.kind === "err" ? "err" : "info"} title={toast.kind === "err" ? "Something went wrong" : "Done"}>
            {toast.text}
          </Banner>
        </div>
      )}
    </div>
  );
}
