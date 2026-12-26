import { Database, Dna, FolderKanban, Radar, Settings, Waves } from "lucide-react";

import { useServerState } from "./api/events";
import { JobBar } from "./components/JobBar";
import { Banner } from "./components/ui";
import { useDarkMode } from "./lib/theme";
import { useDoc } from "./doc/docStore";
import { useReadySamples, useStore } from "./store";
import { DatasetsView } from "./views/DatasetsView";
import { DiscoveryView } from "./views/DiscoveryView";
import { DocumentView } from "./views/document/DocumentView";
import { IsoformsView } from "./views/isoforms/IsoformsView";
import { SettingsView } from "./views/SettingsView";

export function App() {
  useServerState();
  useDarkMode();
  const view = useStore((s) => s.view);
  const setView = useStore((s) => s.setView);
  const toast = useStore((s) => s.toast);
  const ready = useReadySamples().length;
  const doc = useDoc((s) => s.status);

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
        <button
          className="nav-item"
          aria-current={view === "isoforms" ? "page" : undefined}
          onClick={() => setView("isoforms")}
          title="Type a peptide sequence: find its isomers, compare their MS/MS, localise the site, make figures"
        >
          <Dna size={16} aria-hidden style={{ marginLeft: 2, marginRight: 2 }} />
          Sequence → isomers
        </button>
        <button
          className="nav-item"
          aria-current={view === "datasets" ? "page" : undefined}
          onClick={() => setView("datasets")}
          title="Register and extract runs"
        >
          <Database size={16} aria-hidden style={{ marginLeft: 2, marginRight: 2 }} />
          Datasets
          {ready > 0 && <span className="nav-hint">{ready} ready</span>}
        </button>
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
        {view === "isoforms" && <IsoformsView />}
        {view === "datasets" && <DatasetsView />}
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
