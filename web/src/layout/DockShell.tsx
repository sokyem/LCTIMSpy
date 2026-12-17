import "dockview-react/dist/styles/dockview.css";

import {
  type DockviewApi,
  DockviewReact,
  type DockviewReadyEvent,
  type IDockviewHeaderActionsProps,
  type IDockviewPanelProps,
} from "dockview-react";
import { Maximize2, Minimize2 } from "lucide-react";
import { type FunctionComponent, useEffect, useMemo, useState } from "react";

import { useDarkMode } from "../lib/theme";
import { defaultLayout, LAYOUT_KEY, PANES } from "./panes";

let dockApi: DockviewApi | null = null;
/** The dock of the document view, while it is mounted (hotkeys, the Panes menu). */
export const getDockApi = () => dockApi;

function saveLayout(api: DockviewApi) {
  try {
    localStorage.setItem(LAYOUT_KEY, JSON.stringify(api.toJSON()));
  } catch {
    /* not persisted */
  }
}

function restoreLayout(api: DockviewApi): boolean {
  try {
    const raw = localStorage.getItem(LAYOUT_KEY);
    if (!raw) return false;
    api.fromJSON(JSON.parse(raw));
    // A layout from an older version may lack a pane or name one that is gone.
    return api.panels.length > 0 && api.panels.every((p) => PANES.some((d) => d.id === p.id));
  } catch {
    return false;
  }
}

/** Maximise/restore button in each group's tab strip (F11 does the same). */
function GroupActions({ api, containerApi }: IDockviewHeaderActionsProps) {
  const [max, setMax] = useState(api.isMaximized());
  useEffect(() => {
    const d = containerApi.onDidMaximizedGroupChange(() => setMax(api.isMaximized()));
    return () => d.dispose();
  }, [api, containerApi]);
  return (
    <div className="dv-actions">
      <button
        className="btn btn-ghost btn-icon btn-sm"
        aria-label={max ? "Restore pane" : "Maximize pane"}
        title={max ? "Restore (F11)" : "Maximize (F11)"}
        onClick={() => (api.isMaximized() ? api.exitMaximized() : api.maximize())}
      >
        {max ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
      </button>
    </div>
  );
}

export function DockShell() {
  const dark = useDarkMode();
  const components = useMemo(() => {
    const out: Record<string, FunctionComponent<IDockviewPanelProps>> = {};
    for (const p of PANES) {
      const C = p.component;
      out[p.id] = () => <C />;
    }
    return out;
  }, []);
  const theme = useMemo(
    () => ({ name: "lctimspy", className: "dockview-theme-light dv-lctims", colorScheme: dark ? ("dark" as const) : ("light" as const) }),
    [dark],
  );

  useEffect(() => () => {
    dockApi = null;
  }, []);

  const onReady = (e: DockviewReadyEvent) => {
    dockApi = e.api;
    if (!restoreLayout(e.api)) defaultLayout(e.api);
    let timer: ReturnType<typeof setTimeout> | null = null;
    e.api.onDidLayoutChange(() => {
      if (timer) clearTimeout(timer);
      timer = setTimeout(() => saveLayout(e.api), 300);
    });
  };

  return (
    <div className="dock">
      <DockviewReact components={components} onReady={onReady} theme={theme} rightHeaderActionsComponent={GroupActions} />
    </div>
  );
}

/** Put the default layout back and forget the saved one. */
export function resetLayout(): void {
  if (!dockApi) return;
  defaultLayout(dockApi);
  saveLayout(dockApi);
}
