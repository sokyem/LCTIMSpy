import type { DockviewApi } from "dockview-react";
import type { FunctionComponent } from "react";

import { ChromatogramTilesPane } from "../panes/ChromatogramTiles";
import { ReplicatesPane } from "../panes/Replicates";
import { ResultsGridPane } from "../panes/ResultsGrid";
import { TargetTreePane } from "../panes/TargetTree";

export interface PaneDef {
  id: string;
  title: string;
  component: FunctionComponent;
}

/** Every pane the document view offers; a pane's id is also its dockview component name. */
export const PANES: PaneDef[] = [
  { id: "targets", title: "Targets", component: TargetTreePane },
  { id: "replicates", title: "Replicates", component: ReplicatesPane },
  { id: "chromatograms", title: "Chromatograms", component: ChromatogramTilesPane },
  { id: "results", title: "Results", component: ResultsGridPane },
];

export const LAYOUT_KEY = "lctimspy-layout-v1";

/** Targets and replicates on the left, chromatograms in the middle, results below. */
export function defaultLayout(api: DockviewApi): void {
  api.clear();
  api.addPanel({ id: "chromatograms", component: "chromatograms", title: "Chromatograms" });
  api.addPanel({ id: "targets", component: "targets", title: "Targets",
                 position: { referencePanel: "chromatograms", direction: "left" }, initialWidth: 320 });
  api.addPanel({ id: "replicates", component: "replicates", title: "Replicates",
                 position: { referencePanel: "targets", direction: "below" }, initialHeight: 240 });
  api.addPanel({ id: "results", component: "results", title: "Results",
                 position: { referencePanel: "chromatograms", direction: "below" }, initialHeight: 260 });
  api.getPanel("chromatograms")?.api.setActive();
}

/** Show a pane: focus it if it is open, else add it as a tab next to the active one. */
export function showPane(api: DockviewApi, id: string): void {
  const existing = api.getPanel(id);
  if (existing) {
    existing.api.setActive();
    return;
  }
  const def = PANES.find((p) => p.id === id);
  if (!def) return;
  const ref = api.activePanel;
  api.addPanel({ id, component: id, title: def.title, ...(ref ? { position: { referencePanel: ref.id, direction: "within" } } : {}) });
}
