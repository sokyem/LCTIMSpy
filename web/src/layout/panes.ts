import type { DockviewApi } from "dockview-react";
import type { FunctionComponent } from "react";

import { ChromatogramTilesPane } from "../panes/ChromatogramTiles";
import { ConditionBoxesPane } from "../panes/ConditionBoxes";
import { GroupComparisonPane } from "../panes/GroupComparison";
import { IsomerSummaryPane } from "../panes/IsomerSummary";
import { IsotopesPane } from "../panes/Isotopes";
import { MobilogramPane } from "../panes/Mobilogram";
import { MsmsPane } from "../panes/Msms";
import { MzMobilityMapPane } from "../panes/MzMobilityMap";
import { PeakMapPane } from "../panes/PeakMap";
import { ReplicateComparisonPane } from "../panes/ReplicateComparison";
import { ReplicatesPane } from "../panes/Replicates";
import { ResultsGridPane } from "../panes/ResultsGrid";
import { SpectrumPane } from "../panes/Spectrum";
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
  { id: "peakmap", title: "RT × 1/K0", component: PeakMapPane },
  { id: "mobilogram", title: "Mobilogram", component: MobilogramPane },
  { id: "isotopes", title: "Isotopes", component: IsotopesPane },
  { id: "spectrum", title: "Spectrum", component: SpectrumPane },
  { id: "msms", title: "MS/MS", component: MsmsPane },
  { id: "mzmap", title: "m/z × 1/K0", component: MzMobilityMapPane },
  { id: "compare", title: "Replicate comparison", component: ReplicateComparisonPane },
  { id: "boxes", title: "Per condition", component: ConditionBoxesPane },
  { id: "volcano", title: "Group comparison", component: GroupComparisonPane },
  { id: "isomers", title: "Isomers", component: IsomerSummaryPane },
  { id: "results", title: "Results", component: ResultsGridPane },
];

// v4: the MS/MS pane (an older layout would hide it).
export const LAYOUT_KEY = "lctimspy-layout-v4";

const add = (api: DockviewApi, id: string, position?: { referencePanel: string; direction: "left" | "right" | "above" | "below" | "within" },
             size?: { initialWidth?: number; initialHeight?: number }) => {
  const def = PANES.find((p) => p.id === id)!;
  api.addPanel({ id, component: id, title: def.title, ...(position ? { position } : {}), ...size });
};

/**
 * Targets and replicates on the left; chromatograms in the middle (tabbed with
 * the replicate, condition and group comparisons and the MS/MS) with the results below; the
 * selected peak's mobility views on the right.
 */
export function defaultLayout(api: DockviewApi): void {
  api.clear();
  add(api, "chromatograms");
  add(api, "compare", { referencePanel: "chromatograms", direction: "within" });
  add(api, "boxes", { referencePanel: "chromatograms", direction: "within" });
  add(api, "volcano", { referencePanel: "chromatograms", direction: "within" });
  add(api, "msms", { referencePanel: "chromatograms", direction: "within" });
  add(api, "targets", { referencePanel: "chromatograms", direction: "left" }, { initialWidth: 300 });
  add(api, "replicates", { referencePanel: "targets", direction: "below" }, { initialHeight: 240 });
  add(api, "peakmap", { referencePanel: "chromatograms", direction: "right" }, { initialWidth: 400 });
  add(api, "mzmap", { referencePanel: "peakmap", direction: "within" });
  add(api, "mobilogram", { referencePanel: "peakmap", direction: "below" });
  add(api, "isotopes", { referencePanel: "mobilogram", direction: "within" });
  add(api, "spectrum", { referencePanel: "mobilogram", direction: "within" });
  add(api, "results", { referencePanel: "chromatograms", direction: "below" }, { initialHeight: 240 });
  add(api, "isomers", { referencePanel: "results", direction: "within" });
  for (const id of ["chromatograms", "peakmap", "mobilogram", "results"]) api.getPanel(id)?.api.setActive();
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
