// What the analysis panes share: the precursor and replicate in view, the
// peaks of that peak set, isomer colours, and the empty states.

import { LineChart } from "lucide-react";
import { useMemo } from "react";

import { Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { findPeak } from "../doc/peaks";
import { displayPrecursor } from "../doc/tree";
import { type IsomerGroup, type Peak, peaksetKey } from "../doc/types";
import { seriesColor } from "../lib/palette";

/** The precursor the selected tree node shows, the selected replicate, and its peak set. */
export function useFocus() {
  const project = useDoc((s) => s.project);
  const selection = useDoc((s) => s.selection);
  return useMemo(() => {
    const shown = project ? displayPrecursor(project, selection.nodeId) : null;
    const replicate = project?.replicates.find((r) => r.id === selection.replicateId) ?? null;
    const key = shown && replicate ? peaksetKey(shown.group.id, shown.precursor, replicate.id) : null;
    const peaks: Peak[] = (key && project?.peaksets[key]) || [];
    const selected = project ? findPeak(project, selection.peakId) : null;
    // The isomer the panes act on: the selected peak's, else the selected molecule, else the first.
    const isomerId =
      (selected && selected.key === key ? selected.peak.molecule_id : null) ??
      shown?.molecule?.id ?? shown?.group.molecules[0]?.id ?? null;
    return { project, shown, replicate, key, peaks, isomerId, selectedPeakId: selection.peakId };
  }, [project, selection]);
}

/** An isomer's colour (comparison views: colour = isomer). */
export function isomerColor(group: IsomerGroup, moleculeId: string | null, dark: boolean): string {
  const i = group.molecules.findIndex((m) => m.id === moleculeId);
  const m = group.molecules[i];
  return seriesColor(m?.slot ?? i, dark) ?? "var(--text-faint)";
}

export function isomerName(group: IsomerGroup, moleculeId: string | null): string {
  const m = group.molecules.find((x) => x.id === moleculeId);
  return m ? m.isomer_label || m.name : "peak";
}

export function isomerIndex(group: IsomerGroup, moleculeId: string | null): number {
  return Math.max(0, group.molecules.findIndex((m) => m.id === moleculeId));
}

export function SelectTarget({ what = "this view" }: { what?: string }) {
  return (
    <div className="pane">
      <Empty icon={<LineChart size={22} />} title="Select a target">
        <span>Choose a molecule or precursor in the Targets pane to see {what}.</span>
      </Empty>
    </div>
  );
}

export function SelectReplicate({ what }: { what: string }) {
  return (
    <Empty icon={<LineChart size={22} />} title="Select a replicate">
      <span>Pick a replicate (click a tile, or Alt+→) to see {what}.</span>
    </Empty>
  );
}
