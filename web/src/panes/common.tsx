// What the analysis panes share: the precursor and replicate in view, the
// peaks of that peak set, isomer colours, and the empty states.

import { LineChart } from "lucide-react";
import { useMemo } from "react";

import { api } from "../api/client";
import { Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { findPeak } from "../doc/peaks";
import type { GroupRow } from "../doc/stats";
import { displayPrecursor } from "../doc/tree";
import { type Condition, type IsomerGroup, type Peak, peaksetKey, type Project } from "../doc/types";
import { seriesColor } from "../lib/palette";
import { useFetch } from "../lib/useFetch";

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

export const NORMALIZATIONS = [
  { value: "none", label: "None", title: "Areas as integrated" },
  { value: "median", label: "Median", title: "Each replicate's median log2 area moved to the overall median" },
  { value: "total", label: "Total area", title: "Each replicate's summed area scaled to the mean sum" },
] as const;

/** The project's area normalisation (a settings edit, undoable); feeds "Normalized area". */
export function NormalizationSelect() {
  const value = useDoc((s) => (s.project?.settings.normalization as string | undefined) ?? "none");
  const edit = useDoc((s) => s.edit);
  const def = NORMALIZATIONS.find((n) => n.value === value);
  return (
    <label className="row" style={{ gap: 6 }} title={def?.title}>
      <span className="faint">Normalization</span>
      <select className="input input-sm" aria-label="Normalization" value={value}
              onChange={(e) => void edit([{ op: "settings", value: { normalization: e.target.value } }], "Change normalization")}>
        {NORMALIZATIONS.map((n) => <option key={n.value} value={n.value} title={n.title}>{n.label}</option>)}
      </select>
    </label>
  );
}

export type GroupMetric = "normalized_area" | "total_area" | "apex_rt" | "mean_im" | "ccs";
export const GROUP_METRICS: GroupMetric[] = ["normalized_area", "total_area", "apex_rt", "mean_im", "ccs"];

/** The control the panes compare against: the chosen one if it still exists, else the project's. */
export function controlOf(project: Project | null, chosen: string | null): Condition | null {
  if (!project) return null;
  return project.conditions.find((c) => c.id === chosen) ?? project.conditions.find((c) => c.is_control) ?? project.conditions[0] ?? null;
}

/** Conditions that hold at least one replicate: a comparison needs two of them. */
export function usedConditions(project: Project | null): Condition[] {
  if (!project) return [];
  const used = new Set(project.replicates.map((r) => r.condition_id));
  return project.conditions.filter((c) => used.has(c.id));
}

/** Every condition against the control, per precursor (POST /stats/groups), refetched as results change. */
export function useGroupStats(metric: GroupMetric | null, controlId: string | null) {
  const project = useDoc((s) => s.project);
  const rev = useDoc((s) => s.status.rev);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const ready = project != null && metric != null && usedConditions(project).length >= 2;
  return useFetch<{ rows: GroupRow[] }>(
    ready ? `${rev}|${resultsVersion}|${metric}|${controlId}` : null,
    (signal) => api.post("/stats/groups", { metric, control_id: controlId }, signal),
    150,
  );
}
