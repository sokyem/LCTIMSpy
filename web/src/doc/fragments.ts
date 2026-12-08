// Which precursors an "Add fragments" action applies to, and MS1/MS2 transition helpers.

import { displayPrecursor } from "./tree";
import type { Precursor, Project, Transition } from "./types";

/** The selected precursor; that charge state (and adduct) in every isomer; or every precursor of the group. */
export type FragmentScope = "precursor" | "charge" | "group";

export const ION_TYPES = ["a", "b", "c", "x", "y", "z"] as const;
export type IonType = (typeof ION_TYPES)[number];

export interface FragmentRequest {
  precursor_ids: string[];
  ion_types: IonType[];
  charges: number[];
  losses: ("H2O" | "NH3")[];
  level: "ms1" | "ms2";
  min_ordinal: number;
  mz_min: number | null;
  mz_max: number | null;
  above_precursor: boolean;
  replace: boolean;
}

/** Ids of the peptide precursors ``scope`` covers, from the selected node (empty if none). */
export function scopePrecursors(project: Project, nodeId: string | null, scope: FragmentScope): string[] {
  const shown = displayPrecursor(project, nodeId);
  if (!shown) return [];
  const peptides = shown.group.molecules.filter((m) => m.kind === "peptide");
  const own = shown.molecule?.kind === "peptide" ? [shown.precursor.id] : [];
  if (scope === "precursor") return own;
  const out: string[] = [];
  for (const m of peptides)
    for (const p of m.precursors)
      if (scope === "group" || (p.charge === shown.precursor.charge && p.adduct === shown.precursor.adduct)) out.push(p.id);
  return out;
}

/** The transitions a level's chromatograms show. */
export const levelTransitions = (p: Precursor, level: "ms1" | "ms2"): Transition[] => p.transitions.filter((t) => t.level === level);

/** An MS2 isolation window, as the chromatograms endpoint describes it. */
export interface Ms2Window {
  window: number;
  kind: "dia" | "prm";
  isolation_mz: number;
  isolation_width: number;
  mobility_low: number | null;
  mobility_high: number | null;
  target?: string | null;
}

/** "DIA 455.2 ±7.5" (or the prm target's name): the window a tile's MS2 traces come from. */
export function windowLabel(w: Ms2Window): string {
  const iso = `${w.isolation_mz.toFixed(1)} ±${(w.isolation_width / 2).toFixed(1)}`;
  return w.kind === "prm" ? `PRM ${w.target ?? iso}` : `DIA ${iso}`;
}
