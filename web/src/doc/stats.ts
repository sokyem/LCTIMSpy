// Small statistics the analysis panes compute from the results rows. Pure, so unit-tested.

import type { PrecursorRow } from "./types";

export interface Summary {
  condition: string;
  moleculeId: string;
  n: number;
  mean: number | null;
  sd: number | null;
  cv: number | null;
}

/** n, mean, SD and CV% per condition and isomer, over the included replicates. */
export function summarize(rows: PrecursorRow[], metric: keyof PrecursorRow, conditions: { id: string | null; name: string }[],
                          moleculeIds: string[]): Summary[] {
  const out: Summary[] = [];
  for (const c of conditions)
    for (const mid of moleculeIds) {
      const v = rows
        .filter((r) => r.condition_id === c.id && r.molecule_id === mid && !r.excluded)
        .map((r) => r[metric] as unknown as number | null)
        .filter((x): x is number => x != null && Number.isFinite(x) && (!metric.endsWith("area") || x > 0));
      const n = v.length;
      const mean = n ? v.reduce((a, b) => a + b, 0) / n : null;
      const sd = n > 1 && mean != null ? Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (n - 1)) : null;
      out.push({ condition: c.name, moleculeId: mid, n, mean, sd, cv: sd != null && mean ? (100 * sd) / Math.abs(mean) : null });
    }
  return out;
}

/** RT resolution from which two peaks count as separated (1.0: ~2% overlap of equal Gaussians). */
export const RS_SEPARATED = 1.0;
export const P_SEPARATED = 0.05;

/** Which dimensions tell a pair apart: chromatography (Rs), mobility (paired t-test on Δ1/K0), both or neither. */
export function separatedBy(r: { resolution_mean: number | null; delta_im_p: number | null }): string {
  const rt = r.resolution_mean != null && r.resolution_mean >= RS_SEPARATED;
  const im = r.delta_im_p != null && r.delta_im_p < P_SEPARATED;
  return rt && im ? "RT and 1/K0" : rt ? "RT" : im ? "1/K0" : "not separated";
}


/** One precursor's comparison of a condition with the control (POST /stats/groups). */
export interface GroupRow {
  group_id: string;
  group: string;
  molecule_id: string;
  molecule: string;
  isomer_label: string | null;
  precursor_id: string;
  charge: number;
  adduct: string;
  control_id: string;
  control: string;
  condition_id: string;
  condition: string;
  n_control: number;
  n_condition: number;
  log2_fc: number | null;
  p_value: number | null;
  anova_p: number | null;
  q_value: number | null;
  neg_log10_p: number | null;
}

export interface Cutoffs {
  /** |log2 fold change| at or above this counts as changed. */
  log2fc: number;
  /** p (or q) below this counts as significant. */
  alpha: number;
  /** Test q (BH-adjusted) instead of p. */
  useQ: boolean;
}

export const DEFAULT_CUTOFFS: Cutoffs = { log2fc: 1, alpha: 0.05, useQ: true };

export type Change = "up" | "down" | "ns";

/** Up or down when both the fold change and the (adjusted) p pass their cutoffs. */
export function classify(r: Pick<GroupRow, "log2_fc" | "p_value" | "q_value">, c: Cutoffs): Change {
  const p = c.useQ ? r.q_value : r.p_value;
  if (r.log2_fc == null || !Number.isFinite(r.log2_fc) || p == null || !Number.isFinite(p)) return "ns";
  if (p >= c.alpha || Math.abs(r.log2_fc) < c.log2fc) return "ns";
  return r.log2_fc > 0 ? "up" : "down";
}

/** −log10 of the p (or q) a volcano plots; null when there is none. */
export function volcanoY(r: Pick<GroupRow, "p_value" | "q_value">, useQ: boolean): number | null {
  const p = useQ ? r.q_value : r.p_value;
  return p != null && Number.isFinite(p) && p > 0 ? -Math.log10(p) : null;
}
