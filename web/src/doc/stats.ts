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

