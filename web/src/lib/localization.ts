// Pure helpers for the isomerized-site views of a discovery candidate (unit-tested).

import type { CidTims, FragmentChange, LadderSegment, Localization } from "../api/client";

/** Segments a site can sit in (not the terminal-modification pseudo segments). */
export function siteSegments(loc: Localization): { index: number; seg: LadderSegment }[] {
  return loc.segments
    .map((seg, index) => ({ index, seg }))
    .filter(({ seg }) => seg.kind === "residue" || seg.kind === "pair" || seg.kind === "gap");
}

/** The bracket's span in prefix mass (Da from the N-terminus), or null. */
export function bracketSpan(loc: Localization): [number, number] | null {
  if (!loc.bracket || !loc.bracket.segments.length) return null;
  const segs = loc.bracket.segments.map((k) => loc.segments[k]);
  return [Math.min(...segs.map((s) => s.start)), Math.max(...segs.map((s) => s.end))];
}

/** Ladder fragments as plot points along the peptide: x = cleavage position (prefix mass). */
export function ratioPoints(loc: Localization): { series: "b" | "y"; x: number[]; y: number[]; text: string[]; changed: boolean[] }[] {
  return (["b", "y"] as const).map((series) => {
    const f = loc.fragments.filter((x) => x.series === series).sort((a, b) => a.prefix - b.prefix);
    return {
      series,
      x: f.map((x) => x.prefix),
      y: f.map((x) => x.log2_ratio),
      text: f.map((x) => `${x.label} · m/z ${x.mz.toFixed(4)}${x.contains_best ? " · contains the best site" : ""}`),
      changed: f.map((x) => x.changed),
    };
  });
}

/** Segment midpoints and labels, for the residue axis under the ratio plot. */
export function residueTicks(loc: Localization): { pos: number; text: string }[] {
  return siteSegments(loc).map(({ seg }) => ({ pos: (seg.start + seg.end) / 2, text: seg.label }));
}

export const CONFIDENCE_BADGE: Record<string, string> = {
  high: "badge-ok",
  moderate: "badge-info",
  low: "badge-warn",
  "not localisable": "badge",
};

export const CID_BADGE: Record<string, string> = {
  supports: "badge-ok",
  contradicts: "badge-err",
  inconclusive: "badge-warn",
  "not found": "badge",
  "not assessed": "badge",
};

function cell(v: unknown): string {
  if (v == null) return "";
  const s = typeof v === "number" ? (Number.isFinite(v) ? String(v) : "") : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** One CSV row per fragment: the DDA comparison, its ladder position and the CID-TIMS verdict. */
export function localizationCsv(changes: FragmentChange[], loc: Localization | null | undefined, cid: CidTims | null | undefined): string {
  const ladder = new Map((loc?.fragments ?? []).map((f) => [f.index, f]));
  const tol = (mz: number) => Math.max(mz * 20e-6, 0.005);
  const header = ["mz", "charge", "rel_a", "rel_b", "log2_b_over_a", "q", "presence", "changed", "ion", "prefix_mass",
                  "contains_best_site", "cid_verdict", "cid_delta_mobility", "cid_rel_diff_pct", "cid_delta_ccs"];
  const rows = changes.map((c, i) => {
    const l = ladder.get(i);
    const f = cid?.fragments.find((x) => Math.abs(x.mz - c.mz) <= tol(c.mz));
    return [c.mz, c.charge, c.rel_a, c.rel_b, c.log2_ratio, c.q, c.presence, c.changed, l?.label, l?.prefix,
            l?.contains_best, f?.verdict, f?.delta_mobility, f?.rel_diff_pct, f?.delta_ccs].map(cell).join(",");
  });
  return [header.join(","), ...rows].join("\n") + "\n";
}
