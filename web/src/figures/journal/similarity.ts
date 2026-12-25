// MS/MS similarity between isomer peaks as a matrix: diagonal cells are the median
// cosine of a peak's own replicate spectra, off-diagonal cells the median cosine across
// two peaks' spectra; * marks pairs whose cross similarity is lower than within (p < 0.05).

import { luminance, rampColor, STYLE } from "./journal";
import { CAP, type PanelBuilder } from "./plot";
import { type Prim, type Run, runs, runsWidth } from "./scene";

export interface SimilarityPair {
  a: string;
  b: string;
  cosine: number | null;
  cross_median: number | null;
  p: number | null;
  distinct: boolean | null;
}

export interface SimilarityInput {
  title: string;
  peaks: { molecule_id: string; label: string }[];
  within: Record<string, number | null>;
  pairs: SimilarityPair[];
}

export function similarityValue(input: SimilarityInput, a: string, b: string): { v: number | null; star: boolean; p: number | null } {
  if (a === b) return { v: input.within[a] ?? null, star: false, p: null };
  const pr = input.pairs.find((p) => (p.a === a && p.b === b) || (p.a === b && p.b === a));
  if (!pr) return { v: null, star: false, p: null };
  return { v: pr.cross_median ?? pr.cosine, star: pr.distinct === true, p: pr.p };
}

export function similarityPanel(input: SimilarityInput): PanelBuilder {
  return (width, height) => {
    const ids = input.peaks.map((p) => p.molecule_id);
    const n = Math.max(1, ids.length);
    const vals = ids.flatMap((a) => ids.map((b) => similarityValue(input, a, b).v)).filter((v): v is number => v != null && Number.isFinite(v));
    const lo = Math.min(0.5, ...vals.map((v) => Math.floor(v * 10) / 10));
    const labelW = Math.max(...input.peaks.map((p) => runsWidth(runs(p.label), STYLE.text)), 0) + 3;
    const barW = 4;
    const barTextW = runsWidth(runs("1.00"), STYLE.text) + 3;
    const top = CAP + 4;
    const avail = Math.min(width - labelW - barW - barTextW - 10, height - top - 3);
    const cell = Math.max(8, Math.min(28, avail / n));
    const x0 = labelW;
    const y0 = top;
    const items: Prim[] = [];
    const rows: (string | number | boolean | null)[][] = [];
    ids.forEach((a, i) => {
      ids.forEach((b, j) => {
        const { v, star, p } = similarityValue(input, a, b);
        const x = x0 + j * cell;
        const y = y0 + i * cell;
        const fill = v == null ? STYLE.wash : rampColor((v - lo) / (1 - lo || 1));
        items.push({ t: "rect", x, y, w: cell, h: cell, fill, stroke: "#ffffff", sw: STYLE.axis });
        if (v == null && cell >= 14) {
          items.push({ t: "text", x: x + cell / 2, y: y + cell / 2 + CAP / 2, runs: runs("n/a"), size: STYLE.small, anchor: "middle", fill: STYLE.muted });
        }
        if (v != null && cell >= 14) {
          const ink = luminance(fill) < 0.3 ? "#ffffff" : STYLE.ink;
          const r: Run[] = [{ s: v.toFixed(2) }];
          if (star) r.push({ s: "*" });
          items.push({ t: "text", x: x + cell / 2, y: y + cell / 2 + CAP / 2, runs: r, size: cell >= 18 ? STYLE.text : STYLE.small, anchor: "middle", fill: ink });
        }
        if (j >= i) rows.push([input.peaks[i].label, input.peaks[j].label, v, i === j ? "within" : "across", p, star]);
      });
      items.push({ t: "text", x: x0 - 2, y: y0 + i * cell + cell / 2 + CAP / 2, runs: runs(input.peaks[i].label), size: STYLE.text, anchor: "end" });
      items.push({ t: "text", x: x0 + i * cell + cell / 2, y: y0 - 2, runs: runs(input.peaks[i].label), size: STYLE.text, anchor: "middle" });
    });
    // Colour bar with its range.
    const bx = x0 + n * cell + 6;
    const steps = 24;
    const bh = n * cell;
    for (let k = 0; k < steps; k++) {
      items.push({ t: "rect", x: bx, y: y0 + (bh * k) / steps, w: barW, h: bh / steps + 0.2, fill: rampColor(1 - k / (steps - 1)) });
    }
    items.push({ t: "text", x: bx + barW + 1.5, y: y0 + CAP, runs: runs("1.00"), size: STYLE.text });
    items.push({ t: "text", x: bx + barW + 1.5, y: y0 + bh, runs: runs(lo.toFixed(2)), size: STYLE.text });
    items.push({ t: "text", x: bx + barW + 1.5, y: y0 + bh / 2 + CAP / 2, runs: runs("cos"), size: STYLE.text });
    return {
      kind: "similarity", title: input.title, width, height, items, notes: cell < 14 ? ["cells too small for their values; see the source data"] : [],
      data: [{ name: "msms_similarity", columns: ["peak_a", "peak_b", "median_cosine", "comparison", "p_cross_lower", "distinct"], rows }],
    };
  };
}
