import { describe, expect, it } from "vitest";

import type { CidTims, FragmentChange, LadderSegment, Localization } from "../api/client";
import { bracketSpan, localizationCsv, ratioPoints, residueTicks, siteSegments } from "./localization";

function seg(start: number, end: number, label: string, kind: LadderSegment["kind"] = "residue", posterior = 0): LadderSegment {
  return { start, end, kind, residues: [label], n_residues: 1, label, posterior, allowed: true };
}

// G V D A: prefix masses 0 | 57.02 | 156.09 | 271.12 | 342.16, plus an empty C-term segment.
const LOC: Localization = {
  mode: "isoasp",
  mode_reason: "Asn/Asp family in MS1",
  segments: [
    seg(0, 0, "N-term", "n-term"),
    seg(0, 57.02, "G"),
    seg(57.02, 156.09, "V", "residue", 0.1),
    seg(156.09, 271.12, "D", "residue", 0.85),
    seg(271.12, 342.16, "A", "residue", 0.05),
    seg(342.16, 342.16, "C-term", "c-term"),
  ],
  fragments: [
    { index: 2, mz: 400.2, series: "y", prefix: 156.09, log2_ratio: 1.4, se: 0.2, changed: true, label: "y2", contains_best: true },
    { index: 0, mz: 157.1, series: "b", prefix: 156.09, log2_ratio: 0.05, se: 0.2, changed: false, label: "b2" },
    { index: 1, mz: 58.03, series: "b", prefix: 57.02, log2_ratio: -0.1, se: 0.2, changed: false, label: "b1" },
  ],
  bracket: { segments: [3, 2], posterior: 0.95, residue_index: [2, 3], label: "V–D" },
  best_segment: 3,
  residues: ["D"],
  evidence_log_lr: 5.2,
  confidence: "moderate",
  notes: [],
  ladder: { sequence: "GVDA", tags: ["GVDA"], coverage: 1, complementary_fraction: 0.5, source: "spectrum graph" },
  denovo: null,
};

describe("site helpers", () => {
  it("keeps only segments a site can sit in", () => {
    expect(siteSegments(LOC).map((s) => s.index)).toEqual([1, 2, 3, 4]);
  });

  it("spans the bracket in prefix mass whatever the segment order", () => {
    expect(bracketSpan(LOC)).toEqual([57.02, 271.12]);
    expect(bracketSpan({ ...LOC, bracket: null })).toBeNull();
    expect(bracketSpan({ ...LOC, bracket: { ...LOC.bracket!, segments: [] } })).toBeNull();
  });

  it("splits ladder fragments into b and y series sorted along the peptide", () => {
    const [b, y] = ratioPoints(LOC);
    expect(b.series).toBe("b");
    expect(b.x).toEqual([57.02, 156.09]);
    expect(b.changed).toEqual([false, false]);
    expect(y.y).toEqual([1.4]);
    expect(y.text[0]).toContain("contains the best site");
  });

  it("puts residue ticks at segment midpoints", () => {
    expect(residueTicks(LOC)[0]).toEqual({ pos: 28.51, text: "G" });
    expect(residueTicks(LOC)).toHaveLength(4);
  });
});

describe("localizationCsv", () => {
  const change = (mz: number, extra: Partial<FragmentChange> = {}): FragmentChange => ({
    mz, charge: 1, rel_a: 0.1, rel_b: 0.2, log2_ratio: 1, se: 0.2, p: 0.01, q: 0.02,
    presence_a: 1, presence_b: 1, presence: "both", changed: true, ...extra,
  });
  const cid: CidTims = {
    dataset_id: "cid", rt_map: null, verdict: "supports", notes: [],
    fragments: [{
      mz: 400.2001, charge: 1, series: "y", label: "y2", prefix: 156.09, contains_site: true, changed_in_dda: true,
      coelution: 0.97, mobility_a: 0.73, mobility_b: 0.74, delta_mobility: 0.01, rel_diff_pct: 1.37,
      ccs_a: null, ccs_b: null, delta_ccs: 3.2, n_populations: null, verdict: "differs",
    }],
  };

  it("joins the ladder by fragment index and the CID verdict by m/z", () => {
    const csv = localizationCsv([change(157.1), change(58.03), change(400.2)], LOC, cid);
    const lines = csv.trim().split("\n");
    expect(lines).toHaveLength(4);
    expect(lines[0].split(",")).toContain("cid_verdict");
    expect(lines[3]).toContain("y2");
    expect(lines[3]).toContain("differs");
    expect(lines[1]).toContain("b2");
    expect(lines[1]).not.toContain("differs");
  });

  it("leaves non-finite and missing values empty and quotes text with commas", () => {
    const csv = localizationCsv([change(500, { log2_ratio: null, q: Number.NaN, presence: "B only" })], null, null);
    const row = csv.trim().split("\n")[1].split(",");
    expect(row[4]).toBe("");
    expect(row[5]).toBe("");
    expect(row[6]).toBe("B only");
    expect(localizationCsv([], null, null)).toMatch(/^mz,charge/);
  });
});
