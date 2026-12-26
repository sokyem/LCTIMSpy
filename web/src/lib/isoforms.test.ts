import { describe, expect, it } from "vitest";

import type { IsomerGroup, Molecule, PrecursorRow } from "../doc/types";
import { compose, figureHeightMm } from "../figures/journal/compose";
import { annotation, CID, eic, LOC, mob, SIM } from "../figures/journal/fixtures";
import { MAX_HEIGHT_MM, PEAK_COLORS, STYLE } from "../figures/journal/journal";
import {
  availablePanels,
  DEFAULT_PANELS,
  defaultSelection,
  eicData,
  type FigureData,
  figureRows,
  type IsoformPreview,
  mobilogramData,
  PANELS,
  parseCharges,
  reportCsv,
  selectedCount,
  sequenceLines,
  shiftCandidates,
  type SiteResult,
} from "./isoforms";

const mol = (id: string, label: string): Molecule => ({
  id, kind: "peptide", name: `VYPNGAGVDK deamidated ${label}`, sequence: "VYPDGAGVDK", formula: null, neutral_mass: null,
  isomer_label: label, expected_rt: null, slot: null,
  precursors: [{ id: `${id}-z2`, charge: 2, adduct: "[M+2H]", mz: 517.76, charge_assumed: false, expected_im: null, expected_ccs: null, transitions: [] }],
});

const GROUP: IsomerGroup = {
  id: "g1", label: "VYPNGAGVDK · deamidated (+0.984 Da)",
  molecules: [mol("m1", "P1"), mol("m2", "P2"), mol("m3", "P3")],
  origin: { sequence: "VYPNGAGVDK", key: "deamidated", kind: "deamidated", delta: 0.984,
            forms: [{ kind: "deamidated", sequence: "VYPDGAGVDK", position: 4, residue: "N", label: "N4→D/isoD" }] },
};

const RESULT: SiteResult = {
  group_id: "g1", label: GROUP.label, charge: 2, precursor_mz: 517.76, reference: "m1", mode: "isoasp", mode_reason: "", notes: [], stale: false,
  peaks: ["m1", "m2", "m3"].map((m, i) => ({ molecule_id: m, label: `P${i + 1}`, sequence: "VYPDGAGVDK", n_spectra: 4, n_used: 3, intensity: 1e5,
                                            best: { replicate_id: "r0", spectrum_id: 10 + i } })),
  similarity: { within: SIM.within, pairs: SIM.pairs },
  shift_site: { m2: { candidates: [{ position: 4, sequence: "VYPDGAGVDK", label: "N4→D/isoD", n_ions: 6, score: 9, posterior: 0.97, matched: [] },
                                   { position: 9, sequence: "VYPNGAGVDD", label: "N9→D", n_ions: 6, score: 1, posterior: 0.03, matched: [] }],
                      best: 4, posterior: 0.97, spectra_agree: 1, n_spectra: 3, notes: [] } },
  comparisons: [{ reference: "m1", other: "m2", fragment_changes: [], fragment_summary: {} as SiteResult["comparisons"][0]["fragment_summary"],
                  localization: LOC, cid_tims: [CID] }],
};

function data(): FigureData {
  return {
    group: GROUP, result: RESULT, comparison: RESULT.comparisons[0], shiftMolecule: "m2",
    eic: eicData([{ label: "deamidated", ...eic(2.8, 3e6), own: true }],
                 [{ molecule_id: "m2", rt_start: 3.2, rt_end: 3.4 }, { molecule_id: "m1", rt_start: 2.7, rt_end: 2.9 }], GROUP),
    mobilograms: mobilogramData([{ molecule_id: "m1", mobility: mob(0.85, 0.85).a.x, intensity: mob(0.85, 0.85).a.y }], GROUP),
    mirror: { top: annotation(0), topName: "P1 · RT 2.80 min", bottom: annotation(1), bottomName: "P2 · RT 3.30 min" },
  };
}

describe("sequence input", () => {
  it("reads charges and sequence lines", () => {
    expect(parseCharges("2+, 3+ 3")).toEqual([2, 3]);
    expect(parseCharges("0 9")).toBeNull();
    expect(sequenceLines("VYPNGAGVDK 2+\n\n# note\r\n  PEPTIDE ")).toEqual(["VYPNGAGVDK 2+", "PEPTIDE"]);
  });

  it("starts from the preview's kept peaks", () => {
    const g = (key: string, kept: boolean[]) => ({ key, peaks: kept.map((k, i) => ({ id: `P${i + 1}`, kept: k })) });
    const p = { preview_id: "x", runs: [], sequences: [{ groups: [g("native", [true, false]), g("deamidated", [true, true])] }] } as unknown as IsoformPreview;
    const sel = defaultSelection(p);
    expect(sel).toEqual({ "0/native": ["P1"], "0/deamidated": ["P1", "P2"] });
    expect(selectedCount(sel)).toBe(3);
  });
});

describe("figure data", () => {
  it("colours EIC regions by peak and keeps the family's traces grey and dashed", () => {
    const d = eicData([{ label: "native", x: [1], y: [1], own: false }, { label: "deamidated", x: [1], y: [1], own: true }],
                      [{ molecule_id: "m2", rt_start: 3, rt_end: 3.2 }, { molecule_id: "m1", rt_start: 2, rt_end: 2.2 },
                       { molecule_id: "m3", rt_start: 4, rt_end: 4.2, excluded: true }, { molecule_id: null, rt_start: 5, rt_end: 5.1 }], GROUP);
    expect(d.series.map((s) => [s.color, !!s.dash])).toEqual([[STYLE.muted, true], [STYLE.ink, false]]);
    expect(d.regions.map((r) => [r.label, r.color])).toEqual([["P1", PEAK_COLORS[0]], ["P2", PEAK_COLORS[1]]]);
  });

  it("names mass-shift candidates by the typed residue", () => {
    expect(shiftCandidates(GROUP, RESULT.shift_site.m2)).toEqual([{ position: 4, residue: "N", posterior: 0.97 }, { position: 9, residue: null, posterior: 0.03 }]);
  });

  it("offers only panels it has data for", () => {
    expect([...availablePanels(data())].sort()).toEqual(PANELS.map((p) => p.id).sort());
    const bare: FigureData = { group: GROUP, result: null, comparison: null, shiftMolecule: null, eic: null, mobilograms: null, mirror: null };
    expect(availablePanels(bare).size).toBe(0);
  });
});

describe("figure layout", () => {
  it("pairs the small panels at double-column width and stacks them at single column", () => {
    const wide = figureRows(DEFAULT_PANELS, data(), 183);
    expect(wide.map((r) => r.length)).toEqual([1, 1, 2, 2]);
    expect(wide[2][0].heightMm).toBe(wide[2][1].heightMm);
    expect(figureRows(DEFAULT_PANELS, data(), 89).every((r) => r.length === 1)).toBe(true);
  });

  it("composes the default figure within the journal rules at 183 mm", () => {
    const fig = compose({ widthMm: 183, rows: figureRows(DEFAULT_PANELS, data(), 183) });
    expect(fig.issues).toEqual([]);
    expect(fig.panels.map((p) => p.letter)).toEqual(["a", "b", "c", "d", "e", "f"]);
    expect(figureHeightMm(fig)).toBeLessThanOrEqual(MAX_HEIGHT_MM);
  });

  it("fits the default figure at single column too", () => {
    const fig = compose({ widthMm: 89, rows: figureRows(DEFAULT_PANELS, data(), 89) });
    expect(fig.issues).toEqual([]);
    expect(figureHeightMm(fig)).toBeLessThanOrEqual(MAX_HEIGHT_MM);
  });

  it("refuses every panel stacked at single column (too tall)", () => {
    const fig = compose({ widthMm: 89, rows: figureRows(PANELS.map((p) => p.id), data(), 89) });
    expect(fig.issues.some((i) => i.rule === "height")).toBe(true);
  });

  it("draws each panel on its own without issues at 89 mm", () => {
    for (const p of PANELS) {
      const rows = figureRows([p.id], data(), 89);
      const fig = compose({ widthMm: 89, rows, letters: false });
      expect(fig.issues, p.id).toEqual([]);
      expect(fig.panels[0].letter).toBeNull();
    }
  });
});

describe("report CSV", () => {
  it("has one row per peak with its sites and the CID-TIMS verdict", () => {
    const row = (molecule_id: string, rt: number): PrecursorRow => ({
      group_id: "g1", group: GROUP.label, molecule_id, molecule: molecule_id, isomer_label: null, precursor_id: `${molecule_id}-z2`, charge: 2,
      adduct: "[M+2H]", mz: 517.76, replicate_id: "r0", replicate: "Run 1", condition_id: null, condition: null, peak_id: "k", peak_source: "auto",
      excluded: false, total_area: 1000, height: 10, idotp: 0.99, ppm_error: 1, apex_rt: rt, fwhm: 0.05, mean_im: 0.85, apex_im: 0.85, ccs: 410,
      rank: 1, truncated: false, normalized_area: null,
    });
    const csv = reportCsv([GROUP], { g1: RESULT }, [row("m1", 2.8), row("m2", 3.3)]).trim().split("\n");
    expect(csv).toHaveLength(4);
    const head = csv[0].split(",");
    const p2 = Object.fromEntries(head.map((h, i) => [h, csv[2].split(",")[i]]));
    expect(p2.peak).toBe("P2");
    expect(p2.rt_min).toBe("3.3");
    expect(p2.mass_shift_site).toBe("N4→D/isoD");
    expect(p2.compared_to).toBe("P1");
    expect(p2.isomer_site).toBe("N4");
    expect(p2.cid_tims_verdict).toBe("supports");
    expect(p2.note).toContain("putative");
    expect(csv[1]).toContain("(reference)");
    // The group label has a comma-free "·"; a label with a comma is quoted.
    expect(reportCsv([{ ...GROUP, label: "a, b" }], {}, null)).toContain('"a, b"');
  });
});
