import { describe, expect, it } from "vitest";

import { levelTransitions, scopePrecursors, windowLabel } from "./fragments";
import type { Molecule, Precursor, Project, Transition } from "./types";

const tr = (id: string, level: "ms1" | "ms2"): Transition => ({
  id, kind: level === "ms1" ? "isotope" : "fragment", mz: 500, isotope: null, ion: null, level, slot: null, quantitative: true, label: id,
});
const pre = (id: string, charge: number, adduct = "[M+H]"): Precursor => ({
  id, charge, adduct, mz: 500, charge_assumed: false, expected_im: null, expected_ccs: null,
  transitions: [tr(`${id}-M`, "ms1"), tr(`${id}-y5`, "ms2")],
});
const mol = (id: string, kind: Molecule["kind"], precursors: Precursor[]): Molecule => ({
  id, kind, name: id, sequence: kind === "peptide" ? "PEPTIDEK" : null, formula: null, neutral_mass: null,
  isomer_label: null, expected_rt: null, slot: 0, precursors,
});

function project(): Project {
  return {
    id: "proj", name: "t", schema: 1, created: "", settings: {}, notes: "", conditions: [], replicates: [], peaksets: {},
    groups: [
      { id: "g1", label: "g1", molecules: [
        mol("asp", "peptide", [pre("a2", 2), pre("a3", 3), pre("a2na", 2, "[M+Na]")]),
        mol("iso", "peptide", [pre("i2", 2), pre("i3", 3)]),
        mol("mz", "mz", [pre("z2", 2)]),
      ] },
      { id: "g2", label: "g2", molecules: [mol("small", "formula", [pre("f1", 1)])] },
    ],
  };
}

describe("fragment scope", () => {
  it("covers the selected precursor, its charge state in every isomer, or the whole group", () => {
    const p = project();
    expect(scopePrecursors(p, "a2", "precursor")).toEqual(["a2"]);
    expect(scopePrecursors(p, "a2", "charge")).toEqual(["a2", "i2"]);              // not the Na+ adduct, not the m/z molecule
    expect(scopePrecursors(p, "i3-y5", "charge")).toEqual(["a3", "i3"]);           // from a transition: its precursor
    expect(scopePrecursors(p, "g1", "group")).toEqual(["a2", "a3", "a2na", "i2", "i3"]);
    expect(scopePrecursors(p, "iso", "precursor")).toEqual(["i2"]);                // a molecule: its first precursor
  });

  it("is empty without a peptide", () => {
    const p = project();
    expect(scopePrecursors(p, "small", "precursor")).toEqual([]);
    expect(scopePrecursors(p, "g2", "group")).toEqual([]);
    expect(scopePrecursors(p, "z2", "precursor")).toEqual([]);
    expect(scopePrecursors(p, null, "group")).toEqual([]);
  });

  it("splits transitions by level", () => {
    const a2 = project().groups[0].molecules[0].precursors[0];
    expect(levelTransitions(a2, "ms1").map((t) => t.id)).toEqual(["a2-M"]);
    expect(levelTransitions(a2, "ms2").map((t) => t.id)).toEqual(["a2-y5"]);
  });

  it("labels a tile's isolation window", () => {
    const w = { window: 0, kind: "dia" as const, isolation_mz: 455.24, isolation_width: 15, mobility_low: 0.73, mobility_high: 0.82 };
    expect(windowLabel(w)).toBe("DIA 455.2 ±7.5");
    expect(windowLabel({ ...w, kind: "prm", target: "VYPD 2+" })).toBe("PRM VYPD 2+");
    expect(windowLabel({ ...w, kind: "prm", target: null })).toBe("PRM 455.2 ±7.5");
  });
});
