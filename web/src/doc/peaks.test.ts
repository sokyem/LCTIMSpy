import { describe, expect, it } from "vitest";

import { rectEdits } from "../lib/workspace";
import { candidateCsv } from "./actions";
import { keepSelection } from "./docStore";
import { separatedBy, summarize } from "./stats";
import { touchedPeaksets } from "./ops";
import { applyToAllOps, findPeak, keysAcross, newPeak, setBoundsOps, setOps } from "./peaks";
import type { Peak, PrecursorRow, Project } from "./types";

const peak = (id: string, molecule: string, a: number, b: number, im: [number, number] | null = null): Peak => ({
  id, rt_start: a, rt_end: b, molecule_id: molecule, im_start: im?.[0] ?? null, im_end: im?.[1] ?? null,
  source: "auto", excluded: false, note: "",
});

function project(): Project {
  return {
    id: "proj", name: "t", schema: 1, created: "", settings: {}, notes: "",
    conditions: [],
    replicates: ["r1", "r2", "r3"].map((id, i) => ({ id, dataset_id: `d${i}`, name: id, condition_id: null, batch: null, order: i, excluded: id === "r3" })),
    groups: [{
      id: "g1", label: "pair", molecules: ["m1", "m2"].map((id) => ({
        id, kind: "mz" as const, name: id, sequence: null, formula: null, neutral_mass: null, isomer_label: id,
        expected_rt: null, slot: null, precursors: [{ id: `p_${id}`, charge: 2, adduct: "[M+H]", mz: 500, charge_assumed: false,
          expected_im: null, expected_ccs: null, transitions: [] }],
      })),
    }],
    peaksets: {
      "g1|2[M+H]|r1": [peak("k1", "m1", 1.0, 1.2, [0.9, 0.95]), peak("k2", "m2", 1.5, 1.7)],
      "g1|2[M+H]|r2": [peak("k3", "m2", 1.5, 1.7)],
    },
  };
}

describe("peak ops", () => {
  it("finds a peak and its peak set", () => {
    expect(findPeak(project(), "k3")?.key).toBe("g1|2[M+H]|r2");
    expect(findPeak(project(), "nope")).toBeNull();
    expect(findPeak(project(), null)).toBeNull();
  });

  it("sets only what changes, rounded", () => {
    const k = project().peaksets["g1|2[M+H]|r1"][0];
    expect(setOps(k, { rt_start: 1.0, rt_end: 1.234567 })).toEqual([{ op: "set", id: "k1", field: "rt_end", value: 1.2346 }]);
    expect(setOps(k, { im_start: null, im_end: null }).map((o) => (o as { field: string }).field)).toEqual(["im_start", "im_end"]);
  });

  it("moves an isomer's peak, or adds one where it has none", () => {
    const p = project();
    expect(setBoundsOps(p, "g1|2[M+H]|r1", "m2", [1.8, 1.4])).toEqual([
      { op: "set", id: "k2", field: "rt_start", value: 1.4 },
      { op: "set", id: "k2", field: "rt_end", value: 1.8 },
    ]);
    const add = setBoundsOps(p, "g1|2[M+H]|r2", "m1", [1.0, 1.1]);
    expect(add).toHaveLength(1);
    expect(add[0]).toMatchObject({ op: "insert", kind: "peak", parent: "g1|2[M+H]|r2",
                                   value: { molecule_id: "m1", rt_start: 1, rt_end: 1.1, source: "manual" } });
    expect(setBoundsOps(p, "g1|2[M+H]|r1", "m1", [1.1, 1.1])).toEqual([]);
  });

  it("applies a peak's bounds and 1/K0 box to every included replicate", () => {
    const p = project();
    const src = p.peaksets["g1|2[M+H]|r1"][0];
    const keys = keysAcross(p, "g1|2[M+H]");
    expect(keys).toEqual(["g1|2[M+H]|r1", "g1|2[M+H]|r2"]); // r3 is excluded
    const ops = applyToAllOps(p, src, keys);
    expect(ops).toHaveLength(1);
    expect(ops[0]).toMatchObject({ op: "insert", parent: "g1|2[M+H]|r2", value: { molecule_id: "m1", im_start: 0.9, im_end: 0.95 } });
  });

  it("makes manual peaks with fresh ids", () => {
    const a = newPeak("m1", [2, 1]);
    expect(a).toMatchObject({ rt_start: 1, rt_end: 2, im_start: null, source: "manual" });
    expect(a.id).toMatch(/^k_[0-9a-f]{10}$/);
    expect(newPeak("m1", [1, 2]).id).not.toBe(a.id);
  });
});

describe("touchedPeaksets", () => {
  it("lists the peak sets whose peaks an edit changes", () => {
    const p = project();
    expect(touchedPeaksets(p, [
      { op: "set", id: "k1", field: "rt_end", value: 1.3 },
      { op: "remove", id: "k3" },
      { op: "insert", kind: "peak", parent: "g1|2[M+H]|r3", value: {} },
      { op: "set_peaks", key: "g1|2[M+H]|r1", peaks: null },
      { op: "set", id: "m1", field: "name", value: "x" },
    ]).sort()).toEqual(["g1|2[M+H]|r1", "g1|2[M+H]|r2", "g1|2[M+H]|r3"]);
    expect(touchedPeaksets(p, [{ op: "settings", value: { background: "none" } }])).toEqual([]);
  });
});

describe("rectEdits", () => {
  const cur = [{ x0: 1, x1: 2, y0: 0.8, y1: 0.9 }, { x0: 3, x1: 4, y0: 0.7, y1: 0.8 }];
  it("reads per-key and whole-array edits, in order", () => {
    const e = rectEdits({ "shapes[1].y1": 0.75, "shapes[1].y0": 0.85 }, cur);
    expect([...e.keys()]).toEqual([1]);
    expect(e.get(1)).toEqual({ x0: 3, x1: 4, y0: 0.75, y1: 0.85 });
    const w = rectEdits({ shapes: [{ x0: 1, x1: 2.5, y0: 0.8, y1: 0.9 }, cur[1]] }, cur);
    expect([...w.entries()]).toEqual([[0, { x0: 1, x1: 2.5, y0: 0.8, y1: 0.9 }]]);
    expect(rectEdits({ "xaxis.range[0]": 1 }, cur).size).toBe(0);
  });
});

describe("statistics helpers", () => {
  const row = (rep: string, cond: string | null, mol: string, area: number | null, excluded = false) =>
    ({ replicate_id: rep, condition_id: cond, molecule_id: mol, total_area: area, excluded } as unknown as PrecursorRow);

  it("summarises per condition and isomer without excluded or missing values", () => {
    const rows = [row("r1", "c", "m1", 100), row("r2", "c", "m1", 120), row("r3", "c", "m1", 1e9, true), row("r4", "c", "m1", null)];
    const [s] = summarize(rows, "total_area", [{ id: "c", name: "C" }], ["m1"]);
    expect(s.n).toBe(2);
    expect(s.mean).toBe(110);
    expect(s.sd).toBeCloseTo(14.142, 3);
    expect(s.cv).toBeCloseTo(12.856, 3);
  });

  it("says which dimension separates a pair", () => {
    expect(separatedBy({ resolution_mean: 1.4, delta_im_p: 0.2 })).toBe("RT");
    expect(separatedBy({ resolution_mean: 0.1, delta_im_p: 0.001 })).toBe("1/K0");
    expect(separatedBy({ resolution_mean: 2, delta_im_p: 0.001 })).toBe("RT and 1/K0");
    expect(separatedBy({ resolution_mean: null, delta_im_p: null })).toBe("not separated");
  });
});

describe("hand-off and selection", () => {
  it("writes a discovery candidate as CSV targets", () => {
    const csv = candidateCsv({ label: "PEPTIDE 2+ #3", mz: 500.123456, charge: 2, sequence: null,
                               species: [{ name: "A", rt: 12.3456, im: 0.91234 }, { name: "B", rt: 13, im: null }] });
    expect(csv.split("\n")).toEqual([
      "name,sequence,mz,charge,group,isomer_label,rt,im",
      "A,,500.12346,2,PEPTIDE 2+ #3,A,12.346,0.9123",
      "B,,500.12346,2,PEPTIDE 2+ #3,B,13.000,",
    ]);
  });

  it("keeps a selection that still exists, and fills in what does not", () => {
    const p = project();
    const sel = { nodeId: "m2", replicateId: "r2", peakId: "k3" };
    expect(keepSelection(sel, p)).toBe(sel);
    expect(keepSelection({ nodeId: "gone", replicateId: "gone", peakId: null }, p)).toEqual({ nodeId: "g1", replicateId: "r1", peakId: null });
  });
});
