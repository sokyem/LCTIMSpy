import { describe, expect, it } from "vitest";

import { sortRows } from "../lib/sortRows";
import { fmtSI, tileColumns, tileGrid } from "../lib/tiles";
import { applyOps } from "./ops";
import {
  ancestors,
  displayPrecursor,
  flattenTree,
  precursorLabel,
  setAll,
  stepReplicate,
  treeKey,
} from "./tree";
import type { IsomerGroup, Molecule, Peak, Precursor, Project } from "./types";

const prec = (id: string, charge: number, mz: number, transitions = 3): Precursor => ({
  id, charge, adduct: "[M+H]", mz, charge_assumed: false, expected_im: null, expected_ccs: null,
  transitions: Array.from({ length: transitions }, (_, k) => ({
    id: `${id}_t${k}`, kind: "isotope" as const, mz: mz + k / charge, isotope: k, ion: null, level: "ms1" as const,
    slot: k, quantitative: true, label: k ? `M+${k}` : "M",
  })),
});
const mol = (id: string, name: string, precursors: Precursor[], isomer: string | null = null): Molecule => ({
  id, kind: "peptide", name, sequence: name, formula: null, neutral_mass: null, isomer_label: isomer,
  expected_rt: null, slot: null, precursors,
});
const peak = (id: string, molecule: string, a: number, b: number): Peak => ({
  id, rt_start: a, rt_end: b, molecule_id: molecule, im_start: null, im_end: null, source: "auto", excluded: false, note: "",
});

function project(): Project {
  const pair: IsomerGroup = {
    id: "g1", label: "VYPDGAGVK",
    molecules: [
      mol("m1", "VYPDGAGVK", [prec("p1", 2, 453.24), prec("p2", 3, 302.5)], "Asp"),
      mol("m2", "VYPD[isoAsp]GAGVK", [prec("p3", 2, 453.24)], "isoAsp"),
    ],
  };
  const single: IsomerGroup = { id: "g2", label: "LGEYK", molecules: [mol("m3", "LGEYK", [prec("p4", 1, 609.3)])] };
  return {
    id: "proj", name: "t", schema: 1, created: "", settings: { background: "edge_min" }, notes: "",
    conditions: [{ id: "c1", name: "Control", is_control: true, slot: 0 }],
    replicates: [
      { id: "r1", dataset_id: "d1", name: "A", condition_id: "c1", batch: null, order: 0, excluded: false },
      { id: "r2", dataset_id: "d2", name: "B", condition_id: "c1", batch: null, order: 1, excluded: false },
    ],
    groups: [pair, single],
    peaksets: {
      "g1|2[M+H]|r1": [peak("k1", "m1", 2.0, 2.2), peak("k2", "m2", 1.8, 1.9)],
      "g1|3[M+H]|r1": [peak("k3", "m1", 2.0, 2.2)],
      "g1|2[M+H]|r2": [peak("k4", "m1", 2.0, 2.2)],
      "g2|1[M+H]|r1": [peak("k5", "m3", 3.0, 3.1)],
    },
  };
}

describe("flattenTree", () => {
  it("shows isomer groups with their molecules, and a lone molecule without its group", () => {
    const rows = flattenTree(project(), {});
    expect(rows.map((r) => `${r.kind}:${r.id}:${r.depth}`)).toEqual([
      "group:g1:0", "molecule:m1:1", "precursor:p1:2", "precursor:p2:2", "molecule:m2:1", "precursor:p3:2",
      "molecule:m3:0", "precursor:p4:1",
    ]);
    expect(rows.find((r) => r.id === "p1")!.hasChildren).toBe(true);
    expect(rows.find((r) => r.id === "p1")!.open).toBe(false); // precursors start closed
  });

  it("opens and closes nodes", () => {
    const rows = flattenTree(project(), { p1: true, m2: false, g2: true });
    expect(rows.map((r) => r.id)).toEqual(["g1", "m1", "p1", "p1_t0", "p1_t1", "p1_t2", "p2", "m2", "m3", "p4"]);
    expect(rows[3]).toMatchObject({ kind: "transition", depth: 3, parentId: "p1", precursorId: "p1" });
    const closed = flattenTree(project(), setAll(project(), false));
    expect(closed.map((r) => r.id)).toEqual(["g1", "m3"]);
  });
});

describe("treeKey", () => {
  const rows = flattenTree(project(), {});
  it("moves up and down and clamps at the ends", () => {
    expect(treeKey(rows, "m1", "ArrowDown")).toEqual({ select: "p1" });
    expect(treeKey(rows, "g1", "ArrowUp")).toEqual({ select: "g1" });
    expect(treeKey(rows, "p4", "ArrowDown")).toEqual({ select: "p4" });
    expect(treeKey(rows, null, "ArrowDown")).toEqual({ select: "g1" });
    expect(treeKey(rows, "m1", "End")).toEqual({ select: "p4" });
  });
  it("Left closes an open node, else goes to the parent; Right opens, else goes to the first child", () => {
    expect(treeKey(rows, "m1", "ArrowLeft")).toEqual({ toggle: { id: "m1", open: false } });
    expect(treeKey(rows, "p1", "ArrowLeft")).toEqual({ select: "m1" });
    expect(treeKey(rows, "g1", "ArrowLeft")).toEqual({ toggle: { id: "g1", open: false } });
    expect(treeKey(rows, "p1", "ArrowRight")).toEqual({ toggle: { id: "p1", open: true } });
    expect(treeKey(rows, "m1", "ArrowRight")).toEqual({ select: "p1" });
    expect(treeKey(rows, "m3", "ArrowLeft")).toEqual({ toggle: { id: "m3", open: false } });
  });
});

describe("node context", () => {
  it("picks the precursor a node displays", () => {
    const p = project();
    expect(displayPrecursor(p, "g1")!.precursor.id).toBe("p1");
    expect(displayPrecursor(p, "m2")!.precursor.id).toBe("p3");
    expect(displayPrecursor(p, "p2_t1")!.precursor.id).toBe("p2");
    expect(displayPrecursor(p, "nope")).toBeNull();
  });
  it("lists what must be open to show a node", () => {
    const p = project();
    expect(ancestors(p, "p1_t2")).toEqual(["g1", "m1", "p1"]);
    expect(ancestors(p, "p4")).toEqual(["m3"]); // a lone molecule has no group row
  });
  it("labels precursors", () => {
    expect(precursorLabel(prec("x", 2, 453.24))).toBe("453.2400 2+");
    expect(precursorLabel({ ...prec("x", 1, 609.3), adduct: "[M+Na]", charge_assumed: true })).toBe("609.3000 1?+ [M+Na]");
  });
  it("steps through replicates with wrap-around", () => {
    expect(stepReplicate(["a", "b", "c"], "c", 1)).toBe("a");
    expect(stepReplicate(["a", "b", "c"], "a", -1)).toBe("c");
    expect(stepReplicate(["a", "b"], null, 1)).toBe("a");
    expect(stepReplicate([], "a", 1)).toBeNull();
  });
});

describe("applyOps", () => {
  it("sets fields, and moving a peak bound makes the peak manual", () => {
    const p = project();
    const next = applyOps(p, [
      { op: "set", id: "k1", field: "rt_end", value: 2.3 },
      { op: "set", id: "g1", field: "label", value: "pair" },
    ])!;
    expect(next.peaksets["g1|2[M+H]|r1"][0]).toMatchObject({ rt_end: 2.3, source: "manual" });
    expect(next.groups[0].label).toBe("pair");
    expect(p.peaksets["g1|2[M+H]|r1"][0].rt_end).toBe(2.2); // the input is untouched
  });

  it("removes a replicate with its peak sets, a molecule with its peaks", () => {
    const next = applyOps(project(), [{ op: "remove", id: "r1" }])!;
    expect(next.replicates.map((r) => r.id)).toEqual(["r2"]);
    expect(Object.keys(next.peaksets)).toEqual(["g1|2[M+H]|r2"]);
    const noIso = applyOps(project(), [{ op: "remove", id: "m2" }])!;
    expect(noIso.peaksets["g1|2[M+H]|r1"].map((k) => k.id)).toEqual(["k1"]);
    expect(noIso.groups[0].molecules).toHaveLength(1);
  });

  it("drops a charge state's peak sets only when no isomer has it any more", () => {
    const keep = applyOps(project(), [{ op: "remove", id: "p1" }])!; // m2 still has 2+
    expect(keep.peaksets["g1|2[M+H]|r1"]).toBeDefined();
    const gone = applyOps(project(), [{ op: "remove", id: "p2" }])!; // only m1 had 3+
    expect(gone.peaksets["g1|3[M+H]|r1"]).toBeUndefined();
  });

  it("clears the condition of replicates when the condition goes", () => {
    const next = applyOps(project(), [{ op: "remove", id: "c1" }])!;
    expect(next.replicates.every((r) => r.condition_id === null)).toBe(true);
  });

  it("inserts, moves, replaces peak sets and changes settings", () => {
    const next = applyOps(project(), [
      { op: "insert", kind: "condition", value: { id: "c2", name: "Stressed", is_control: false, slot: 1 } },
      { op: "insert", kind: "peak", parent: "g2|1[M+H]|r2", value: peak("k9", "m3", 3, 3.2) as never },
      { op: "move", id: "r2", index: 0 },
      { op: "set_peaks", key: "g1|2[M+H]|r2", peaks: null },
      { op: "settings", value: { normalization: "median" } },
    ])!;
    expect(next.conditions.map((c) => c.id)).toEqual(["c1", "c2"]);
    expect(next.peaksets["g2|1[M+H]|r2"][0].id).toBe("k9");
    expect(next.replicates[0].id).toBe("r2");
    expect(next.peaksets["g1|2[M+H]|r2"]).toBeUndefined();
    expect(next.settings).toEqual({ background: "edge_min", normalization: "median" });
  });

  it("asks for the document when masses would change or an id is unknown", () => {
    expect(applyOps(project(), [{ op: "set", id: "m1", field: "sequence", value: "PEPTIDE" }])).toBeNull();
    expect(applyOps(project(), [{ op: "insert", kind: "molecule", parent: "g1", value: {} }])).toBeNull();
    expect(applyOps(project(), [{ op: "remove", id: "zzz" }])).toBeNull();
  });
});

describe("tiles", () => {
  it("fits columns to the pane width", () => {
    expect(tileColumns(1200, 6)).toBe(4);
    expect(tileColumns(250, 6)).toBe(1);
    expect(tileColumns(5000, 3)).toBe(3);
  });
  it("lays tiles out top to bottom with domains inside [0, 1]", () => {
    const g = tileGrid(5, 3);
    expect(g.rows).toBe(2);
    expect(g.tiles).toHaveLength(5);
    for (const t of g.tiles) {
      expect(t.x[0]).toBeGreaterThanOrEqual(0);
      expect(t.x[1]).toBeLessThanOrEqual(1);
      expect(t.y[0]).toBeGreaterThan(0);
      expect(t.y[1]).toBeLessThan(t.titleY);
      expect(t.titleY).toBeLessThanOrEqual(1);
    }
    expect(g.tiles[0].y[0]).toBeGreaterThan(g.tiles[3].y[1]); // row 1 above row 2
    expect(g.tiles[1].x[0]).toBeGreaterThan(g.tiles[0].x[1]); // a gap between columns
  });
  it("formats areas", () => {
    expect(fmtSI(1234567)).toBe("1.23M");
    expect(fmtSI(950)).toBe("950");
    expect(fmtSI(null)).toBe("–");
  });
});

describe("sortRows", () => {
  const rows = [
    { name: "Rep_10", area: 5 }, { name: "Rep_2", area: null }, { name: "Rep_1", area: 7 }, { name: "Rep_3", area: Number.NaN },
  ];
  it("sorts naturally and keeps missing values last both ways", () => {
    expect(sortRows(rows, { id: "name", desc: false }).map((r) => r.name)).toEqual(["Rep_1", "Rep_2", "Rep_3", "Rep_10"]);
    expect(sortRows(rows, { id: "area", desc: false }).map((r) => r.area)).toEqual([5, 7, null, Number.NaN]);
    expect(sortRows(rows, { id: "area", desc: true }).map((r) => r.area)).toEqual([7, 5, null, Number.NaN]);
    expect(sortRows(rows, null)).toBe(rows);
  });
});
