import { describe, expect, it } from "vitest";

import { addConditionOps, assignOps, guessDesignOps, nameStem, renameOps, setControlOps } from "./design";
import { applyOps } from "./ops";
import { classify, DEFAULT_CUTOFFS, volcanoY } from "./stats";
import type { Project } from "./types";

function project(names = ["Ctrl_1", "Ctrl_2", "Heat_1", "Heat_2"]): Project {
  return {
    id: "proj", name: "t", schema: 1, created: "", settings: {}, notes: "", groups: [], peaksets: {},
    conditions: [{ id: "c1", name: "Ctrl", is_control: true, slot: 0 }],
    replicates: names.map((name, i) => ({ id: `r${i}`, dataset_id: `d${i}`, name, condition_id: null, batch: null, order: i, excluded: false })),
  };
}

describe("experimental design ops", () => {
  it("adds a condition with a free name and colour; the first one is the control", () => {
    const p = project();
    const [op] = addConditionOps(p);
    expect(op).toMatchObject({ op: "insert", kind: "condition", value: { name: "Condition 2", is_control: false, slot: 1 } });
    const empty = { ...p, conditions: [] };
    expect(addConditionOps(empty, " Heat ")[0]).toMatchObject({ value: { name: "Heat", is_control: true, slot: 0 } });
    const taken = { ...p, conditions: [...p.conditions, { id: "c2", name: "condition 2", is_control: false, slot: 3 }] };
    expect(addConditionOps(taken)[0]).toMatchObject({ value: { name: "Condition 3", slot: 1 } });
  });

  it("renames only to a new, unused, non-empty name", () => {
    const p = { ...project(), conditions: [...project().conditions, { id: "c2", name: "Heat", is_control: false, slot: 1 }] };
    expect(renameOps(p, "c1", " Control ")).toEqual([{ op: "set", id: "c1", field: "name", value: "Control" }]);
    expect(renameOps(p, "c1", "heat")).toEqual([]);
    expect(renameOps(p, "c1", "  ")).toEqual([]);
    expect(renameOps(p, "c1", "Ctrl")).toEqual([]);
  });

  it("moves the control", () => {
    const p = { ...project(), conditions: [...project().conditions, { id: "c2", name: "Heat", is_control: false, slot: 1 }] };
    expect(setControlOps(p, "c2")).toEqual([
      { op: "set", id: "c1", field: "is_control", value: false },
      { op: "set", id: "c2", field: "is_control", value: true },
    ]);
    expect(setControlOps(p, "c1")).toEqual([]);
  });

  it("assigns only the replicates that change", () => {
    const p = project();
    p.replicates[0].condition_id = "c1";
    expect(assignOps(p, ["r0", "r1"], "c1")).toEqual([{ op: "set", id: "r1", field: "condition_id", value: "c1" }]);
    expect(assignOps(p, ["r0"], null)).toEqual([{ op: "set", id: "r0", field: "condition_id", value: null }]);
  });

  it("reads conditions from run names", () => {
    expect(["Ctrl_1", "Ctrl-rep2", "Heat 03", "Stre_R1", "RH5956", "QC"].map(nameStem)).toEqual(["Ctrl", "Ctrl", "Heat", "Stre", "RH", "QC"]);
    const p = project();
    const ops = guessDesignOps(p)!;
    // Ctrl exists; Heat is new; every run assigned.
    expect(ops.filter((o) => o.op === "insert")).toHaveLength(1);
    const after = applyOps(p, ops)!;
    expect(after.conditions.map((c) => c.name)).toEqual(["Ctrl", "Heat"]);
    const heat = after.conditions[1].id;
    expect(after.replicates.map((r) => r.condition_id)).toEqual(["c1", "c1", heat, heat]);
    expect(guessDesignOps(after)).toBeNull(); // nothing left to do
    expect(guessDesignOps(project(["RH5956", "RH5957", "RH5958"]))).toBeNull(); // one stem
    expect(guessDesignOps(project(["A_1", "A_2", "B_1"]))).toBeNull(); // a condition of one run
  });
});

describe("volcano", () => {
  const row = (log2_fc: number | null, p_value: number | null, q_value: number | null) => ({ log2_fc, p_value, q_value });
  it("needs both the fold change and the adjusted p", () => {
    expect(classify(row(2, 0.001, 0.01), DEFAULT_CUTOFFS)).toBe("up");
    expect(classify(row(-1.5, 0.001, 0.01), DEFAULT_CUTOFFS)).toBe("down");
    expect(classify(row(0.5, 0.001, 0.01), DEFAULT_CUTOFFS)).toBe("ns");
    expect(classify(row(2, 0.001, 0.2), DEFAULT_CUTOFFS)).toBe("ns");
    expect(classify(row(2, 0.001, 0.2), { ...DEFAULT_CUTOFFS, useQ: false })).toBe("up");
    expect(classify(row(null, 0.001, 0.01), DEFAULT_CUTOFFS)).toBe("ns");
    expect(classify(row(2, null, null), DEFAULT_CUTOFFS)).toBe("ns");
  });
  it("plots −log10 of p or q", () => {
    expect(volcanoY(row(1, 0.01, 0.1), false)).toBeCloseTo(2);
    expect(volcanoY(row(1, 0.01, 0.1), true)).toBeCloseTo(1);
    expect(volcanoY(row(1, 0, 0), false)).toBeNull();
  });
});
