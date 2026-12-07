import { describe, expect, it } from "vitest";

import { alignOffset, axisRange, isMove, jitter, quartiles, shapeEdits, stackedDomains, toggleKey, yId, yKey } from "./workspace";

describe("stackedDomains", () => {
  it("fills [0, 1] top-down with gaps", () => {
    expect(stackedDomains(1)).toEqual([[0, 1]]);
    const d = stackedDomains(3, 0.05);
    expect(d[0][1]).toBe(1);
    expect(d[2][0]).toBe(0);
    expect(d[0][0] - d[1][1]).toBeCloseTo(0.05);
    expect(d[0][1] - d[0][0]).toBeCloseTo(d[2][1] - d[2][0]);
  });
  it("names axes the Plotly way", () => {
    expect([yId(0), yId(2), yKey(0), yKey(1)]).toEqual(["y", "y3", "yaxis", "yaxis2"]);
  });
});

describe("shapeEdits", () => {
  const cur: [number, number][] = [[1, 2], [3, 4], [5, 6]];
  it("reads per-key edits and keeps the untouched edge", () => {
    const e = shapeEdits({ "shapes[1].x0": 3.5, "xaxis.range[0]": 0 }, cur);
    expect([...e]).toEqual([[1, [3.5, 4]]]);
  });
  it("reads a whole shapes array and skips unchanged shapes", () => {
    const e = shapeEdits({ shapes: [{ x0: 1, x1: 2 }, { x0: 3.2, x1: 4.2 }, { x0: 5, x1: 6 }] }, cur);
    expect([...e]).toEqual([[1, [3.2, 4.2]]]);
  });
  it("re-orders an edge dragged past the other", () => {
    expect(shapeEdits({ "shapes[0].x1": 0.5 }, cur).get(0)).toEqual([0.5, 1]);
  });
});

describe("isMove", () => {
  it("tells a drag from a resize", () => {
    expect(isMove([1, 2], [1.3, 2.3])).toBe(true);
    expect(isMove([1, 2], [1, 2.3])).toBe(false);
    expect(isMove([1, 2], [1, 2])).toBe(false);
  });
});

describe("alignOffset", () => {
  it("is the median shift of matched apexes", () => {
    expect(alignOffset([10, 20], [10.2, 20.2])).toBeCloseTo(0.2);
    expect(alignOffset([10, 20, 30], [10.1, 20.1, 35])).toBeCloseTo(0.1);
    expect(alignOffset([10, 20], [])).toBeNull();
  });
});

describe("axisRange", () => {
  it("reads zooms on any subplot, resets, and ignores other edits", () => {
    expect(axisRange({ "xaxis2.range[0]": 500, "xaxis2.range[1]": 510 }, "x")).toEqual([500, 510]);
    expect(axisRange({ "xaxis.range[0]": "500", "xaxis.range[1]": "510" }, "x")).toEqual([500, 510]);
    expect(axisRange({ "xaxis.autorange": true, "yaxis.autorange": true }, "x")).toBeNull();
    expect(axisRange({ "shapes[0].x0": 3 }, "x")).toBeUndefined();
    expect(axisRange({ "yaxis.range[0]": 0.9, "yaxis.range[1]": 1.0 }, "x")).toBeUndefined();
    expect(axisRange({ "yaxis.range[0]": 0.9, "yaxis.range[1]": 1.0 }, "y")).toEqual([0.9, 1.0]);
  });
});

describe("exclusions and summaries", () => {
  it("toggles keys by sample and m/z", () => {
    const a = toggleKey([], { dataset_id: "s1", target_mz: 500.25 });
    expect(a).toHaveLength(1);
    expect(toggleKey(a, { dataset_id: "s1", target_mz: 500.2500001 })).toHaveLength(0);
  });
  it("computes quartiles", () => {
    expect(quartiles([4, 1, 3, 2, 5])).toEqual({ q1: 2, median: 3, q3: 4, lo: 1, hi: 5 });
    expect(quartiles([])).toBeNull();
  });
  it("jitters deterministically within [-1, 1]", () => {
    expect(jitter("a")).toBe(jitter("a"));
    expect(Math.abs(jitter("RH5956|500.25"))).toBeLessThanOrEqual(1);
  });
});
