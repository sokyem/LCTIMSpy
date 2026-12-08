import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";

import { AnnotatedSpectrum } from "./AnnotatedSpectrum";
import { type Box, niceTicks, overlaps, placeLabels, textWidth } from "./layout";
import { type Annotation, buildFigure, DEFAULT_OPTIONS, figureTheme, fullRange, labelText, type MsmsPeak } from "./msms";

const peak = (mz: number, intensity: number, ion?: [string, number, number?, string?]): MsmsPeak => ({
  mz, intensity, rel: 0, label: ion ? `${ion[0]}${ion[1]}${ion[3] ? `-${ion[3]}` : ""}${"+".repeat(ion[2] ?? 1)}` : null,
  ion_type: ion?.[0] ?? null, ordinal: ion?.[1] ?? null, charge: ion ? ion[2] ?? 1 : null, loss: ion?.[3] ?? null,
  theo_mz: ion ? mz : null, ppm: ion ? 1.5 : null, alternatives: [], isotope_of: null, precursor_region: false,
});

function annotation(peaks: MsmsPeak[], overrides: Partial<Annotation> = {}): Annotation {
  return {
    precursor_id: "p", molecule_id: "m", molecule: "PEPTIDEK", sequence: "PEPTIDEK", precursor_mz: 465.73, charge: 2,
    replicate_id: "r", replicate: "Run_1", spectrum_id: 7, rt: 12.3, mobility: 0.91, collision_energy: 30, tol_ppm: 20, note: null,
    peaks, residues: [..."PEPTIDEK"].map((aa) => ({ aa, mods: aa === "D" ? ["isoAsp"] : [] })),
    ions: [
      { ion_type: "b", ordinal: 2, charge: 1, loss: null, mz: 227.1, label: "b2+", peak: 0, ppm: 1.5 },
      { ion_type: "y", ordinal: 3, charge: 1, loss: null, mz: 391.2, label: "y3+", peak: 2, ppm: 1.5 },
      { ion_type: "y", ordinal: 5, charge: 1, loss: null, mz: 605.3, label: "y5+", peak: null, ppm: null },
    ],
    summary: { n_peaks: peaks.length, n_annotated: peaks.filter((p) => p.label).length, explained_fraction: 0.8,
               cleavage_sites: [2, 5], n_sites: 7, series: { b: [2], y: [3] } },
    ...overrides,
  };
}

// A crowded spectrum: many labelled peaks a few m/z apart.
const crowded = () => annotation([
  peak(227.1, 500, ["b", 2]), peak(300, 50), peak(391.2, 1000, ["y", 3]),
  ...Array.from({ length: 40 }, (_, i) => peak(400 + i * 3, 100 + (i % 7) * 60, [i % 2 ? "b" : "y", 4 + i, i % 5 === 0 ? 2 : 1])),
  peak(560, 300, ["b", 6, 1, "H2O"]),
]);

describe("figure geometry", () => {
  it("measures text like Helvetica", () => {
    expect(textWidth("y10", 10)).toBeCloseTo(5 + 5.56 + 5.56, 1);
    expect(textWidth("", 10)).toBe(0);
  });

  it("picks round ticks", () => {
    expect(niceTicks(0, 100, 5)).toEqual([0, 20, 40, 60, 80, 100]);
    expect(niceTicks(103, 987, 6)).toEqual([200, 400, 600, 800]);
    expect(niceTicks(1, 1)).toEqual([1]);
  });

  it("places labels without overlaps, inside the bounds, most important first", () => {
    const bounds: Box = { x0: 0, x1: 200, y0: 0, y1: 100 };
    const reqs = Array.from({ length: 30 }, (_, i) => ({ id: i, x: 20 + (i % 10) * 16, y: 90, w: 24, h: 11 }));
    const { placed, dropped } = placeLabels(reqs, bounds, []);
    expect(placed.length + dropped.length).toBe(30);
    expect(placed[0]).toMatchObject({ id: 0, leader: false });
    for (const a of placed) {
      expect(a.box.x0).toBeGreaterThanOrEqual(0);
      expect(a.box.x1).toBeLessThanOrEqual(200);
      expect(a.box.y0).toBeGreaterThanOrEqual(0);
      for (const b of placed) if (a !== b) expect(overlaps(a.box, b.box)).toBe(false);
    }
    expect(dropped.length).toBeGreaterThan(0); // 30 labels do not fit in 200x100
    // A mark in the way pushes the label off it.
    const wall: Box = { x0: 40, x1: 60, y0: 0, y1: 100 };
    const one = placeLabels([{ id: 0, x: 50, y: 90, w: 10, h: 11 }], bounds, [wall]);
    expect(one.dropped).toEqual([0]);
    // Below the tips in a mirror.
    const down = placeLabels([{ id: 0, x: 50, y: 10, w: 10, h: 11 }], bounds, [], 1);
    expect(down.placed[0].box.y0).toBeGreaterThan(10);
  });
});

describe("annotated spectrum", () => {
  const theme = figureTheme(false);
  const input = (a: Annotation, extra = {}) => ({ top: a, bottom: null, range: null, width: 720, height: 420, options: DEFAULT_OPTIONS, theme, ...extra });

  it("writes labels the way the field does", () => {
    expect(labelText({ ion_type: "y", ordinal: 7, charge: 2, loss: null }, theme)).toMatchObject({ base: "y7", sup: "2+", loss: null });
    expect(labelText({ ion_type: "b", ordinal: 3, charge: 1, loss: "H2O" }, theme)).toMatchObject({ base: "b3", loss: "-H2O", sup: null });
    expect(labelText({ ion_type: "M", ordinal: 0, charge: 2, loss: null }, theme)).toMatchObject({ base: "[M+2H]", sup: "2+" });
    expect(labelText({ ion_type: "b", ordinal: 3, charge: 1, loss: null }, theme).color).toBe(theme.series.b);
  });

  it("labels the most intense annotated peaks without collisions", () => {
    const m = buildFigure(input(crowded()));
    expect(m.labels.length).toBeGreaterThan(8);
    expect(m.labels.length).toBeLessThanOrEqual(DEFAULT_OPTIONS.topN);
    expect(new Set(m.labels.map((l) => l.key)).size).toBe(m.labels.length);
    for (const a of m.labels) {
      expect(a.box.x0).toBeGreaterThanOrEqual(m.plot.left);
      expect(a.box.x1).toBeLessThanOrEqual(m.plot.right);
      expect(a.box.y0).toBeGreaterThanOrEqual(m.plot.top);
      expect(a.box.y1).toBeLessThanOrEqual(m.plot.baseline);
      for (const b of m.labels) if (a !== b) expect(overlaps(a.box, b.box)).toBe(false);
    }
    // The tallest peak is labelled; the unannotated one is not.
    expect(m.labels.map((l) => l.text.base)).toContain("y3");
    expect(m.sticks).toHaveLength(crowded().peaks.length);
    expect(m.labels.length + m.dropped).toBe(Math.min(DEFAULT_OPTIONS.topN, 43));
    expect(buildFigure(input(crowded(), { options: { ...DEFAULT_OPTIONS, topN: 5 } })).labels.length).toBeLessThanOrEqual(5);
  });

  it("draws the ladder from the matched ions", () => {
    const m = buildFigure(input(crowded()));
    expect(m.ladder!.letters.map((l) => l.aa).join("")).toBe("PEPTIDEK");
    expect(m.ladder!.letters[5].modified).toBe(true);
    expect(m.ladder!.marks.map((k) => `${k.side}${k.ordinal}@${k.site}`).sort()).toEqual(["b2@2", "y3@5"]);
    expect(buildFigure(input(crowded(), { options: { ...DEFAULT_OPTIONS, ladder: false } })).ladder).toBeNull();
  });

  it("zooms: only peaks in range, labels included", () => {
    const m = buildFigure(input(crowded(), { range: [380, 420] }));
    expect(m.range).toEqual([380, 420]);
    for (const s of m.sticks) expect(s.x).toBeGreaterThanOrEqual(m.plot.left);
    expect(m.sticks.length).toBe(crowded().peaks.filter((p) => p.mz >= 380 && p.mz <= 420).length);
    expect(fullRange(crowded(), null)[0]).toBeLessThan(227.1);
  });

  it("mirrors a second spectrum below, or the theoretical ions", () => {
    const a = crowded();
    const m = buildFigure(input(a, { bottom: annotation([peak(227.1, 900, ["b", 2]), peak(391.2, 300, ["y", 3])]), height: 560 }));
    expect(m.plot.mirror).toBe(true);
    const below = m.labels.filter((l) => l.key.startsWith("b"));
    expect(below).toHaveLength(2);
    for (const l of below) expect(l.box.y0).toBeGreaterThan(m.plot.baseline);
    expect(m.captions).toHaveLength(1); // the title names the upper one
    expect(buildFigure(input(a, { bottom: "theoretical", options: { ...DEFAULT_OPTIONS, title: false } })).captions).toHaveLength(2);
    const t = buildFigure(input(a, { bottom: "theoretical", height: 560 }));
    const theo = t.sticks.filter((s) => s.y1 > t.plot.baseline);
    expect(theo).toHaveLength(3);
    expect(theo.map((s) => s.opacity)).toEqual([1, 1, 0.3]); // y5 was not found
  });

  it("renders as plain SVG (snapshot)", () => {
    const m = buildFigure(input(annotation([peak(227.1, 500, ["b", 2]), peak(300, 50), peak(391.2, 1000, ["y", 3, 2])])));
    const svg = renderToStaticMarkup(createElement(AnnotatedSpectrum, { model: m }));
    expect(svg.startsWith("<svg")).toBe(true);
    expect(svg).not.toContain("var(--"); // literal colours only: the file must stand alone
    expect(svg).toContain(">y3<tspan");
    expect(svg).toMatchSnapshot();
  });
});
