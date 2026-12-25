// Lay journal panels out at a preset width: rows of panels whose widths follow their
// spans, each lettered a, b, c ... (8 pt bold, reading order) in a strip above it.
// A single panel is a one-slot figure, so it gets the same sizes and checks.

import { mmToPt, ptToMm, STYLE } from "./journal";
import type { Panel, PanelBuilder } from "./plot";
import { type Prim, type Scene, styleCheck, type StyleIssue } from "./scene";

export interface Slot {
  build: PanelBuilder;
  /** Relative width within its row (default 1). */
  span?: number;
  heightMm: number;
}

export interface FigureSpec {
  widthMm: number;
  rows: Slot[][];
  /** Letter the panels (a figure) or not (a single panel). */
  letters?: boolean;
  gapMm?: number;
}

export interface PlacedPanel {
  letter: string | null;
  x: number;
  y: number;
  panel: Panel;
}

export interface Figure extends Scene {
  widthMm: number;
  panels: PlacedPanel[];
  issues: StyleIssue[];
}

export const LETTER_STRIP = STYLE.letter + 1.5;

export const panelLetter = (i: number) => (i < 26 ? String.fromCharCode(97 + i) : `a${String.fromCharCode(97 + (i % 26))}`);

export function compose(spec: FigureSpec): Figure {
  const width = mmToPt(spec.widthMm);
  const gap = mmToPt(spec.gapMm ?? 2.5);
  const lettered = spec.letters ?? spec.rows.flat().length > 1;
  const strip = lettered ? LETTER_STRIP : 0;
  const items: Prim[] = [];
  const panels: PlacedPanel[] = [];
  let y = 0;
  let k = 0;
  spec.rows.forEach((row, r) => {
    if (!row.length) return;
    if (r > 0 && panels.length) y += gap;
    const rowH = mmToPt(Math.max(...row.map((s) => s.heightMm)));
    const total = row.reduce((a, s) => a + (s.span ?? 1), 0);
    const free = width - gap * (row.length - 1);
    let x = 0;
    for (const slot of row) {
      const w = (free * (slot.span ?? 1)) / total;
      const panel = slot.build(w, rowH);
      const letter = lettered ? panelLetter(k) : null;
      if (letter) items.push({ t: "text", x: x + 0.5, y: y + STYLE.letter * 0.75, runs: [{ s: letter }], size: STYLE.letter, role: "letter" });
      items.push({ t: "group", dx: x, dy: y + strip, items: panel.items });
      panels.push({ letter, x, y: y + strip, panel });
      x += w + gap;
      k++;
    }
    y += strip + rowH;
  });
  const scene: Scene = { width, height: Math.max(y, 1), items };
  return { ...scene, widthMm: spec.widthMm, panels, issues: styleCheck(scene, spec.widthMm) };
}

export const figureHeightMm = (f: Figure) => ptToMm(f.height);
