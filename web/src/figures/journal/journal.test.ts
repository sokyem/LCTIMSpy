import { describe, expect, it } from "vitest";

import { pdfPageOptions } from "../exportFigure";
import { overlaps } from "../layout";
import { pickFragments } from "./cid";
import { compose, type Figure, LETTER_STRIP, type Slot } from "./compose";
import { crc32, csvCell, encodeTiff, packBits, pngSetDpi, sourceDataFiles, toCsv, zipStore } from "./encode";
import { allPanels, annotation, CID, LOC, seg, SIM } from "./fixtures";
import { MAX_HEIGHT_MM, mmToPt, presetWidthMm, PRESETS, ptToMm, rampColor, STYLE } from "./journal";
import { ionRuns, mirrorPanel } from "./mirror";
import { intensityScale } from "./plot";
import { pdfSegments, type Prim, runSize, type Scene, styleCheck, textBox, toSvg } from "./scene";
import { similarityValue } from "./similarity";
import { segmentBars, shiftBars } from "./sites";

function walk(items: Prim[], dx = 0, dy = 0, out: { p: Prim; dx: number; dy: number }[] = []) {
  for (const p of items) if (p.t === "group") walk(p.items, dx + p.dx, dy + p.dy, out); else out.push({ p, dx, dy });
  return out;
}

// ---- units and rules -----------------------------------------------------------------------------

describe("journal units", () => {
  it("converts mm to pt exactly", () => {
    expect(mmToPt(25.4)).toBeCloseTo(72, 10);
    expect(mmToPt(PRESETS.single.widthMm)).toBeCloseTo(252.283, 3);
    expect(mmToPt(PRESETS.double.widthMm)).toBeCloseTo(518.74, 2);
    expect(ptToMm(mmToPt(120))).toBeCloseTo(120, 10);
  });

  it("clamps custom widths to the printable range", () => {
    expect(presetWidthMm("custom", 10)).toBe(30);
    expect(presetWidthMm("custom", 500)).toBe(183);
    expect(presetWidthMm("double")).toBe(183);
  });

  it("never sets a raised run under 5 pt", () => {
    expect(runSize({ s: "2+", sup: true }, 6)).toBe(5);
    expect(runSize({ s: "2", sub: true }, 7)).toBe(5.5);
    expect(runSize({ s: "x" }, 6)).toBe(6);
  });

  it("interpolates the sequential ramp", () => {
    expect(rampColor(0)).toBe("#f2f7fb");
    expect(rampColor(1)).toBe("#0b4a79");
    expect(rampColor(Number.NaN)).toBe("#f2f7fb");
  });

  it("writes intensity axes as ×10^n", () => {
    const [div, label] = intensityScale(3.2e6);
    expect(div).toBe(1e6);
    expect(label.map((r) => r.s).join("")).toBe("Intensity (×106)");
    expect(label.find((r) => r.sup)?.s).toBe("6");
    expect(intensityScale(500)[0]).toBe(1);
  });
});

describe("style check", () => {
  const base = (items: Prim[]): Scene => ({ width: mmToPt(89), height: 100, items });

  it("passes a clean scene", () => {
    expect(styleCheck(base([{ t: "text", x: 10, y: 20, runs: [{ s: "ok" }], size: 6 },
                            { t: "line", x1: 0, y1: 0, x2: 10, y2: 0, stroke: "#000", w: 0.25 }]), 89)).toEqual([]);
  });

  it("flags small or large text, thin lines, the wrong width, a tall figure and text past the edge", () => {
    const issues = styleCheck({
      width: mmToPt(88), height: mmToPt(MAX_HEIGHT_MM + 1), items: [
        { t: "text", x: 10, y: 20, runs: [{ s: "tiny" }], size: 4 },
        { t: "group", dx: 0, dy: 0, items: [{ t: "text", x: 10, y: 30, runs: [{ s: "big" }], size: 9 }] },
        { t: "text", x: 10, y: 40, runs: [{ s: "a" }], size: 6, role: "letter" },
        { t: "line", x1: 0, y1: 0, x2: 1, y2: 1, stroke: "#000", w: 0.1 },
        { t: "rect", x: 0, y: 0, w: 1, h: 1, stroke: "#000", sw: 0.2 },
        { t: "text", x: mmToPt(88) - 2, y: 50, runs: [{ s: "overflowing" }], size: 6 },
      ],
    }, 89);
    const rules = issues.map((i) => i.rule);
    expect(rules.filter((r) => r === "text-size")).toHaveLength(3);
    expect(rules.filter((r) => r === "line-width")).toHaveLength(2);
    expect(rules).toEqual(expect.arrayContaining(["width", "height", "outside"]));
  });

  it("measures rotated text along the vertical", () => {
    const b = textBox({ t: "text", x: 10, y: 50, runs: [{ s: "Relative intensity (%)" }], size: 6, anchor: "middle", rotate: -90 });
    expect(b.y1 - b.y0).toBeGreaterThan(40);
    expect(b.x1 - b.x0).toBeLessThan(7);
  });
});

describe("SVG", () => {
  it("is sized in mm with a pt viewBox, and plain numbers for rasterising", () => {
    const s: Scene = { width: mmToPt(89), height: mmToPt(50), items: [{ t: "text", x: 5, y: 10, runs: [{ s: "a<b & c" }, { s: "2+", sup: true }], size: 6 }] };
    const svg = toSvg(s);
    expect(svg).toContain('width="89mm"');
    expect(svg).toContain('height="50mm"');
    expect(svg).toContain('viewBox="0 0 252.28 141.73"');
    expect(svg).toContain("a&lt;b &amp; c");
    expect(svg).toMatch(/<tspan font-size="5" dy="-2.28">2\+<\/tspan>/);
    expect(toSvg(s, "raster")).toContain('width="252.28"');
  });

  it("sets minus and Greek in the PDF's Symbol font (lowercase family, normal style)", () => {
    expect(pdfSegments("Δ1/K")).toEqual([{ s: "D", symbol: true }, { s: "1/K", symbol: false }]);
    expect(pdfSegments("cm−2 · ×")).toEqual([{ s: "cm", symbol: false }, { s: "-", symbol: true }, { s: "2 · ×", symbol: false }]);
    // What neither font has becomes a stand-in instead of garbling the line.
    expect(pdfSegments("RT – min · Ctrl Δ≥⁺ “x” 漢")).toEqual([
      { s: "RT ", symbol: false }, { s: "-", symbol: true }, { s: " min · Ctrl ", symbol: false },
      { s: "D\u00b3", symbol: true }, { s: '+ "x" ?', symbol: false },
    ]);
    expect(pdfSegments("x").concat(pdfSegments("—…"))).toEqual([{ s: "x", symbol: false }, { s: "-...", symbol: false }]);
    const s: Scene = { width: 100, height: 40, items: [{ t: "text", x: 5, y: 10, runs: [{ s: "cm" }, { s: "−2", sup: true, italic: true }], size: 6 }] };
    const pdf = toSvg(s, "pdf");
    expect(pdf).toContain('<tspan font-size="5" font-family="symbol" font-style="normal" font-weight="normal" dy="-2.28">-</tspan>');
    expect(pdf).toContain('<tspan font-size="5" font-style="italic">2</tspan>');
    expect(toSvg(s, "svg")).toContain("−2");
  });

  it("refuses characters the PDF cannot set", () => {
    const issues = styleCheck({ width: 100, height: 40, items: [{ t: "text", x: 5, y: 10, runs: [{ s: "α ok ⁺ ✓" }], size: 6 }] });
    expect(issues).toEqual([{ rule: "glyph", message: "characters the PDF cannot set: ⁺ ✓" }]);
  });
});

// ---- panels and layout ---------------------------------------------------------------------------

describe("journal figures", () => {
  for (const [preset, perRow] of [["single", 1], ["onehalf", 2], ["double", 2]] as const) {
    it(`lays every panel out at ${PRESETS[preset].widthMm} mm without breaking a rule`, () => {
      const slots = allPanels();
      // A single column takes the panels in two figures (eight stacked exceed a page).
      const per = perRow === 1 ? 4 : slots.length;
      const figs: Figure[] = [];
      for (let f = 0; f < slots.length; f += per) {
        const rows: Slot[][] = [];
        const mine = slots.slice(f, f + per);
        for (let i = 0; i < mine.length; i += perRow) rows.push(mine.slice(i, i + perRow));
        figs.push(compose({ widthMm: PRESETS[preset].widthMm, rows }));
      }
      for (const fig of figs) {
        expect(fig.issues).toEqual([]);
        expect(ptToMm(fig.width)).toBeCloseTo(PRESETS[preset].widthMm, 6);
        expect(fig.panels.map((p) => p.letter)).toEqual(["a", "b", "c", "d", "e", "f", "g", "h"].slice(0, fig.panels.length));
        for (const p of fig.panels) {
          expect(p.x + p.panel.width).toBeLessThanOrEqual(fig.width + 1e-6);
          expect(p.panel.data.length).toBeGreaterThan(0);
          // Nothing a panel draws sits outside its own box.
          for (const { p: q, dx, dy } of walk(p.panel.items)) {
            if (q.t !== "text") continue;
            const b = textBox(q, dx, dy);
            expect(b.x0).toBeGreaterThanOrEqual(-0.6);
            expect(b.x1).toBeLessThanOrEqual(p.panel.width + 0.6);
            expect(b.y0).toBeGreaterThanOrEqual(-0.6);
            expect(b.y1).toBeLessThanOrEqual(p.panel.height + 0.6);
          }
        }
      }
    });
  }

  it("splits a row by span, letters panels in reading order and stacks rows with a gap", () => {
    const blank = (w: number, h: number) => ({ kind: "x", title: "x", width: w, height: h, items: [], data: [], notes: [] });
    const fig = compose({ widthMm: 183, gapMm: 3, rows: [[{ build: blank, span: 2, heightMm: 40 }, { build: blank, heightMm: 30 }], [{ build: blank, heightMm: 20 }]] });
    const [a, b, c] = fig.panels;
    expect(a.panel.width / b.panel.width).toBeCloseTo(2, 6);
    expect(a.panel.width + b.panel.width + mmToPt(3)).toBeCloseTo(fig.width, 6);
    expect(b.x).toBeCloseTo(a.panel.width + mmToPt(3), 6);
    expect(a.panel.height).toBeCloseTo(mmToPt(40), 6);
    expect(b.panel.height).toBeCloseTo(mmToPt(40), 6);
    expect(c.y).toBeCloseTo(LETTER_STRIP + mmToPt(40) + mmToPt(3) + LETTER_STRIP, 6);
    expect(fig.height).toBeCloseTo(2 * LETTER_STRIP + mmToPt(60) + mmToPt(3), 6);
    expect(fig.panels.map((p) => p.letter)).toEqual(["a", "b", "c"]);
    const single = compose({ widthMm: 89, rows: [[{ build: blank, heightMm: 40 }]] });
    expect(single.panels[0].letter).toBeNull();
    expect(single.height).toBeCloseTo(mmToPt(40), 6);
  });

  it("refuses a figure taller than a page", () => {
    const blank = (w: number, h: number) => ({ kind: "x", title: "x", width: w, height: h, items: [], data: [], notes: [] });
    const fig = compose({ widthMm: 89, rows: Array.from({ length: 6 }, () => [{ build: blank, heightMm: 45 }]) });
    expect(fig.issues.map((i) => i.rule)).toContain("height");
  });

  it("labels mirrored spectra without overlaps, in 5–7 pt, with sub- and superscripts", () => {
    const fig = compose({ widthMm: 89, rows: [[{ heightMm: 55, build: mirrorPanel({ title: "m", top: annotation(0), topName: "P1", bottom: annotation(1), bottomName: "P2" }) }]] });
    const texts = walk(fig.items).filter(({ p }) => p.t === "text" && (p as { fill?: string }).fill && (p as { fill?: string }).fill !== STYLE.ink)
      .map(({ p, dx, dy }) => textBox(p as Extract<Prim, { t: "text" }>, dx, dy));
    expect(texts.length).toBeGreaterThan(8);
    for (const a of texts) for (const b of texts) if (a !== b) expect(overlaps(a, b)).toBe(false);
    expect(ionRuns({ ion_type: "y", ordinal: 8, charge: 2, loss: "H2O" })).toEqual([
      { s: "y" }, { s: "8", sub: true }, { s: "−" }, { s: "H" }, { s: "2", sub: true }, { s: "O" }, { s: "2+", sup: true }]);
    expect(fig.issues).toEqual([]);
  });

  it("chooses site-containing fragments first, then site-free controls", () => {
    expect(pickFragments(CID, 4)).toEqual([1, 2, 0, 3]);
    expect(pickFragments(CID, 2)).toEqual([1, 0]);
  });

  it("reads similarity both ways round and marks distinct pairs", () => {
    expect(similarityValue(SIM, "m2", "m1")).toEqual({ v: 0.88, star: true, p: 0.001 });
    expect(similarityValue(SIM, "m3", "m3").v).toBe(0.95);
    expect(similarityValue(SIM, "m2", "m3").v).toBeNull();
  });

  it("makes bars for both kinds of site", () => {
    expect(segmentBars(LOC).map((b) => [b.label, b.highlight])).toEqual([["V1", false], ["Y2", false], ["P3", false], ["N4", true], ["G5", false], ["AGVDK", false]]);
    expect(shiftBars([{ position: 4, residue: "N", posterior: 0.97 }, { position: 9, residue: "N", posterior: 0.03 }], 4))
      .toEqual([{ label: "N4", value: 0.97, highlight: true }, { label: "N9", value: 0.03, highlight: false }]);
  });

  it("numbers single-residue site bars so a repeated residue stays distinct", () => {
    // A typed-sequence ladder names segments by residue only (D … D); only N/D are allowed.
    const letters = [..."VYPDGAGVDK"];
    let m = 0;
    const segments = letters.map((aa) => {
      const s = seg(m, m + 100, aa, aa === "D" ? 0.5 : 0);
      m += 100;
      return { ...s, allowed: aa === "D" };
    });
    const loc = { ...LOC, segments, best_segment: 3, bracket: null };
    expect(segmentBars(loc).map((b) => [b.label, b.highlight])).toEqual([["D4", true], ["D9", false]]);
  });
});

// ---- encoders ------------------------------------------------------------------------------------

function unpackBits(data: Uint8Array, length: number): Uint8Array {
  const out: number[] = [];
  let i = 0;
  while (out.length < length) {
    const n = data[i] > 127 ? data[i] - 256 : data[i];
    i++;
    if (n >= 0) {
      for (let k = 0; k <= n; k++) out.push(data[i + k]);
      i += n + 1;
    } else if (n !== -128) {
      for (let k = 0; k < 1 - n; k++) out.push(data[i]);
      i++;
    }
  }
  return Uint8Array.from(out);
}

describe("encoders", () => {
  it("computes CRC-32", () => {
    expect(crc32(new TextEncoder().encode("hello"))).toBe(0x3610a686);
    expect(crc32(new Uint8Array())).toBe(0);
  });

  it("PackBits round-trips runs and literals", () => {
    const row = Uint8Array.from([...Array(300).fill(255), 1, 2, 3, 3, 4, ...Array(5).fill(7), 9]);
    const packed = packBits(row);
    expect(packed.length).toBeLessThan(row.length / 10);
    expect(unpackBits(packed, row.length)).toEqual(row);
    const noisy = Uint8Array.from({ length: 777 }, (_, i) => (i * 37) % 251);
    expect(unpackBits(packBits(noisy), noisy.length)).toEqual(noisy);
  });

  it("writes a 600-dpi RGB TIFF that decodes back to the pixels", () => {
    const w = 70;
    const h = 1000;
    const rgba = new Uint8Array(w * h * 4);
    for (let i = 0; i < w * h; i++) rgba.set([(i * 3) % 256, (i >> 4) % 256, 200, 255], i * 4);
    rgba[3] = 0; // a transparent pixel composites on white
    const tif = encodeTiff(rgba, w, h, 600);
    const v = new DataView(tif.buffer);
    expect(String.fromCharCode(tif[0], tif[1])).toBe("II");
    expect(v.getUint16(2, true)).toBe(42);
    const ifd = v.getUint32(4, true);
    const tags = new Map<number, { type: number; count: number; value: number }>();
    for (let k = 0; k < v.getUint16(ifd, true); k++) {
      const o = ifd + 2 + k * 12;
      const type = v.getUint16(o + 2, true);
      const count = v.getUint32(o + 4, true);
      tags.set(v.getUint16(o, true), { type, count, value: type === 3 && count === 1 ? v.getUint16(o + 8, true) : v.getUint32(o + 8, true) });
    }
    expect([...tags.keys()]).toEqual([...tags.keys()].sort((a, b) => a - b));
    expect(tags.get(256)!.value).toBe(w);
    expect(tags.get(257)!.value).toBe(h);
    expect(tags.get(259)!.value).toBe(32773);
    expect(tags.get(262)!.value).toBe(2);
    expect(tags.get(296)!.value).toBe(2);
    const xres = tags.get(282)!.value;
    expect(v.getUint32(xres, true) / v.getUint32(xres + 4, true)).toBe(600);
    const n = tags.get(273)!.count;
    const rps = tags.get(278)!.value;
    expect(n).toBe(Math.ceil(h / rps));
    const pixels: number[] = [];
    for (let s = 0; s < n; s++) {
      const off = v.getUint32(tags.get(273)!.value + 4 * s, true);
      const len = v.getUint32(tags.get(279)!.value + 4 * s, true);
      const rows = Math.min(rps, h - s * rps);
      pixels.push(...unpackBits(tif.subarray(off, off + len), rows * w * 3));
    }
    expect(pixels.slice(0, 3)).toEqual([255, 255, 255]);
    const i = 12345;
    expect(pixels.slice(i * 3, i * 3 + 3)).toEqual([(i * 3) % 256, (i >> 4) % 256, 200]);
    expect(pixels.length).toBe(w * h * 3);
  });

  it("puts a 600-dpi pHYs chunk after IHDR, replacing an old one", () => {
    const chunk = (type: string, data: number[]) => {
      const c = new Uint8Array(12 + data.length);
      const dv = new DataView(c.buffer);
      dv.setUint32(0, data.length);
      c.set(new TextEncoder().encode(type), 4);
      c.set(data, 8);
      dv.setUint32(8 + data.length, crc32(c, 4, 8 + data.length));
      return [...c];
    };
    const png = Uint8Array.from([137, 80, 78, 71, 13, 10, 26, 10, ...chunk("IHDR", Array(13).fill(1)), ...chunk("pHYs", Array(9).fill(0)), ...chunk("IEND", [])]);
    const out = pngSetDpi(png, 600);
    const dv = new DataView(out.buffer);
    const types: string[] = [];
    for (let o = 8; o < out.length;) {
      const len = dv.getUint32(o);
      const type = String.fromCharCode(...out.subarray(o + 4, o + 8));
      types.push(type);
      expect(dv.getUint32(o + 8 + len)).toBe(crc32(out, o + 4, o + 8 + len));
      if (type === "pHYs") {
        expect(dv.getUint32(o + 8)).toBe(23622);
        expect(out[o + 16]).toBe(1);
      }
      o += 12 + len;
    }
    expect(types).toEqual(["IHDR", "pHYs", "IEND"]);
  });

  it("zips files a reader can list", () => {
    const files = [{ name: "a.csv", data: new TextEncoder().encode("x,y\n1,2\n") }, { name: "README.txt", data: new TextEncoder().encode("hi") }];
    const z = zipStore(files);
    const v = new DataView(z.buffer);
    const end = z.length - 22;
    expect(v.getUint32(end, true)).toBe(0x06054b50);
    expect(v.getUint16(end + 10, true)).toBe(2);
    let o = v.getUint32(end + 16, true);
    const names: string[] = [];
    for (let k = 0; k < 2; k++) {
      expect(v.getUint32(o, true)).toBe(0x02014b50);
      const nameLen = v.getUint16(o + 28, true);
      const local = v.getUint32(o + 42, true);
      expect(v.getUint32(local, true)).toBe(0x04034b50);
      const size = v.getUint32(o + 20, true);
      const data = z.subarray(local + 30 + nameLen, local + 30 + nameLen + size);
      expect(crc32(data)).toBe(v.getUint32(o + 16, true));
      names.push(new TextDecoder().decode(z.subarray(o + 46, o + 46 + nameLen)));
      o += 46 + nameLen;
    }
    expect(names).toEqual(["a.csv", "README.txt"]);
  });

  it("writes one CSV per panel table, named by panel letter", () => {
    const fig: Figure = compose({ widthMm: 183, rows: [allPanels().slice(0, 3)] });
    const files = sourceDataFiles(fig, "VYPNGAGVDK");
    const names = files.map((f) => f.name);
    expect(names[0]).toBe("README.txt");
    expect(names).toEqual(expect.arrayContaining(["a_chromatograms.csv", "a_peaks.csv", "b_mobilograms.csv"]));
    expect(names.filter((n) => n.startsWith("c_spectrum"))).toHaveLength(2);
    const readme = new TextDecoder().decode(files[0].data);
    expect(readme).toContain("Panel c: Mirror");
    expect(toCsv({ name: "t", columns: ["a", "b"], rows: [[1, 'x,"y"'], [null, Number.NaN]] })).toBe('a,b\n1,"x,""y"""\n,\n');
  });

  it("keeps CSV text from being read as a spreadsheet formula", () => {
    expect(csvCell("=HYPERLINK(1)")).toBe("'=HYPERLINK(1)");
    expect(csvCell("@SUM(A1)")).toBe("'@SUM(A1)");
    expect(csvCell("-1+2")).toBe("'-1+2");
    expect(csvCell("+x,y")).toBe('"\'+x,y"');
    expect(csvCell(-0.25)).toBe("-0.25");
    expect(csvCell("P1 (RT 23.4)")).toBe("P1 (RT 23.4)");
  });

  it("makes a PDF page exactly the figure's physical size", async () => {
    const { jsPDF } = await import("jspdf");
    for (const mm of [89, 183]) {
      const fig = compose({ widthMm: mm, rows: [allPanels().slice(0, 2)] });
      const doc = new jsPDF(pdfPageOptions(fig.width, fig.height));
      expect(ptToMm(doc.internal.pageSize.getWidth())).toBeCloseTo(mm, 2);
      expect(ptToMm(doc.internal.pageSize.getHeight())).toBeCloseTo(ptToMm(fig.height), 2);
    }
  });
});
