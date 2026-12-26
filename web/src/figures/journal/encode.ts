// File encoders for figure export, without dependencies: a stored ZIP (source data),
// the resolution chunk of a PNG, an RGB TIFF (PackBits) at a set resolution, and CSV.
// Pure (byte arrays in, byte arrays out), so unit-tested.

import { panelLetter } from "./compose";
import type { Figure } from "./compose";
import type { Cell, SourceTable } from "./plot";

// ---- CRC-32 (ZIP, PNG) -----------------------------------------------------------------------

const CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c >>> 0;
  }
  return t;
})();

export function crc32(data: Uint8Array, start = 0, end = data.length): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

const utf8 = (s: string) => new TextEncoder().encode(s);

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((a, p) => a + p.length, 0));
  let o = 0;
  for (const p of parts) {
    out.set(p, o);
    o += p.length;
  }
  return out;
}

// ---- ZIP (stored) ------------------------------------------------------------------------------

export interface ZipFile {
  name: string;
  data: Uint8Array;
}

/** A ZIP of ``files`` without compression (CSV source data is small). */
export function zipStore(files: ZipFile[], date = new Date(1980, 0, 1)): Uint8Array {
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | Math.floor(date.getSeconds() / 2);
  const day = ((Math.max(1980, date.getFullYear()) - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const locals: Uint8Array[] = [];
  const centrals: Uint8Array[] = [];
  let offset = 0;
  for (const f of files) {
    const name = utf8(f.name);
    const crc = crc32(f.data);
    const local = new Uint8Array(30 + name.length);
    const lv = new DataView(local.buffer);
    lv.setUint32(0, 0x04034b50, true);
    lv.setUint16(4, 20, true);
    lv.setUint16(6, 0x0800, true); // UTF-8 names
    lv.setUint16(8, 0, true); // stored
    lv.setUint16(10, time, true);
    lv.setUint16(12, day, true);
    lv.setUint32(14, crc, true);
    lv.setUint32(18, f.data.length, true);
    lv.setUint32(22, f.data.length, true);
    lv.setUint16(26, name.length, true);
    local.set(name, 30);
    const central = new Uint8Array(46 + name.length);
    const cv = new DataView(central.buffer);
    cv.setUint32(0, 0x02014b50, true);
    cv.setUint16(4, 20, true);
    cv.setUint16(6, 20, true);
    cv.setUint16(8, 0x0800, true);
    cv.setUint16(10, 0, true);
    cv.setUint16(12, time, true);
    cv.setUint16(14, day, true);
    cv.setUint32(16, crc, true);
    cv.setUint32(20, f.data.length, true);
    cv.setUint32(24, f.data.length, true);
    cv.setUint16(28, name.length, true);
    cv.setUint32(42, offset, true);
    central.set(name, 46);
    locals.push(local, f.data);
    centrals.push(central);
    offset += local.length + f.data.length;
  }
  const dir = concat(centrals);
  const end = new Uint8Array(22);
  const ev = new DataView(end.buffer);
  ev.setUint32(0, 0x06054b50, true);
  ev.setUint16(8, files.length, true);
  ev.setUint16(10, files.length, true);
  ev.setUint32(12, dir.length, true);
  ev.setUint32(16, offset, true);
  return concat([...locals, dir, end]);
}

// ---- PNG resolution ----------------------------------------------------------------------------

/** The PNG with a pHYs chunk saying ``dpi`` (replacing any it had), after IHDR. */
export function pngSetDpi(png: Uint8Array, dpi: number): Uint8Array {
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  const chunks: Uint8Array[] = [png.subarray(0, 8)];
  let o = 8;
  let done = false;
  while (o + 8 <= png.length) {
    const len = view.getUint32(o);
    const type = String.fromCharCode(...png.subarray(o + 4, o + 8));
    const whole = png.subarray(o, o + 12 + len);
    if (type !== "pHYs") chunks.push(whole);
    if (type === "IHDR" && !done) {
      const c = new Uint8Array(21);
      const cv = new DataView(c.buffer);
      cv.setUint32(0, 9);
      c.set(utf8("pHYs"), 4);
      const ppm = Math.round(dpi / 0.0254);
      cv.setUint32(8, ppm);
      cv.setUint32(12, ppm);
      c[16] = 1; // metre
      cv.setUint32(17, crc32(c, 4, 17));
      chunks.push(c);
      done = true;
    }
    o += 12 + len;
  }
  return concat(chunks);
}

// ---- TIFF ----------------------------------------------------------------------------------------

/** PackBits (TIFF compression 32773) of one row. */
export function packBits(row: Uint8Array): Uint8Array {
  const out: number[] = [];
  let i = 0;
  const n = row.length;
  while (i < n) {
    let run = 1;
    while (i + run < n && run < 128 && row[i + run] === row[i]) run++;
    if (run >= 2) {
      out.push(257 - run, row[i]);
      i += run;
      continue;
    }
    let lit = 1;
    while (i + lit < n && lit < 128 && !(i + lit + 1 < n && row[i + lit] === row[i + lit + 1])) lit++;
    out.push(lit - 1);
    for (let k = 0; k < lit; k++) out.push(row[i + k]);
    i += lit;
  }
  return Uint8Array.from(out);
}

/**
 * An RGB TIFF (8 bits, PackBits, little-endian) of RGBA pixels composited on white,
 * with X/YResolution = ``dpi`` per inch.
 */
export function encodeTiff(rgba: Uint8Array | Uint8ClampedArray, width: number, height: number, dpi: number): Uint8Array {
  const rowsPerStrip = Math.max(1, Math.floor(65536 / (width * 3)));
  const nStrips = Math.ceil(height / rowsPerStrip);
  const strips: Uint8Array[] = [];
  const row = new Uint8Array(width * 3);
  for (let s = 0; s < nStrips; s++) {
    const parts: Uint8Array[] = [];
    for (let y = s * rowsPerStrip; y < Math.min(height, (s + 1) * rowsPerStrip); y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const a = rgba[i + 3] / 255;
        row[x * 3] = Math.round(rgba[i] * a + 255 * (1 - a));
        row[x * 3 + 1] = Math.round(rgba[i + 1] * a + 255 * (1 - a));
        row[x * 3 + 2] = Math.round(rgba[i + 2] * a + 255 * (1 - a));
      }
      parts.push(packBits(row));
    }
    strips.push(concat(parts));
  }
  const tags: [number, number, number, number | number[]][] = []; // tag, type, count, value(s)
  const SHORT = 3;
  const LONG = 4;
  const RATIONAL = 5;
  const nTags = 13;
  const ifdOffset = 8;
  const ifdSize = 2 + nTags * 12 + 4;
  let extra = ifdOffset + ifdSize;
  const bpsOffset = extra;
  extra += 6;
  const xresOffset = extra;
  extra += 8;
  const yresOffset = extra;
  extra += 8;
  const offsetsOffset = extra;
  extra += 4 * nStrips;
  const countsOffset = extra;
  extra += 4 * nStrips;
  let dataOffset = extra;
  const stripOffsets = strips.map((s) => {
    const o = dataOffset;
    dataOffset += s.length;
    return o;
  });
  tags.push([256, LONG, 1, width], [257, LONG, 1, height], [258, SHORT, 3, bpsOffset], [259, SHORT, 1, 32773],
            [262, SHORT, 1, 2], [273, LONG, nStrips, nStrips === 1 ? stripOffsets[0] : offsetsOffset], [277, SHORT, 1, 3],
            [278, LONG, 1, rowsPerStrip], [279, LONG, nStrips, nStrips === 1 ? strips[0].length : countsOffset],
            [282, RATIONAL, 1, xresOffset], [283, RATIONAL, 1, yresOffset], [284, SHORT, 1, 1], [296, SHORT, 1, 2]);
  const head = new Uint8Array(extra);
  const v = new DataView(head.buffer);
  v.setUint8(0, 0x49);
  v.setUint8(1, 0x49);
  v.setUint16(2, 42, true);
  v.setUint32(4, ifdOffset, true);
  v.setUint16(ifdOffset, nTags, true);
  tags.forEach(([tag, type, count, value], k) => {
    const o = ifdOffset + 2 + k * 12;
    v.setUint16(o, tag, true);
    v.setUint16(o + 2, type, true);
    v.setUint32(o + 4, count, true);
    if (type === SHORT && count === 1) v.setUint16(o + 8, value as number, true);
    else v.setUint32(o + 8, value as number, true);
  });
  v.setUint32(ifdOffset + 2 + nTags * 12, 0, true);
  for (let k = 0; k < 3; k++) v.setUint16(bpsOffset + 2 * k, 8, true);
  v.setUint32(xresOffset, dpi, true);
  v.setUint32(xresOffset + 4, 1, true);
  v.setUint32(yresOffset, dpi, true);
  v.setUint32(yresOffset + 4, 1, true);
  stripOffsets.forEach((o, k) => v.setUint32(offsetsOffset + 4 * k, o, true));
  strips.forEach((s, k) => v.setUint32(countsOffset + 4 * k, s.length, true));
  return concat([head, ...strips]);
}

// ---- source data -------------------------------------------------------------------------------

/** One CSV cell. Text that a spreadsheet would read as a formula (=, +, -, @, tab, CR at the
 *  start) gets a leading apostrophe; numbers are left alone so negative values stay numeric. */
export function csvCell(v: Cell): string {
  if (v == null) return "";
  let s = typeof v === "number" ? (Number.isFinite(v) ? String(v) : "") : String(v);
  if (typeof v !== "number" && /^[=+\-@\t\r]/.test(s)) s = `'${s}`;
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

export function toCsv(t: SourceTable): string {
  return [t.columns.map((c) => csvCell(c)).join(","), ...t.rows.map((r) => r.map((c) => csvCell(c)).join(","))].join("\n") + "\n";
}

export const safeName = (s: string) => s.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^_+|_+$/g, "").slice(0, 60) || "data";

/** One CSV per table of every panel (``a_chromatograms.csv`` ...) and a README naming them. */
export function sourceDataFiles(fig: Figure, title: string): ZipFile[] {
  const files: ZipFile[] = [];
  const readme = [`Source data: ${title}`, `Figure width ${fig.widthMm} mm.`, ""];
  fig.panels.forEach((p, i) => {
    const tag = p.letter ?? panelLetter(i);
    readme.push(`Panel ${tag}: ${p.panel.title}`);
    const used = new Set<string>();
    for (const t of p.panel.data) {
      let name = `${tag}_${safeName(t.name)}`;
      for (let k = 2; used.has(name); k++) name = `${tag}_${safeName(t.name)}_${k}`;
      used.add(name);
      files.push({ name: `${name}.csv`, data: utf8(toCsv(t)) });
      readme.push(`  ${name}.csv  (${t.rows.length} rows: ${t.columns.join(", ")})`);
    }
  });
  readme.push("", "Putative assignments from LCTIMSpy; isomer identities need standards to confirm.");
  return [{ name: "README.txt", data: utf8(readme.join("\n") + "\n") }, ...files];
}
