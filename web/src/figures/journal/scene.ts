// A figure as a list of drawing primitives in points: one serializer (SVG, which the PDF
// and raster exports are made from) and one style check (sizes, type, line widths) for
// every journal panel. Pure, so unit-tested.

import { textWidth } from "../layout";
import { MAX_HEIGHT_MM, mmToPt, ptToMm, STYLE } from "./journal";

/** A piece of text in one style: ``sup``/``sub`` are raised/lowered and set smaller. */
export interface Run {
  s: string;
  sup?: boolean;
  sub?: boolean;
  italic?: boolean;
  bold?: boolean;
  /** Overrides the size a run gets from its text (pt). */
  size?: number;
}

export type Prim =
  | { t: "line"; x1: number; y1: number; x2: number; y2: number; stroke: string; w: number; dash?: number[] }
  | { t: "path"; d: string; stroke?: string; w?: number; fill?: string; fillOpacity?: number; dash?: number[] }
  | { t: "rect"; x: number; y: number; w: number; h: number; fill?: string; fillOpacity?: number; stroke?: string; sw?: number }
  | { t: "circle"; cx: number; cy: number; r: number; fill?: string; stroke?: string; sw?: number }
  | { t: "text"; x: number; y: number; runs: Run[]; size: number; anchor?: "start" | "middle" | "end";
      fill?: string; rotate?: -90 | 0 | 90; role?: "letter" }
  | { t: "group"; dx: number; dy: number; items: Prim[]; clip?: { x: number; y: number; w: number; h: number } };

/** Size of a raised or lowered run: smaller, but never under the 5 pt minimum. */
export function runSize(r: Run, size: number): number {
  if (r.size != null) return r.size;
  return r.sup || r.sub ? Math.max(STYLE.minText, Math.round(size * 0.75 * 2) / 2) : size;
}

export const runs = (s: string): Run[] => [{ s }];

export function runsWidth(rs: Run[], size: number): number {
  return rs.reduce((w, r) => w + textWidth(r.s, runSize(r, size)) * (r.bold ? 1.08 : 1), 0);
}

export function runsText(rs: Run[]): string {
  return rs.map((r) => r.s).join("");
}

export interface Scene {
  /** Points. */
  width: number;
  height: number;
  items: Prim[];
}

// ---- SVG -----------------------------------------------------------------------------------------

const n = (v: number) => String(Math.round(v * 100) / 100);
const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const dash = (d?: number[]) => (d && d.length ? ` stroke-dasharray="${d.map(n).join(" ")}"` : "");

/**
 * Characters outside Latin-1 that the PDF's built-in Helvetica cannot encode (jsPDF
 * garbles the whole line), with their code in the PDF's built-in Symbol font. Only the
 * PDF uses these; SVG and rasters keep the Unicode characters.
 */
export const SYMBOL_CODES: Record<string, string> = {
  "−": "-", "–": "-", "Δ": "D", "δ": "d", "α": "a", "β": "b", "γ": "g", "μ": "m", "σ": "s",
  "→": "\u00ae", "←": "\u00ac", "↑": "\u00ad", "↓": "\u00af", "≤": "\u00a3", "≥": "\u00b3", "≈": "\u00bb",
};

export const pdfEncodable = (ch: string) => (ch.codePointAt(0) ?? 0) <= 255 || ch in SYMBOL_CODES;

/** Stand-ins for characters neither Helvetica nor Symbol has (PDF only); anything else is "?". */
export const PDF_FALLBACK: Record<string, string> = {
  "—": "-", "‐": "-", "‑": "-", "‘": "'", "’": "'", "‚": ",", "“": "\"", "”": "\"", "„": "\"",
  "…": "...", "•": "\u00b7", "′": "'", "″": "\"", "\u2009": " ", "\u202f": " ", "\u200a": " ",
  "⁺": "+", "⁻": "-", "⁰": "0", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
  "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
};

/** A run's text cut where it switches between Helvetica and Symbol (PDF only); characters
 *  neither font can set become a stand-in, so one of them cannot garble the whole line. */
export function pdfSegments(s: string): { s: string; symbol: boolean }[] {
  const out: { s: string; symbol: boolean }[] = [];
  for (const ch of s) {
    const symbol = ch in SYMBOL_CODES;
    const c = symbol ? SYMBOL_CODES[ch] : (ch.codePointAt(0) ?? 0) <= 255 ? ch : PDF_FALLBACK[ch] ?? "?";
    const last = out[out.length - 1];
    if (last && last.symbol === symbol) last.s += c;
    else out.push({ s: c, symbol });
  }
  return out;
}

function textSvg(p: Extract<Prim, { t: "text" }>, pdf: boolean): string {
  let shift = 0;
  const spans = p.runs.map((r) => {
    const size = runSize(r, p.size);
    const want = r.sup ? -0.38 * p.size : r.sub ? 0.22 * p.size : 0;
    const dy = want - shift;
    shift = want;
    const segs = pdf ? pdfSegments(r.s) : [{ s: r.s, symbol: false }];
    return segs.map((g, k) => {
      const attrs = [
        size !== p.size ? ` font-size="${n(size)}"` : "",
        // svg2pdf only finds jsPDF's Symbol font by its lowercase name, in normal style
        // ("Symbol" or a bold/italic parent silently falls back to Times).
        g.symbol ? ' font-family="symbol" font-style="normal" font-weight="normal"' : "",
        r.italic && !g.symbol ? ' font-style="italic"' : "",
        r.bold && !g.symbol ? ' font-weight="bold"' : "",
        dy && k === 0 ? ` dy="${n(dy)}"` : "",
      ].join("");
      return attrs ? `<tspan${attrs}>${esc(g.s)}</tspan>` : esc(g.s);
    }).join("");
  });
  const anchor = p.anchor && p.anchor !== "start" ? ` text-anchor="${p.anchor}"` : "";
  const rot = p.rotate ? ` transform="rotate(${p.rotate} ${n(p.x)} ${n(p.y)})"` : "";
  const weight = p.role === "letter" ? ' font-weight="bold"' : "";
  return `<text x="${n(p.x)}" y="${n(p.y)}" font-size="${n(p.size)}"${anchor}${weight}${rot}` +
    ` fill="${p.fill ?? STYLE.ink}">${spans.join("")}</text>`;
}

let clipSeq = 0;

function primSvg(p: Prim, defs: string[], pdf: boolean): string {
  switch (p.t) {
    case "line":
      return `<line x1="${n(p.x1)}" y1="${n(p.y1)}" x2="${n(p.x2)}" y2="${n(p.y2)}" stroke="${p.stroke}" stroke-width="${n(p.w)}"${dash(p.dash)}/>`;
    case "path":
      return `<path d="${p.d}" fill="${p.fill ?? "none"}"${p.fillOpacity != null ? ` fill-opacity="${n(p.fillOpacity)}"` : ""}` +
        (p.stroke ? ` stroke="${p.stroke}" stroke-width="${n(p.w ?? STYLE.axis)}" stroke-linejoin="round"${dash(p.dash)}` : "") + "/>";
    case "rect":
      return `<rect x="${n(p.x)}" y="${n(p.y)}" width="${n(p.w)}" height="${n(p.h)}" fill="${p.fill ?? "none"}"` +
        (p.fillOpacity != null ? ` fill-opacity="${n(p.fillOpacity)}"` : "") +
        (p.stroke ? ` stroke="${p.stroke}" stroke-width="${n(p.sw ?? STYLE.axis)}"` : "") + "/>";
    case "circle":
      return `<circle cx="${n(p.cx)}" cy="${n(p.cy)}" r="${n(p.r)}" fill="${p.fill ?? "none"}"` +
        (p.stroke ? ` stroke="${p.stroke}" stroke-width="${n(p.sw ?? STYLE.axis)}"` : "") + "/>";
    case "text":
      return textSvg(p, pdf);
    case "group": {
      let clip = "";
      if (p.clip) {
        const id = `c${++clipSeq}`;
        defs.push(`<clipPath id="${id}"><rect x="${n(p.clip.x)}" y="${n(p.clip.y)}" width="${n(p.clip.w)}" height="${n(p.clip.h)}"/></clipPath>`);
        clip = ` clip-path="url(#${id})"`;
      }
      const inner = p.items.map((q) => primSvg(q, defs, pdf)).join("");
      return `<g${p.dx || p.dy ? ` transform="translate(${n(p.dx)} ${n(p.dy)})"` : ""}${clip}>${inner}</g>`;
    }
  }
}

/**
 * The scene as an SVG document. ``svg`` sizes it in mm (opens at print size in
 * Illustrator/Inkscape); ``raster`` and ``pdf`` give bare numbers equal to the pt
 * viewBox (what those exports draw from), and ``pdf`` sets non-Latin-1 characters in
 * the Symbol font (see ``SYMBOL_CODES``).
 */
export function toSvg(scene: Scene, mode: "svg" | "raster" | "pdf" = "svg"): string {
  clipSeq = 0;
  const defs: string[] = [];
  const physical = mode === "svg";
  const body = scene.items.map((p) => primSvg(p, defs, mode === "pdf")).join("\n");
  const w = physical ? `${n(ptToMm(scene.width))}mm` : n(scene.width);
  const h = physical ? `${n(ptToMm(scene.height))}mm` : n(scene.height);
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${w}" height="${h}" viewBox="0 0 ${n(scene.width)} ${n(scene.height)}"` +
    ` font-family="${STYLE.font}" font-size="${STYLE.text}">` +
    `${defs.length ? `<defs>${defs.join("")}</defs>` : ""}` +
    `<rect x="0" y="0" width="${n(scene.width)}" height="${n(scene.height)}" fill="#ffffff"/>\n${body}\n</svg>`;
}

// ---- style check -------------------------------------------------------------------------------

export interface StyleIssue {
  rule: "text-size" | "line-width" | "width" | "height" | "outside" | "glyph";
  message: string;
}

interface Walked {
  p: Prim;
  dx: number;
  dy: number;
}

function* walk(items: Prim[], dx = 0, dy = 0): Generator<Walked> {
  for (const p of items) {
    if (p.t === "group") yield* walk(p.items, dx + p.dx, dy + p.dy);
    else yield { p, dx, dy };
  }
}

/** Approximate box of a text primitive (absolute pt). */
export function textBox(p: Extract<Prim, { t: "text" }>, dx = 0, dy = 0) {
  const w = runsWidth(p.runs, p.size);
  const asc = p.size * 0.72;
  const desc = p.size * 0.22;
  const start = p.anchor === "middle" ? -w / 2 : p.anchor === "end" ? -w : 0;
  if (p.rotate === -90 || p.rotate === 90) {
    const s = p.rotate === -90 ? -1 : 1;
    const [a, b] = [p.y + dy + s * start, p.y + dy + s * (start + w)];
    return { x0: p.x + dx - asc, x1: p.x + dx + desc, y0: Math.min(a, b), y1: Math.max(a, b) };
  }
  return { x0: p.x + dx + start, x1: p.x + dx + start + w, y0: p.y + dy - asc, y1: p.y + dy + desc };
}

/**
 * Journal rules for one figure: every text 5-7 pt (panel letters 8 pt), no line under
 * 0.25 pt, the width of the chosen preset, at most 247 mm tall, nothing outside, and
 * only characters the vector PDF can set.
 */
export function styleCheck(scene: Scene, widthMm?: number): StyleIssue[] {
  const out: StyleIssue[] = [];
  const small = new Map<string, number>();
  const thin = new Map<string, number>();
  let outside = 0;
  const glyphs = new Set<string>();
  for (const { p, dx, dy } of walk(scene.items)) {
    if (p.t === "text") {
      const sizes = p.runs.filter((r) => r.s.trim()).map((r) => runSize(r, p.size));
      for (const s of sizes) {
        const bad = p.role === "letter" ? Math.abs(s - STYLE.letter) > 0.01
          : s < STYLE.minText - 1e-9 || s > STYLE.maxText + 1e-9;
        if (bad) small.set(`${runsText(p.runs)} (${n(s)} pt)`, s);
      }
      for (const ch of runsText(p.runs)) if (!pdfEncodable(ch)) glyphs.add(ch);
      const b = textBox(p, dx, dy);
      if (b.x0 < -0.5 || b.y0 < -0.5 || b.x1 > scene.width + 0.5 || b.y1 > scene.height + 0.5) outside++;
    } else {
      const w = p.t === "line" ? p.w : p.t === "path" ? (p.stroke ? p.w ?? STYLE.axis : null)
        : (p.t === "rect" || p.t === "circle") && p.stroke ? p.sw ?? STYLE.axis : null;
      if (w != null && w < STYLE.minLine - 1e-9) thin.set(`${p.t} ${n(w)} pt`, w);
    }
  }
  for (const k of small.keys()) out.push({ rule: "text-size", message: `text outside 5–7 pt: ${k}` });
  for (const k of thin.keys()) out.push({ rule: "line-width", message: `line under ${STYLE.minLine} pt: ${k}` });
  if (glyphs.size) out.push({ rule: "glyph", message: `characters the PDF cannot set: ${[...glyphs].join(" ")}` });
  if (outside) out.push({ rule: "outside", message: `${outside} text item(s) run past the figure's edge` });
  if (widthMm != null && Math.abs(ptToMm(scene.width) - widthMm) > 0.05) {
    out.push({ rule: "width", message: `figure is ${ptToMm(scene.width).toFixed(1)} mm wide, not ${widthMm} mm` });
  }
  if (scene.height > mmToPt(MAX_HEIGHT_MM) + 0.01) {
    out.push({ rule: "height", message: `figure is ${ptToMm(scene.height).toFixed(0)} mm tall (at most ${MAX_HEIGHT_MM} mm)` });
  }
  return out;
}
