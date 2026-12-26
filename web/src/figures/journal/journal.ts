// Journal figure specifications (Nature's artwork guide): physical sizes, type and line
// rules, and the colour-blind-safe colours every journal panel uses. Units are points
// (1/72 in), so an SVG whose user units are pt is exactly the printed size.

export const PT_PER_MM = 72 / 25.4;
export const mmToPt = (mm: number) => mm * PT_PER_MM;
export const ptToMm = (pt: number) => pt / PT_PER_MM;

export type PresetId = "single" | "onehalf" | "double" | "custom";

export interface Preset {
  id: PresetId;
  name: string;
  widthMm: number;
}

/** Nature: single column 89 mm, 1.5 column 120 mm (also 136 mm is accepted), double 183 mm. */
export const PRESETS: Record<Exclude<PresetId, "custom">, Preset> = {
  single: { id: "single", name: "Single column (89 mm)", widthMm: 89 },
  onehalf: { id: "onehalf", name: "1.5 column (120 mm)", widthMm: 120 },
  double: { id: "double", name: "Double column (183 mm)", widthMm: 183 },
};

/** Tallest figure that fits a page with its legend. */
export const MAX_HEIGHT_MM = 247;
export const MIN_CUSTOM_MM = 30;

export function presetWidthMm(id: PresetId, customMm?: number): number {
  if (id === "custom") return Math.max(MIN_CUSTOM_MM, Math.min(PRESETS.double.widthMm, customMm ?? PRESETS.single.widthMm));
  return PRESETS[id].widthMm;
}

export const STYLE = {
  font: "Arial, Helvetica, sans-serif",
  /** Text sizes (pt): 5-7 pt everywhere, panel letters 8 pt bold. */
  minText: 5,
  maxText: 7,
  text: 6,
  small: 5,
  letter: 8,
  /** Line widths (pt): nothing under 0.25 pt prints reliably. */
  minLine: 0.25,
  axis: 0.5,
  tickLen: 2.5,
  stick: 0.5,
  faintStick: 0.35,
  trace: 0.75,
  ink: "#000000",
  muted: "#4d4d4d",
  /** Context grey: unassigned peaks, the zero line, shading of a bracket. */
  faint: "#a6a6a6",
  wash: "#ececec",
  shade: 0.16,
};

/**
 * Okabe & Ito's colour-blind-safe colours without black and yellow, in a fixed order
 * (validated: no adjacent pair under ΔE 8 for protan/deutan/tritan vision). Orange and
 * sky blue are under 3:1 against white, so every peak also carries a text label.
 * Isomer peaks P1, P2, ... take these in order and never cycle.
 */
export const PEAK_COLORS = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9"];

export function peakColor(index: number): string {
  return PEAK_COLORS[index] ?? STYLE.muted;
}

/** Fragment ion series: b blue, y vermilion (the field's convention), then the rest. */
export const ION_COLORS: Record<string, string> = {
  b: "#0072B2", y: "#D55E00", a: "#009E73", c: "#CC79A7", x: "#E69F00", z: "#56B4E9", M: STYLE.muted,
};

/** Sequential single-hue ramp (light -> dark blue) for matrices, as [stop, colour]. */
export const SEQ_BLUE: [number, string][] = [[0, "#f2f7fb"], [0.5, "#7fb2d8"], [1, "#0b4a79"]];

function hex(c: string): [number, number, number] {
  const v = parseInt(c.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
}

export function rampColor(t: number, ramp = SEQ_BLUE): string {
  const x = Math.max(0, Math.min(1, Number.isFinite(t) ? t : 0));
  let k = 0;
  while (k < ramp.length - 2 && x > ramp[k + 1][0]) k++;
  const [t0, c0] = ramp[k];
  const [t1, c1] = ramp[k + 1];
  const f = t1 > t0 ? (x - t0) / (t1 - t0) : 0;
  const a = hex(c0);
  const b = hex(c1);
  return "#" + a.map((v, i) => Math.round(v + (b[i] - v) * f).toString(16).padStart(2, "0")).join("");
}

/** Relative luminance, for choosing black or white text on a filled cell. */
export function luminance(c: string): number {
  const [r, g, b] = hex(c).map((v) => {
    const s = v / 255;
    return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}
