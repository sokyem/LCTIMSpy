// Synthetic inputs for journal panel tests (not data from any experiment).

import type { Localization } from "../../api/client";
import type { Annotation, MsmsPeak } from "../msms";
import { cidDeltaPanel, cidMobilogramsPanel, type CidResult } from "./cid";
import type { Slot } from "./compose";
import { PEAK_COLORS, STYLE } from "./journal";
import { mirrorPanel } from "./mirror";
import { similarityPanel } from "./similarity";
import { posteriorPanel, ratioPanel, segmentBars } from "./sites";
import { tracePanel } from "./trace";

export const peak = (mz: number, intensity: number, ion?: [string, number, number?, string?]): MsmsPeak => ({
  mz, intensity, rel: 0, label: ion ? `${ion[0]}${ion[1]}` : null, ion_type: ion?.[0] ?? null, ordinal: ion?.[1] ?? null,
  charge: ion ? ion[2] ?? 1 : null, loss: ion?.[3] ?? null, theo_mz: ion ? mz : null, ppm: ion ? 1.2 : null, alternatives: [],
  isotope_of: null, precursor_region: false,
});

export function annotation(seed: number): Annotation {
  const peaks = [
    peak(175.12, 300 + seed, ["y", 1]), peak(263.14, 900, ["b", 2]), peak(300.5, 80), peak(361.2, 700, ["y", 3]),
    ...Array.from({ length: 30 }, (_, i) => peak(380 + i * 18, 120 + ((i * 7 + seed) % 9) * 70, [i % 2 ? "b" : "y", 3 + (i >> 1), i % 6 === 0 ? 2 : 1])),
    peak(902.4, 400, ["y", 8, 1, "H2O"]),
  ];
  return {
    precursor_id: "p", molecule_id: `m${seed}`, molecule: "VYPNGAGVDK", sequence: "VYPNGAGVDK", precursor_mz: 517.27, charge: 2,
    replicate_id: "r0", replicate: "Run 1", spectrum_id: 10 + seed, rt: 23.4, mobility: 0.85, collision_energy: 30, tol_ppm: 20,
    note: null, peaks, residues: [..."VYPNGAGVDK"].map((aa, i) => ({ aa, mods: i === 3 && seed ? ["Deamidated"] : [] })),
    ions: [
      { ion_type: "b", ordinal: 2, charge: 1, loss: null, mz: 263.14, label: "b2", peak: 1, ppm: 1 },
      { ion_type: "b", ordinal: 5, charge: 1, loss: null, mz: 531.3, label: "b5", peak: 5, ppm: 1 },
      { ion_type: "y", ordinal: 3, charge: 1, loss: null, mz: 361.2, label: "y3", peak: 3, ppm: 1 },
      { ion_type: "y", ordinal: 7, charge: 1, loss: null, mz: 660.3, label: "y7", peak: null, ppm: null },
    ],
    summary: { n_peaks: peaks.length, n_annotated: 30, explained_fraction: 0.8, cleavage_sites: [2, 5], n_sites: 9, series: {} },
  };
}

export const seg = (start: number, end: number, label: string, posterior = 0, kind: "residue" | "n-term" | "c-term" = "residue") =>
  ({ start, end, kind, residues: [label], n_residues: 1, label, posterior, allowed: true });

export const LOC: Localization = {
  mode: "isoasp", mode_reason: "", confidence: "moderate", notes: [], residues: ["N"], evidence_log_lr: 4, denovo: null,
  segments: [seg(0, 0, "N-term", 0, "n-term"), seg(0, 99.07, "V1"), seg(99.07, 262.13, "Y2"), seg(262.13, 359.18, "P3", 0.02),
             seg(359.18, 473.23, "N4", 0.9), seg(473.23, 530.25, "G5", 0.08), seg(530.25, 1000, "AGVDK"), seg(1000, 1000, "C-term", 0, "c-term")],
  fragments: [
    { index: 0, mz: 263.1, series: "b", prefix: 262.13, log2_ratio: 0.1, se: 0.2, changed: false, label: "b2" },
    { index: 1, mz: 474.2, series: "b", prefix: 473.23, log2_ratio: 1.6, se: 0.3, changed: true, label: "b4", contains_best: true },
    { index: 2, mz: 660.3, series: "y", prefix: 359.18, log2_ratio: -1.2, se: 0.25, changed: true, label: "y7", contains_best: true },
    { index: 3, mz: 489.3, series: "y", prefix: 530.25, log2_ratio: -0.05, se: 0.2, changed: false, label: "y5" },
  ],
  bracket: { segments: [4], posterior: 0.9, residue_index: [3], label: "N4" },
  best_segment: 4,
  ladder: null,
};

export const frag = (label: string, mz: number, site: boolean, verdict: "differs" | "same" | "not observed", rel: number | null, prefix: number) => ({
  mz, charge: 1, series: label[0] as "b" | "y", label, prefix, contains_site: site, changed_in_dda: site, coelution: 0.99,
  mobility_a: 0.7, mobility_b: rel == null ? null : 0.7 * (1 + rel / 100), delta_mobility: rel == null ? null : 0.007 * rel,
  rel_diff_pct: rel, ccs_a: 200, ccs_b: 203, delta_ccs: 3, n_populations: null, verdict,
});

export const mob = (c1: number, c2: number) => {
  const x = Array.from({ length: 60 }, (_, i) => 0.6 + i * 0.005);
  const g = (c: number) => x.map((v) => 1000 * Math.exp(-0.5 * ((v - c) / 0.008) ** 2));
  return { a: { x, y: g(c1) }, b: { x, y: g(c2) } };
};

export const CID: CidResult = {
  dataset_id: "cid", replicate_id: "r0", verdict: "supports", notes: [],
  rt_map: { shared: false, offset: 0.4, method: "precursor", a: [2.6, 2.9, 2.7, 0.05, 0.05], b: [3.1, 3.4, 3.2, 0.05, 0.05] },
  fragments: [frag("b2", 263.1, false, "same", 0.1, 262.13), frag("b4", 474.2, true, "differs", 3.9, 473.23),
              frag("y7", 660.3, true, "differs", 3.4, 359.18), frag("y5", 489.3, false, "same", -0.2, 530.25),
              frag("b6", 602.3, true, "not observed", null, 600)],
  mobilograms: [{ mz: 263.1, ...mob(0.67, 0.67) }, { mz: 474.2, ...mob(0.76, 0.79) }, { mz: 660.3, ...mob(0.85, 0.88) },
                { mz: 489.3, ...mob(0.77, 0.77) }, { mz: 602.3, ...mob(0.82, 0.82) }],
};

export const SIM = {
  title: "MS/MS similarity",
  peaks: [{ molecule_id: "m1", label: "P1" }, { molecule_id: "m2", label: "P2" }, { molecule_id: "m3", label: "P3" }],
  within: { m1: 0.96, m2: 0.93, m3: 0.95 } as Record<string, number | null>,
  pairs: [
    { a: "m1", b: "m2", cosine: 0.9, cross_median: 0.88, p: 0.001, distinct: true },
    { a: "m1", b: "m3", cosine: 0.95, cross_median: 0.94, p: 0.4, distinct: false },
    { a: "m2", b: "m3", cosine: null, cross_median: null, p: null, distinct: null },
  ],
};

export const eic = (apex: number, h: number) => {
  const x = Array.from({ length: 300 }, (_, i) => 1.5 + i * 0.01);
  return { x, y: x.map((v) => h * Math.exp(-0.5 * ((v - apex) / 0.05) ** 2) + h * 0.6 * Math.exp(-0.5 * ((v - apex - 0.5) / 0.05) ** 2)) };
};

export function allPanels(): Slot[] {
  return [
    { heightMm: 32, build: tracePanel({ kind: "eic", title: "EIC", series: [{ label: "Run 1", color: STYLE.ink, ...eic(2.8, 3.2e6) }, { label: "Run 2", color: STYLE.muted, dash: [2, 1], ...eic(2.83, 2.9e6) }],
      regions: [{ label: "P1", x0: 2.7, x1: 2.9, apex: 2.8, color: PEAK_COLORS[0] }, { label: "P2", x0: 3.2, x1: 3.4, apex: 3.3, color: PEAK_COLORS[1] }] }) },
    { heightMm: 32, build: tracePanel({ kind: "mobilogram", title: "Mobilograms", relative: true,
      series: [{ label: "P1", color: PEAK_COLORS[0], ...mob(0.85, 0.85).a }, { label: "P2", color: PEAK_COLORS[1], ...mob(0.868, 0.868).a }] }) },
    { heightMm: 55, build: mirrorPanel({ title: "Mirror", top: annotation(0), topName: "P1 · RT 23.41 min", bottom: annotation(1), bottomName: "P2 · RT 24.02 min", site: [3] }) },
    { heightMm: 34, build: ratioPanel({ title: "Fragment ratios", loc: LOC, aName: "P1", bName: "P2" }) },
    { heightMm: 30, build: posteriorPanel({ title: "Isomer site", bars: segmentBars(LOC) }) },
    { heightMm: 34, build: cidDeltaPanel({ title: "CID-TIMS Δ1/K0", cid: CID, loc: LOC }) },
    { heightMm: 36, build: cidMobilogramsPanel({ title: "CID-TIMS mobilograms", cid: CID, aName: "P1", bName: "P2" }) },
    { heightMm: 36, build: similarityPanel(SIM) },
  ];
}
