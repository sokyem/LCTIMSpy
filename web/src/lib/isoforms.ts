// Sequence -> isomers: the server's preview and site-result shapes, and the pure pieces of
// the guided view (figure panels from fetched data, their layout, the report CSV).
// Unit-tested; the view only fetches and renders.

import type { FragmentChange, FragmentSummary, Localization } from "../api/client";
import type { IsomerGroup, PrecursorRow, Project } from "../doc/types";
import type { CidResult } from "../figures/journal/cid";
import { cidDeltaPanel, cidMobilogramsPanel, pickFragments } from "../figures/journal/cid";
import type { Slot } from "../figures/journal/compose";
import { peakColor, STYLE } from "../figures/journal/journal";
import { mirrorPanel } from "../figures/journal/mirror";
import { MOBILITY_LABEL } from "../figures/journal/plot";
import { similarityPanel, type SimilarityPair } from "../figures/journal/similarity";
import { posteriorPanel, ratioPanel, segmentBars, shiftBars } from "../figures/journal/sites";
import { tracePanel, type TraceRegion, type TraceSeries } from "../figures/journal/trace";
import type { Annotation } from "../figures/msms";

// ---- preview (POST /isoforms/preview -> GET /isoforms/previews/{id}) -------------------------

export interface IsoformForm {
  kind: string;
  sequence: string;
  position: number | null;
  residue: string | null;
  label: string;
}

export interface IsoformPeak {
  id: string;
  rt: number;
  im: number | null;
  im_by_charge: Record<string, number | null>;
  area: number;
  rel_area: number;
  snr: number;
  n_runs: number;
  mobility_split: boolean;
  charges: number[];
  kept: boolean;
}

export interface IsoformGroupPreview {
  key: string;
  label: string;
  kind: string;
  delta: number;
  neutral_mass: number;
  forms: IsoformForm[];
  mz: Record<string, number>;
  charges: number[];
  primary_charge: number | null;
  peaks: IsoformPeak[];
  flags: string[];
}

export interface IsoformSequencePreview {
  input: string;
  sequence: string | null;
  charges: number[];
  error: string | null;
  groups: IsoformGroupPreview[];
}

export interface IsoformPreview {
  preview_id: string;
  sequences: IsoformSequencePreview[];
  runs: string[];
}

/** "<sequence index>/<group key>" -> chosen peak ids, as POST /isoforms/add takes it. */
export type PeakSelection = Record<string, string[]>;

export const selectionKey = (seqIndex: number, groupKey: string) => `${seqIndex}/${groupKey}`;

/** The preview's own defaults (peaks marked ``kept``). */
export function defaultSelection(p: IsoformPreview): PeakSelection {
  const out: PeakSelection = {};
  p.sequences.forEach((s, i) => s.groups.forEach((g) => (out[selectionKey(i, g.key)] = g.peaks.filter((k) => k.kept).map((k) => k.id))));
  return out;
}

export const selectedCount = (sel: PeakSelection) => Object.values(sel).reduce((n, ids) => n + ids.length, 0);

/** "VYPNGAGVK 2+ 3+" lines: blank and # lines do not count. */
export const sequenceLines = (text: string) => text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l && !l.startsWith("#"));

/** "2 3", "2+,3+" -> [2, 3] (1-6, sorted, unique); null when nothing valid. */
export function parseCharges(text: string): number[] | null {
  const zs = [...new Set((text.match(/\d+/g) ?? []).map(Number).filter((z) => z >= 1 && z <= 6))].sort((a, b) => a - b);
  return zs.length ? zs : null;
}

// ---- site results (GET /sites, GET /sites/{group}) -------------------------------------------

export interface SitePeak {
  molecule_id: string;
  label: string;
  sequence: string | null;
  n_spectra: number;
  n_used: number;
  intensity: number;
  best: { replicate_id: string; spectrum_id: number } | null;
}

export interface ShiftCandidateResult {
  position: number;
  sequence: string;
  label: string;
  n_ions: number;
  score: number | null;
  posterior: number | null;
  matched: { label: string; rel: number }[];
}

export interface ShiftSite {
  candidates: ShiftCandidateResult[];
  best: number | null;
  posterior: number | null;
  spectra_agree: number | null;
  n_spectra: number;
  notes: string[];
}

export interface SiteComparison {
  reference: string;
  other: string;
  fragment_changes: FragmentChange[];
  fragment_summary: FragmentSummary;
  localization: Localization | null;
  cid_tims?: CidResult[];
}

export interface SiteResult {
  group_id: string;
  label: string;
  charge: number | null;
  precursor_mz: number | null;
  peaks: SitePeak[];
  similarity: { within: Record<string, number | null>; pairs: (SimilarityPair & { n_matched?: number })[] } | null;
  shift_site: Record<string, ShiftSite>;
  comparisons: SiteComparison[];
  reference: string | null;
  mode: string | null;
  mode_reason: string | null;
  notes: string[];
  stale: boolean;
  computed?: string | null;
}

export interface SiteSummary {
  group_id: string;
  label: string;
  stale: boolean;
  mode: string | null;
  sites: { label: string | null; residues: string[] | null; confidence: string | null }[];
  shift_site: Record<string, { best: number | null; posterior: number | null }>;
  distinct: (boolean | null)[];
}

/** Groups added from typed sequences, family by family (as typed, then by mass shift). */
export function isoformGroups(project: Project | null): IsomerGroup[] {
  return (project?.groups ?? []).filter((g) => g.origin);
}

/** The groups of one typed sequence. */
export function familyOf(project: Project | null, group: IsomerGroup): IsomerGroup[] {
  const seq = group.origin?.sequence;
  return isoformGroups(project).filter((g) => g.origin?.sequence === seq);
}

export const peakLabel = (g: IsomerGroup, moleculeId: string) => {
  const m = g.molecules.find((x) => x.id === moleculeId);
  return m?.isomer_label ?? m?.name ?? moleculeId;
};

/** A precursor of ``moleculeId`` at ``charge`` (or its first). */
export function precursorOf(g: IsomerGroup, moleculeId: string, charge: number | null) {
  const m = g.molecules.find((x) => x.id === moleculeId);
  return m?.precursors.find((p) => p.charge === charge) ?? m?.precursors[0] ?? null;
}

/** Candidate residues get their letter from the typed sequence (forms carry D at the site). */
export function shiftCandidates(g: IsomerGroup, s: ShiftSite) {
  const residue = (pos: number) => g.origin?.forms.find((f) => f.position === pos)?.residue ?? null;
  return s.candidates.map((c) => ({ position: c.position, residue: residue(c.position), posterior: c.posterior }));
}

export const siteLabel = (loc: Localization | null | undefined) =>
  loc?.bracket && loc.confidence !== "not localisable" ? loc.bracket.label : null;

/** Mean of finite values (null when none). */
export function mean(xs: (number | null | undefined)[]): number | null {
  const v = xs.filter((x): x is number => x != null && Number.isFinite(x));
  return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
}

/** Per molecule of the group: RT, 1/K0, CCS and area averaged over the replicates with a peak. */
export function peakStats(g: IsomerGroup, rows: PrecursorRow[] | null, charge: number | null) {
  return g.molecules.map((m) => {
    const mine = (rows ?? []).filter((r) => r.molecule_id === m.id && (charge == null || r.charge === charge) && r.peak_id && !r.excluded);
    return {
      molecule_id: m.id, label: m.isomer_label ?? m.name, sequence: m.sequence, n: mine.length,
      rt: mean(mine.map((r) => r.apex_rt)), im: mean(mine.map((r) => r.mean_im)), ccs: mean(mine.map((r) => r.ccs)),
      area: mean(mine.map((r) => r.total_area)),
    };
  });
}

// ---- figure ------------------------------------------------------------------------------------

export type PanelId = "eic" | "mobilogram" | "mirror" | "ratio" | "site" | "shift" | "cid-delta" | "cid-mob" | "similarity";

export interface PanelDef {
  id: PanelId;
  name: string;
  /** Takes a whole row at 120 mm and wider (the others pair up). */
  wide: boolean;
}

export const PANELS: PanelDef[] = [
  { id: "eic", name: "Extracted ion chromatogram", wide: true },
  { id: "mobilogram", name: "Mobilograms per peak", wide: false },
  { id: "mirror", name: "Annotated MS/MS (mirror)", wide: true },
  { id: "ratio", name: "Fragment change along the sequence", wide: false },
  { id: "site", name: "Isomer site probability", wide: false },
  { id: "shift", name: "Deamidation / succinimide site", wide: false },
  { id: "cid-delta", name: "CID-TIMS Δ1/K0 per fragment", wide: false },
  { id: "cid-mob", name: "CID-TIMS fragment mobilograms", wide: true },
  { id: "similarity", name: "MS/MS similarity", wide: false },
];

/** The default figure: what tells the story, and fits 247 mm at 183 mm wide. */
export const DEFAULT_PANELS: PanelId[] = ["eic", "mirror", "ratio", "site", "cid-delta", "similarity"];

export interface FigureData {
  group: IsomerGroup;
  result: SiteResult | null;
  /** The comparison shown (reference vs one other peak). */
  comparison: SiteComparison | null;
  /** Molecule whose mass-shift site is shown. */
  shiftMolecule: string | null;
  eic: { series: TraceSeries[]; regions: TraceRegion[] } | null;
  mobilograms: TraceSeries[] | null;
  mirror: { top: Annotation; topName: string; bottom: Annotation | null; bottomName: string } | null;
}

export const cidOf = (c: SiteComparison | null): CidResult | null => c?.cid_tims?.find((x) => x.fragments.length > 0) ?? c?.cid_tims?.[0] ?? null;

/** Which panels the data can draw. */
export function availablePanels(d: FigureData): Set<PanelId> {
  const out = new Set<PanelId>();
  const loc = d.comparison?.localization ?? null;
  const cid = cidOf(d.comparison);
  if (d.eic?.series.some((s) => s.x.length)) out.add("eic");
  if (d.mobilograms?.some((s) => s.x.length)) out.add("mobilogram");
  if (d.mirror) out.add("mirror");
  if (loc && loc.fragments.length) out.add("ratio");
  if (loc && loc.segments.length) out.add("site");
  if (d.shiftMolecule && d.result?.shift_site[d.shiftMolecule]?.candidates.length) out.add("shift");
  if (cid && cid.fragments.some((f) => f.rel_diff_pct != null)) out.add("cid-delta");
  if (cid?.mobilograms?.length) out.add("cid-mob");
  if (d.result?.similarity && d.result.peaks.length > 1) out.add("similarity");
  return out;
}

/** Panel height for a panel ``widthMm`` wide. */
export function panelHeightMm(id: PanelId, widthMm: number): number {
  // Single column: the default panels stacked must stay under 247 mm.
  const wide = widthMm >= 120;
  switch (id) {
    case "eic": return wide ? 40 : 30;
    case "mirror": return wide ? 62 : 52;
    case "cid-mob": return wide ? 36 : 40;
    case "similarity": return wide ? 36 : 34;
    case "site":
    case "shift": return wide ? 30 : 26;
    default: return wide ? 34 : 32;
  }
}

/** The panel builder for ``id`` (null when the data lacks it). */
export function panelSlot(id: PanelId, d: FigureData, widthMm: number): Slot | null {
  const g = d.group;
  const c = d.comparison;
  const loc = c?.localization ?? null;
  const name = (mid: string | undefined | null) => (mid ? peakLabel(g, mid) : "");
  const heightMm = panelHeightMm(id, widthMm);
  const cid = cidOf(c);
  switch (id) {
    case "eic":
      return d.eic ? { heightMm, build: tracePanel({ kind: "eic", title: "Extracted ion chromatogram", series: d.eic.series, regions: d.eic.regions, legend: d.eic.series.length > 1 }) } : null;
    case "mobilogram":
      return d.mobilograms ? { heightMm, build: tracePanel({ kind: "mobilogram", title: "Mobilograms", series: d.mobilograms, relative: true, xLabel: MOBILITY_LABEL }) } : null;
    case "mirror":
      return d.mirror ? { heightMm, build: mirrorPanel({ title: "Annotated MS/MS", ...d.mirror, site: loc?.bracket?.residue_index ?? [] }) } : null;
    case "ratio":
      return loc ? { heightMm, build: ratioPanel({ title: "Fragment change", loc, aName: name(c?.reference), bName: name(c?.other) }) } : null;
    case "site":
      return loc ? { heightMm, build: posteriorPanel({ title: "Isomer site", bars: segmentBars(loc), name: `${name(c?.other)} vs ${name(c?.reference)}` }) } : null;
    case "shift": {
      const s = d.shiftMolecule ? d.result?.shift_site[d.shiftMolecule] : null;
      return s ? { heightMm, build: posteriorPanel({ title: "Mass-shift site", bars: shiftBars(shiftCandidates(g, s), s.best), name: name(d.shiftMolecule) }) } : null;
    }
    case "cid-delta":
      return cid ? { heightMm, build: cidDeltaPanel({ title: "CID-TIMS Δ1/K0", cid, loc }) } : null;
    case "cid-mob":
      return cid?.mobilograms?.length
        ? { heightMm, build: cidMobilogramsPanel({ title: "CID-TIMS mobilograms", cid, aName: name(c?.reference), bName: name(c?.other), fragments: pickFragments(cid, widthMm >= 120 ? 4 : 3) }) }
        : null;
    case "similarity":
      return d.result?.similarity
        ? { heightMm, build: similarityPanel({ title: "MS/MS similarity", peaks: d.result.peaks.map((p) => ({ molecule_id: p.molecule_id, label: p.label })), within: d.result.similarity.within, pairs: d.result.similarity.pairs }) }
        : null;
  }
}

/** Rows of the figure: wide panels alone; at 120 mm and wider the others two to a row. */
export function figureRows(ids: PanelId[], d: FigureData, widthMm: number): Slot[][] {
  const pair = widthMm >= 120;
  const rows: Slot[][] = [];
  let pending: Slot | null = null;
  const flush = () => {
    if (pending) rows.push([pending]);
    pending = null;
  };
  for (const id of PANELS.map((p) => p.id).filter((x) => ids.includes(x))) {
    const slot = panelSlot(id, d, widthMm);
    if (!slot) continue;
    const def = PANELS.find((p) => p.id === id)!;
    if (!pair || def.wide) {
      flush();
      rows.push([slot]);
    } else if (pending) {
      const h = Math.max(pending.heightMm, slot.heightMm);
      rows.push([{ ...pending, heightMm: h }, { ...slot, heightMm: h }]);
      pending = null;
    } else {
      pending = slot;
    }
  }
  flush();
  return rows;
}

/** EIC series: the group's trace in ink, the family's other forms (optional) in greys. */
export function eicData(
  traces: { label: string; x: number[]; y: number[]; own: boolean }[],
  peaks: { molecule_id: string | null; rt_start: number; rt_end: number; excluded?: boolean }[],
  g: IsomerGroup,
): { series: TraceSeries[]; regions: TraceRegion[] } {
  const dashes = [[2, 1], [0.6, 0.9], [3, 1, 0.6, 1]];
  let k = 0;
  const series = traces.map((t) => ({
    label: t.label, x: t.x, y: t.y,
    color: t.own ? STYLE.ink : STYLE.muted,
    ...(t.own ? {} : { dash: dashes[k++ % dashes.length] }),
  }));
  const regions = peaks
    .filter((p) => p.molecule_id && !p.excluded)
    .map((p) => {
      const i = g.molecules.findIndex((m) => m.id === p.molecule_id);
      return { label: peakLabel(g, p.molecule_id!), x0: p.rt_start, x1: p.rt_end, color: peakColor(Math.max(0, i)) };
    })
    .sort((a, b) => a.x0 - b.x0);
  return { series, regions };
}

/** Mobilograms of each peak, coloured like its EIC region. */
export function mobilogramData(series: { molecule_id: string | null; mobility: number[]; intensity: number[] }[], g: IsomerGroup): TraceSeries[] {
  return series
    .filter((s) => s.molecule_id)
    .map((s) => {
      const i = g.molecules.findIndex((m) => m.id === s.molecule_id);
      return { label: peakLabel(g, s.molecule_id!), x: s.mobility, y: s.intensity, color: peakColor(Math.max(0, i)) };
    });
}

// ---- report CSV -------------------------------------------------------------------------------

function cell(v: unknown): string {
  if (v == null) return "";
  const s = typeof v === "number" ? (Number.isFinite(v) ? String(Number(v.toPrecision(8))) : "") : String(v);
  return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** One row per peak of every sequence group: its measurements, mass-shift site, isomer site
 * against the reference and the CID-TIMS verdict. */
export function reportCsv(groups: IsomerGroup[], results: Record<string, SiteResult | null>, rows: PrecursorRow[] | null): string {
  const header = ["sequence", "form", "group", "peak", "peak_sequence", "charge", "n_replicates", "rt_min", "inv_k0", "ccs_a2", "area",
                  "msms_spectra_used", "mass_shift_site", "mass_shift_posterior", "compared_to", "isomer_site", "isomer_site_posterior",
                  "site_confidence", "cid_tims_verdict", "msms_distinct_from_reference", "note"];
  const out = [header.join(",")];
  for (const g of groups) {
    const res = results[g.id] ?? null;
    const charge = res?.charge ?? null;
    for (const p of peakStats(g, rows, charge)) {
      const sp = res?.peaks.find((x) => x.molecule_id === p.molecule_id);
      const shift = res?.shift_site[p.molecule_id];
      const best = shift?.candidates.find((x) => x.position === shift.best);
      const cmp = res?.comparisons.find((x) => x.other === p.molecule_id);
      const loc = cmp?.localization ?? null;
      const pair = res?.similarity?.pairs.find((x) => (x.a === p.molecule_id && x.b === res.reference) || (x.b === p.molecule_id && x.a === res.reference));
      out.push([
        g.origin?.sequence, g.origin?.key, g.label, p.label, p.sequence, charge, p.n, p.rt, p.im, p.ccs, p.area, sp?.n_used,
        best?.label ?? null, best?.posterior, cmp ? peakLabel(g, cmp.reference) : res?.reference === p.molecule_id ? "(reference)" : null,
        siteLabel(loc), loc?.bracket?.posterior, loc?.confidence, cidOf(cmp ?? null)?.verdict, pair?.distinct,
        res?.stale ? "site result out of date" : "putative; Asp vs isoAsp not assigned without standards",
      ].map(cell).join(","));
    }
  }
  return out.join("\n") + "\n";
}
