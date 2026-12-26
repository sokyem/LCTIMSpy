// Mirror of LCTIMSpy/core/project/model.py (the server's to_dict output). The
// server owns the document; the client keeps this copy and patches it with the
// ops each edit returns.

export type MoleculeKind = "peptide" | "formula" | "mz";

export interface Transition {
  id: string;
  kind: "isotope" | "fragment" | "custom";
  mz: number;
  isotope: number | null;
  ion: { type: string; ordinal: number; charge: number; loss?: string | null } | null;
  level: "ms1" | "ms2";
  slot: number | null;
  quantitative: boolean;
  label: string;
}

export interface Precursor {
  id: string;
  charge: number;
  adduct: string;
  mz: number;
  charge_assumed: boolean;
  expected_im: number | null;
  expected_ccs: number | null;
  transitions: Transition[];
}

export interface Molecule {
  id: string;
  kind: MoleculeKind;
  name: string;
  sequence: string | null;
  formula: string | null;
  neutral_mass: number | null;
  isomer_label: string | null;
  expected_rt: number | null;
  slot: number | null;
  precursors: Precursor[];
}

/** Where a group came from: a typed sequence's Asn/Asp family (sequence -> isomers). */
export interface GroupOrigin {
  sequence: string;
  key: string;
  kind: string;
  delta: number;
  forms: { kind: string; sequence: string; position: number | null; residue: string | null; label: string }[];
}

export interface IsomerGroup {
  id: string;
  label: string;
  molecules: Molecule[];
  origin?: GroupOrigin | null;
}

export interface Condition {
  id: string;
  name: string;
  is_control: boolean;
  slot: number | null;
}

export interface Replicate {
  id: string;
  dataset_id: string;
  name: string;
  condition_id: string | null;
  batch: string | null;
  order: number;
  excluded: boolean;
  /** Its CID-TIMS run (same sample and LC), for fragment-mobility site checks. */
  cid_dataset_id?: string | null;
}

export interface Peak {
  id: string;
  rt_start: number;
  rt_end: number;
  molecule_id: string | null;
  im_start: number | null;
  im_end: number | null;
  source: "auto" | "manual";
  excluded: boolean;
  note: string;
}

export interface Project {
  id: string;
  name: string;
  schema: number;
  created: string;
  settings: Record<string, unknown>;
  replicates: Replicate[];
  conditions: Condition[];
  groups: IsomerGroup[];
  peaksets: Record<string, Peak[]>;
  notes: string;
}

export interface DocStatus {
  open: boolean;
  rev: number;
  path: string | null;
  name: string | null;
  dirty: boolean;
  can_undo: boolean;
  can_redo: boolean;
  undo_label: string | null;
  redo_label: string | null;
}

export type Op =
  | { op: "set"; id: string; field: string; value: unknown }
  | { op: "insert"; kind: string; parent?: string | null; index?: number | null; value: Record<string, unknown> }
  | { op: "remove"; id: string }
  | { op: "move"; id: string; index: number }
  | { op: "set_peaks"; key: string; peaks: Peak[] | null }
  | { op: "settings"; value: Record<string, unknown> };

/** What every edit returns: the new status and the ops that were applied. */
export interface EditResponse extends DocStatus {
  ops: Op[];
}

/** One row of GET /results/precursors (long format). */
export interface PrecursorRow {
  group_id: string;
  group: string;
  molecule_id: string;
  molecule: string;
  isomer_label: string | null;
  precursor_id: string;
  charge: number;
  adduct: string;
  mz: number;
  replicate_id: string;
  replicate: string;
  condition_id: string | null;
  condition: string | null;
  peak_id: string | null;
  peak_source: string | null;
  excluded: boolean | null;
  total_area: number | null;
  height: number | null;
  idotp: number | null;
  ppm_error: number | null;
  apex_rt: number | null;
  fwhm: number | null;
  mean_im: number | null;
  apex_im: number | null;
  ccs: number | null;
  rank: number | null;
  truncated: boolean | null;
  normalized_area: number | null;
}

export const peaksetKey = (groupId: string, p: Pick<Precursor, "charge" | "adduct">, replicateId: string) =>
  `${groupId}|${p.charge}${p.adduct}|${replicateId}`;
