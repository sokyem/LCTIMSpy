// The open project as the client sees it: a mirror of the server's document,
// its revision, what is selected, and the current results table.
//
// Edits go to the server with the revision they were made against; the
// response carries the applied ops, which patch the mirror (see ops.ts). The
// server also announces every change over /events, so a change made elsewhere
// (another window, a worker job finishing) reloads the mirror.

import { create } from "zustand";

import { api, ApiError } from "../api/client";
import { useStore } from "../store";
import { applyOps, touchedPeaksets } from "./ops";
import type { DocStatus, EditResponse, Op, PrecursorRow, Project } from "./types";
import { ancestors, nodeContext, type OpenState } from "./tree";

export interface Selection {
  /** A tree node: group, molecule, precursor or transition id. */
  nodeId: string | null;
  replicateId: string | null;
  peakId: string | null;
}

const CLOSED: DocStatus = {
  open: false, rev: 0, path: null, name: null, dirty: false,
  can_undo: false, can_redo: false, undo_label: null, redo_label: null,
};

interface DocState {
  status: DocStatus;
  project: Project | null;
  loaded: boolean;
  selection: Selection;
  open: OpenState;
  results: PrecursorRow[] | null;
  /** Bumped when results change without a revision change (a job merged them). */
  resultsVersion: number;
  /** Bumped when MS/MS site results are merged (a sites job finished). */
  sitesVersion: number;

  load: () => Promise<void>;
  loadResults: () => Promise<void>;
  select: (s: Partial<Selection>) => void;
  /** Select a tree node and open its ancestors so its row is visible. */
  reveal: (nodeId: string, replicateId?: string | null) => void;
  setOpen: (id: string, open: boolean) => void;
  setOpenAll: (o: OpenState) => void;
  /** Apply an edit response (or any status with ops) to the mirror. */
  applyResponse: (r: Partial<EditResponse> & { rev: number }) => void;
  edit: (ops: Op[], label?: string) => Promise<boolean>;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
  onEvent: (type: string, data: { rev?: number }) => void;
}

const statusOf = (r: Partial<DocStatus>, prev: DocStatus): DocStatus => ({
  open: r.open ?? prev.open,
  rev: r.rev ?? prev.rev,
  path: r.path !== undefined ? r.path : prev.path,
  name: r.name !== undefined ? r.name : prev.name,
  dirty: r.dirty ?? prev.dirty,
  can_undo: r.can_undo ?? prev.can_undo,
  can_redo: r.can_redo ?? prev.can_redo,
  undo_label: r.undo_label !== undefined ? r.undo_label : prev.undo_label,
  redo_label: r.redo_label !== undefined ? r.redo_label : prev.redo_label,
});

const notifyErr = (e: unknown) =>
  useStore.getState().notify("err", e instanceof ApiError ? e.message : String(e));

let reloadTimer: ReturnType<typeof setTimeout> | null = null;

// Edits, undo and redo go to the server one at a time: each is sent with the
// revision the previous one produced, so two quick clicks do not conflict.
let editChain: Promise<unknown> = Promise.resolve();
function queued<T>(run: () => Promise<T>): Promise<T> {
  const next = editChain.then(run, run);
  editChain = next.catch(() => {});
  return next;
}
let loadSeq = 0;
let resultsSeq = 0;

export const useDoc = create<DocState>()((set, get) => ({
  status: CLOSED,
  project: null,
  loaded: false,
  selection: { nodeId: null, replicateId: null, peakId: null },
  open: {},
  results: null,
  resultsVersion: 0,
  sitesVersion: 0,

  load: async () => {
    const seq = ++loadSeq;
    try {
      const doc = await api.get<DocStatus & { project: Project | null }>("/project");
      if (seq !== loadSeq) return;
      const { project, ...status } = doc;
      const prev = get();
      const sameDoc = prev.project && project && prev.project.id === project.id;
      set({
        status: statusOf(status, CLOSED),
        project,
        loaded: true,
        ...(sameDoc ? { selection: keepSelection(prev.selection, project) } : { selection: initialSelection(project), open: {}, results: null }),
      });
      void get().loadResults();
    } catch (e) {
      if (seq === loadSeq) set({ loaded: true });
      notifyErr(e);
    }
  },

  loadResults: async () => {
    const seq = ++resultsSeq;
    if (!get().project) {
      set({ results: null });
      return;
    }
    try {
      const r = await api.get<{ rows: PrecursorRow[] }>("/results/precursors");
      if (seq === resultsSeq) set({ results: r.rows });
    } catch (e) {
      // 409: the project was closed meanwhile.
      if (!(e instanceof ApiError && e.status === 409)) notifyErr(e);
    }
  },

  select: (s) => set((st) => ({ selection: { ...st.selection, ...s } })),
  reveal: (nodeId, replicateId) =>
    set((st) => {
      const open = { ...st.open };
      for (const a of st.project ? ancestors(st.project, nodeId) : []) open[a] = true;
      const selection = { ...st.selection, nodeId, peakId: null };
      if (replicateId !== undefined) selection.replicateId = replicateId;
      return { open, selection };
    }),
  setOpen: (id, open) => set((st) => ({ open: { ...st.open, [id]: open } })),
  setOpenAll: (open) => set({ open }),

  applyResponse: (r) => {
    const { status, project } = get();
    const next = statusOf(r, status);
    if (project && r.ops?.length) reintegrate(touchedPeaksets(project, r.ops));
    if (project && r.ops && r.rev === status.rev + 1) {
      const patched = applyOps(project, r.ops);
      set((st) => ({ status: next, project: patched ?? project, selection: keepSelection(st.selection, patched ?? project) }));
      if (!patched) void get().load();
      else void get().loadResults();
    } else if (r.rev !== status.rev) {
      set({ status: next });
      void get().load();
    } else {
      set({ status: next });
    }
  },

  edit: (ops, label) => queued(async () => {
    // A 409 means the document moved on meanwhile (a background pick merging, another
    // window): reload and send the edit again once. Ops name items by id, so they still
    // apply to the newer document; the server rejects any that no longer make sense.
    for (let attempt = 0; ; attempt++) {
      try {
        const r = await api.post<EditResponse>("/project/ops", { base_rev: get().status.rev, ops, label });
        get().applyResponse(r);
        return true;
      } catch (e) {
        if (e instanceof ApiError && e.status === 409) {
          await get().load();
          if (attempt === 0) continue;
          useStore.getState().notify("err", "The project changed meanwhile; reloaded it. Try the edit again.");
        } else notifyErr(e);
        return false;
      }
    }
  }),

  undo: () => queued(async () => {
    if (!get().status.can_undo) return;
    try {
      get().applyResponse(await api.post<EditResponse>("/project/undo", {}));
    } catch (e) {
      notifyErr(e);
      void get().load();
    }
  }),

  redo: () => queued(async () => {
    if (!get().status.can_redo) return;
    try {
      get().applyResponse(await api.post<EditResponse>("/project/redo", {}));
    } catch (e) {
      notifyErr(e);
      void get().load();
    }
  }),

  onEvent: (type, data) => {
    if (type === "project_sites") {
      set((s) => ({ sitesVersion: s.sitesVersion + 1 }));
      return;
    }
    if (type === "project_results") {
      set((s) => ({ resultsVersion: s.resultsVersion + 1 }));
      void get().loadResults();
      return;
    }
    if (type === "project_saved") {
      void api.get<DocStatus>("/project/status").then((s) => set((st) => ({ status: statusOf(s, st.status) })), () => {});
      return;
    }
    if (type === "project" && data.rev === get().status.rev) return; // our own edit, already applied
    // Coalesce bursts (an auto-pick publishes a revision and then results).
    if (reloadTimer) clearTimeout(reloadTimer);
    reloadTimer = setTimeout(() => {
      reloadTimer = null;
      if (type === "project" && data.rev === get().status.rev) return;
      void get().load();
    }, 150);
  },
}));

/**
 * Integrate the peak sets an edit, undo or redo touched, if their results are now
 * out of date (the server checks). New results arrive as a project_results event.
 */
function reintegrate(keys: string[]): void {
  if (!keys.length) return;
  api
    .post<{ deferred?: number }>("/quant/integrate", { scope: { keys }, stale_only: true })
    .then((r) => {
      if (r.deferred)
        useStore.getState().notify("ok", `${r.deferred} peak sets changed: press Integrate to update their results.`);
    })
    .catch((e) => {
      if (!(e instanceof ApiError && e.status === 409)) notifyErr(e);
    });
}

/** The selection, with anything no longer in the document replaced by the defaults. */
export function keepSelection(sel: Selection, project: Project | null): Selection {
  if (!project) return sel;
  const init = initialSelection(project);
  const nodeOk = sel.nodeId != null && nodeContext(project, sel.nodeId) != null;
  const repOk = sel.replicateId != null && project.replicates.some((r) => r.id === sel.replicateId);
  if (nodeOk && repOk) return sel;
  return { nodeId: nodeOk ? sel.nodeId : init.nodeId, replicateId: repOk ? sel.replicateId : init.replicateId, peakId: sel.peakId };
}

function initialSelection(project: Project | null): Selection {
  const g = project?.groups[0];
  const first = g ? (g.molecules.length === 1 ? g.molecules[0].id : g.id) : null;
  return { nodeId: first, replicateId: project?.replicates[0]?.id ?? null, peakId: null };
}

/** Results rows of one precursor, keyed by replicate id. */
export function rowsByReplicate(rows: PrecursorRow[] | null, precursorId: string | null): Record<string, PrecursorRow> {
  const out: Record<string, PrecursorRow> = {};
  if (!rows || !precursorId) return out;
  for (const r of rows) if (r.precursor_id === precursorId) out[r.replicate_id] = r;
  return out;
}
