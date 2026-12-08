// Project-level actions shared by the toolbar, hotkeys and dialogs.

import { api, ApiError, type Job } from "../api/client";
import { currentSession, useStore } from "../store";
import { useDoc } from "./docStore";
import type { DocStatus, Project } from "./types";
import { useDocUi } from "./ui";

type Doc = DocStatus & { project: Project | null };
export type OpenResult = Doc & { recovered?: boolean; recoverable?: boolean };

const fail = (e: unknown) => {
  useStore.getState().notify("err", e instanceof ApiError ? e.message : String(e));
};

export async function newProject(name: string): Promise<boolean> {
  try {
    await api.post<Doc>("/project/new", { name });
    await useDoc.getState().load();
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

/** Open a project file; throws so the dialog can show the error next to the path. */
export async function openProject(path: string, recover = false): Promise<OpenResult> {
  const r = await api.post<OpenResult>("/project/open", { path, recover });
  await useDoc.getState().load();
  return r;
}

export async function saveProject(path?: string): Promise<boolean> {
  const { status } = useDoc.getState();
  if (!status.open) return false;
  if (!path && !status.path) {
    useDocUi.getState().setDialog("saveAs");
    return false;
  }
  try {
    const s = await api.post<DocStatus>("/project/save", { path: path ?? null });
    useDoc.setState((st) => ({ status: { ...st.status, ...s } }));
    useStore.getState().notify("ok", `Saved ${s.path ?? ""}`);
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

export async function closeProject(discard = false): Promise<boolean> {
  try {
    await api.post<DocStatus>("/project/close", { discard });
    await useDoc.getState().load();
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

/** The legacy workspace session (targets, windows) as a new, unsaved project. */
export async function importWorkspaceSession(): Promise<boolean> {
  try {
    await api.post<Doc>("/project/import-session", { session: currentSession(), name: "Imported workspace" });
    await useDoc.getState().load();
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

/** Auto-pick (``pick``) and integrate the whole project in a worker. */
export async function runIntegrateJob(pick: boolean): Promise<void> {
  try {
    const job = await api.post<Job>("/jobs/integrate", { pick });
    useStore.getState().upsertJob(job);
    useStore.getState().notify("ok", pick ? "Picking peaks and integrating in the background" : "Integrating in the background");
  } catch (e) {
    fail(e);
  }
}

export interface CandidatePair {
  label: string;
  mz: number;
  charge: number;
  /** An unmodified sequence when discovery knows it (gives the true isotope pattern). */
  sequence: string | null;
  species: { name: string; rt: number; im: number | null }[];
}

/** One CSV row per species: rows with the same group are one isomer group. */
export function candidateCsv(c: CandidatePair): string {
  const rows = c.species.map((s) =>
    [s.name, c.sequence ?? "", c.sequence ? "" : c.mz.toFixed(5), c.charge, c.label, s.name, s.rt.toFixed(3), s.im?.toFixed(4) ?? ""].join(","));
  return ["name,sequence,mz,charge,group,isomer_label,rt,im", ...rows].join("\n");
}

/**
 * Put a discovery candidate into the project (a new one if none is open): its
 * species as an isomer group with their expected RT and 1/K0, its run as a
 * replicate; then pick its peaks and show it.
 */
export async function addCandidateToProject(c: CandidatePair, datasetId: string | null): Promise<boolean> {
  try {
    const doc = useDoc.getState();
    if (!doc.status.open) await api.post<Doc>("/project/new", { name: `Discovery ${c.label}` });
    let status = await api.get<DocStatus>("/project/status");
    const before = new Set((await api.get<Doc>("/project")).project?.groups.map((g) => g.id));
    const added = await api.post<DocStatus & { errors: { message: string }[] }>("/targets/add", {
      base_rev: status.rev, text: candidateCsv(c), format: "csv", charges: [c.charge], group_isomers: false,
    });
    if (added.errors?.length) throw new Error(added.errors[0].message);
    status = added;
    if (datasetId) await api.post("/project/replicates", { base_rev: status.rev, dataset_ids: [datasetId] });
    await useDoc.getState().load();
    const group = useDoc.getState().project?.groups.find((g) => !before.has(g.id));
    if (group) {
      await api.post("/quant/autopick", { scope: { group_ids: [group.id] } });
      await useDoc.getState().load();
      const rep = useDoc.getState().project?.replicates.find((r) => r.dataset_id === datasetId);
      useDoc.getState().reveal(group.id, rep?.id ?? undefined);
    }
    useStore.getState().setView("document");
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}

/** Add datasets as replicates of the open project (a new one if none is open) and show it. */
export async function addReplicatesToProject(datasetIds: string[]): Promise<boolean> {
  try {
    if (!useDoc.getState().status.open) await api.post<Doc>("/project/new", { name: "Untitled" });
    const status = await api.get<DocStatus>("/project/status");
    const r = await api.post<DocStatus & { ops: unknown[] }>("/project/replicates", { base_rev: status.rev, dataset_ids: datasetIds });
    await useDoc.getState().load();
    useStore.getState().setView("document");
    useStore.getState().notify("ok", r.ops.length ? `Added ${datasetIds.length} replicate${datasetIds.length === 1 ? "" : "s"}` : "Those runs are already replicates");
    return true;
  } catch (e) {
    fail(e);
    return false;
  }
}
