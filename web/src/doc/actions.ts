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
