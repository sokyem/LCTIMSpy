import { create } from "zustand";

export type DocDialog = "new" | "open" | "saveAs" | "targets" | "replicates" | "close" | "fragments" | null;

interface DocUi {
  dialog: DocDialog;
  /** For "open": a file to open right away (a recent project), still offering recovery. */
  openPath: string | null;
  setDialog: (d: DocDialog, openPath?: string | null) => void;
}

/** Which document dialog is open; any pane can open one. */
export const useDocUi = create<DocUi>()((set) => ({
  dialog: null,
  openPath: null,
  setDialog: (dialog, openPath = null) => set({ dialog, openPath }),
}));
