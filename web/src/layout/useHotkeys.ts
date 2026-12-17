import { useEffect } from "react";

import { saveProject } from "../doc/actions";
import { useDoc } from "../doc/docStore";
import { findPeak } from "../doc/peaks";
import { flattenTree, stepReplicate, type TreeKey, treeKey } from "../doc/tree";
import { getDockApi } from "./DockShell";

const TREE_KEYS = new Set<string>(["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Home", "End"]);

/** Typing in a field, or in a dialog: every key is theirs. */
function typing(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  return el.isContentEditable || !!el.closest("input, textarea, select, [role='dialog'], .modal");
}

/** ...or a control that uses the arrows itself (a pane's tabs). */
function ownsArrows(el: EventTarget | null): boolean {
  return typing(el) || (el instanceof HTMLElement && !!el.closest("[role='tab'], [role='tablist']"));
}

/**
 * Document view keys (Skyline's where they exist):
 * arrows / Home / End move through the target tree, Alt+Left/Right step
 * through replicates, Ctrl+Z / Ctrl+Y (or Ctrl+Shift+Z) undo and redo,
 * Ctrl+S saves, F11 maximises the active pane, Delete removes the selected peak.
 */
export function useDocHotkeys(enabled: boolean): void {
  useEffect(() => {
    if (!enabled) return;
    const onKey = (e: KeyboardEvent) => {
      const doc = useDoc.getState();
      if (!doc.project) return;
      const mod = e.ctrlKey || e.metaKey;
      const k = e.key.toLowerCase();
      if (mod && k === "s") {
        e.preventDefault();
        void saveProject();
        return;
      }
      if (typing(e.target)) return;
      if (mod && k === "z" && !e.shiftKey) {
        e.preventDefault();
        void doc.undo();
      } else if (mod && (k === "y" || (k === "z" && e.shiftKey))) {
        e.preventDefault();
        void doc.redo();
      } else if (e.key === "F11") {
        const group = getDockApi()?.activeGroup;
        if (!group) return;
        e.preventDefault();
        if (group.api.isMaximized()) group.api.exitMaximized();
        else group.api.maximize();
      } else if ((e.key === "Delete" || e.key === "Backspace") && !mod && findPeak(doc.project, doc.selection.peakId)) {
        e.preventDefault();
        const id = doc.selection.peakId!;
        void doc.edit([{ op: "remove", id }], "Remove peak").then((ok) => ok && doc.select({ peakId: null }));
      } else if (e.altKey && (e.key === "ArrowLeft" || e.key === "ArrowRight") && !ownsArrows(e.target)) {
        e.preventDefault();
        const ids = doc.project.replicates.map((r) => r.id);
        doc.select({ replicateId: stepReplicate(ids, doc.selection.replicateId, e.key === "ArrowRight" ? 1 : -1) });
      } else if (!mod && !e.altKey && !e.shiftKey && TREE_KEYS.has(e.key) && !ownsArrows(e.target)) {
        const rows = flattenTree(doc.project, doc.open);
        const r = treeKey(rows, doc.selection.nodeId, e.key as TreeKey);
        if (!r.select && !r.toggle) return;
        e.preventDefault();
        if (r.toggle) doc.setOpen(r.toggle.id, r.toggle.open);
        if (r.select) doc.select({ nodeId: r.select, peakId: null });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enabled]);
}
