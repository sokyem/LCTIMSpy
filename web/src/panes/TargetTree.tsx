import { useVirtualizer } from "@tanstack/react-virtual";
import { ChevronDown, ChevronRight, ChevronsDownUp, ChevronsUpDown, FlaskConical, Layers, Plus } from "lucide-react";
import { useEffect, useMemo, useRef } from "react";

import { Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { flattenTree, nodeContext, precursorLabel, setAll, type TreeRow } from "../doc/tree";
import type { PrecursorRow, Project } from "../doc/types";
import { useDocUi } from "../doc/ui";
import { seriesColor } from "../lib/palette";
import { useDarkMode } from "../lib/theme";

const ROW = 26;

/** How many replicates have a result, per precursor (the tree's status dots). */
function coverage(rows: PrecursorRow[] | null): Record<string, { done: number; total: number }> {
  const out: Record<string, { done: number; total: number }> = {};
  for (const r of rows ?? []) {
    const c = (out[r.precursor_id] ??= { done: 0, total: 0 });
    c.total++;
    if (r.total_area != null) c.done++;
  }
  return out;
}

export function TargetTreePane() {
  const project = useDoc((s) => s.project);
  const open = useDoc((s) => s.open);
  const selected = useDoc((s) => s.selection.nodeId);
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const setOpen = useDoc((s) => s.setOpen);
  const setOpenAll = useDoc((s) => s.setOpenAll);
  const setDialog = useDocUi((s) => s.setDialog);
  const dark = useDarkMode();

  const rows = useMemo(() => (project ? flattenTree(project, open) : []), [project, open]);
  const cover = useMemo(() => coverage(results), [results]);
  const scrollRef = useRef<HTMLDivElement>(null);
  const virt = useVirtualizer({ count: rows.length, getScrollElement: () => scrollRef.current, estimateSize: () => ROW, overscan: 12 });

  // Keep the selected row in view when it changes from the keyboard or another pane.
  const selIndex = rows.findIndex((r) => r.id === selected);
  useEffect(() => {
    if (selIndex >= 0) virt.scrollToIndex(selIndex, { align: "auto" });
  }, [selIndex, virt]);

  if (!project) return null;
  const nMol = project.groups.reduce((n, g) => n + g.molecules.length, 0);

  return (
    <div className="pane">
      <div className="pane-bar">
        <span className="faint pane-count">
          {project.groups.length} groups · {nMol} molecules
        </span>
        <span className="pane-spacer" />
        <button className="btn btn-ghost btn-icon btn-sm" title="Expand all" aria-label="Expand all"
                onClick={() => setOpenAll(setAll(project, true))}>
          <ChevronsUpDown size={14} />
        </button>
        <button className="btn btn-ghost btn-icon btn-sm" title="Collapse all" aria-label="Collapse all"
                onClick={() => setOpenAll(setAll(project, false))}>
          <ChevronsDownUp size={14} />
        </button>
        <button className="btn btn-sm" onClick={() => setDialog("targets")}>
          <Plus size={14} aria-hidden /> Add targets
        </button>
      </div>
      {rows.length === 0 ? (
        <Empty icon={<FlaskConical size={22} />} title="No targets yet">
          <span>Paste peptides, formulas or m/z values.</span>
          <button className="btn btn-primary btn-sm" onClick={() => setDialog("targets")}>Add targets</button>
        </Empty>
      ) : (
        <div
          ref={scrollRef}
          className="tree"
          role="tree"
          aria-label="Targets"
          tabIndex={0}
          aria-activedescendant={selected ? `tn-${selected}` : undefined}
        >
          <div style={{ height: virt.getTotalSize(), position: "relative" }}>
            {virt.getVirtualItems().map((v) => {
              const row = rows[v.index];
              return (
                <TreeItem
                  key={row.id}
                  row={row}
                  project={project}
                  top={v.start}
                  selected={row.id === selected}
                  dark={dark}
                  cover={row.precursorId && row.kind === "precursor" ? cover[row.precursorId] : undefined}
                  onSelect={() => select({ nodeId: row.id, peakId: null })}
                  onToggle={() => setOpen(row.id, !row.open)}
                />
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function TreeItem({ row, project, top, selected, dark, cover, onSelect, onToggle }: {
  row: TreeRow;
  project: Project;
  top: number;
  selected: boolean;
  dark: boolean;
  cover?: { done: number; total: number };
  onSelect: () => void;
  onToggle: () => void;
}) {
  const ctx = nodeContext(project, row.id);
  if (!ctx) return null;
  let label = "";
  let sub: string | null = null;
  let swatch: string | null = null;
  let icon = null;
  let badge: string | null = null;
  if (row.kind === "group") {
    label = ctx.group.label;
    sub = `${ctx.group.molecules.length} isomers`;
    icon = <Layers size={13} aria-hidden className="faint" />;
  } else if (row.kind === "molecule" && ctx.molecule) {
    const m = ctx.molecule;
    label = m.name;
    badge = m.isomer_label;
    // Isomers are told apart by colour in comparison views; the swatch is that colour.
    swatch = ctx.group.molecules.length > 1 ? seriesColor(m.slot, dark) : null;
    sub = m.kind === "mz" ? "m/z" : m.kind === "formula" ? m.formula : null;
  } else if (row.kind === "precursor" && ctx.precursor) {
    label = precursorLabel(ctx.precursor);
  } else if (row.kind === "transition" && ctx.transition) {
    const t = ctx.transition;
    label = t.label || t.kind;
    sub = t.mz.toFixed(4);
    swatch = seriesColor(t.slot, dark) ?? "var(--text-faint)";
    badge = [t.level === "ms2" ? "MS2" : null, t.quantitative ? null : "not quant"].filter(Boolean).join(" · ") || null;
  }
  const status = cover ? (cover.done === 0 ? "none" : cover.done < cover.total ? "some" : "all") : null;
  return (
    <div
      id={`tn-${row.id}`}
      role="treeitem"
      aria-level={row.depth + 1}
      aria-selected={selected}
      aria-expanded={row.hasChildren ? row.open : undefined}
      className={`tree-row ${selected ? "tree-row-sel" : ""}`}
      style={{ top, height: ROW, paddingLeft: 4 + row.depth * 16 }}
      onMouseDown={(e) => {
        e.preventDefault(); // keep focus on the tree for arrow keys
        (e.currentTarget.closest(".tree") as HTMLElement | null)?.focus();
        onSelect();
      }}
      onDoubleClick={() => row.hasChildren && onToggle()}
      title={row.kind === "precursor" && cover ? `${cover.done} of ${cover.total} replicates integrated` : undefined}
    >
      <span
        className="tree-chev"
        onMouseDown={(e) => {
          e.stopPropagation();
          e.preventDefault();
          if (row.hasChildren) onToggle();
        }}
        aria-hidden
      >
        {row.hasChildren ? row.open ? <ChevronDown size={14} /> : <ChevronRight size={14} /> : null}
      </span>
      {icon}
      {swatch && <span className="swatch" style={{ background: swatch }} aria-hidden />}
      <span className={`tree-label ${row.kind === "precursor" || row.kind === "transition" ? "mono" : ""}`}>{label}</span>
      {badge && <span className="badge badge-info tree-badge">{badge}</span>}
      {sub && <span className="faint tree-sub">{sub}</span>}
      {status && <span className={`tree-dot tree-dot-${status}`} aria-label={`${cover!.done} of ${cover!.total} integrated`} />}
    </div>
  );
}
