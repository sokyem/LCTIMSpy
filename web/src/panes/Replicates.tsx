import { Database, Plus, Trash2, Wand2 } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { Empty } from "../components/ui";
import { addConditionOps, assignOps, guessDesignOps, renameOps, setControlOps } from "../doc/design";
import { rowsByReplicate, useDoc } from "../doc/docStore";
import { displayPrecursor } from "../doc/tree";
import type { Condition, Project } from "../doc/types";
import { useDocUi } from "../doc/ui";
import { seriesColor } from "../lib/palette";
import { useDarkMode } from "../lib/theme";
import { fmtSI } from "../lib/tiles";
import { useStore } from "../store";
import { NormalizationSelect } from "./common";

const swatch = (c: Condition | null | undefined, dark: boolean) => (c ? seriesColor(c.slot, dark) ?? "var(--text-faint)" : "transparent");

/**
 * The project's runs: condition, extraction state, and the selected precursor's
 * area. "Design" edits the experimental design: conditions, the control, which
 * run is in which condition, which runs count, and the normalisation.
 */
export function ReplicatesPane() {
  const project = useDoc((s) => s.project);
  const selection = useDoc((s) => s.selection);
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const edit = useDoc((s) => s.edit);
  const datasets = useStore((s) => s.datasets);
  const setDialog = useDocUi((s) => s.setDialog);
  const dark = useDarkMode();
  const [design, setDesign] = useState(false);
  const [checked, setChecked] = useState<Set<string>>(new Set());

  const shown = useMemo(() => (project ? displayPrecursor(project, selection.nodeId) : null), [project, selection.nodeId]);
  const byRep = useMemo(() => rowsByReplicate(results, shown?.precursor.id ?? null), [results, shown?.precursor.id]);
  const maxArea = Math.max(0, ...Object.values(byRep).map((r) => r.total_area ?? 0));

  if (!project) return null;
  const conds = Object.fromEntries(project.conditions.map((c) => [c.id, c]));
  const live = new Set(project.replicates.map((r) => r.id));
  const picked = [...checked].filter((id) => live.has(id));
  const toggle = (id: string, on: boolean) =>
    setChecked((s) => {
      const n = new Set(s);
      if (on) n.add(id);
      else n.delete(id);
      return n;
    });

  return (
    <div className="pane">
      <div className="pane-bar">
        <span className="faint pane-count">{project.replicates.length} replicates · {project.conditions.length} conditions</span>
        <span className="pane-spacer" />
        <button className="btn btn-ghost btn-sm" aria-pressed={design} onClick={() => setDesign(!design)}
                title="Conditions, the control, and which run is in which condition">
          Design
        </button>
        <button className="btn btn-sm" onClick={() => setDialog("replicates")}>
          <Plus size={14} aria-hidden /> Add replicates
        </button>
      </div>
      {project.replicates.length === 0 ? (
        <Empty icon={<Database size={22} />} title="No replicates yet">
          <span>Add extracted datasets as the project's runs.</span>
          <button className="btn btn-primary btn-sm" onClick={() => setDialog("replicates")}>Add replicates</button>
        </Empty>
      ) : (
        <div className="pane-scroll">
          {design && <ConditionsEditor project={project} dark={dark} />}
          {design && picked.length > 0 && (
            <div className="pane-bar pane-bar-sub" role="toolbar" aria-label="Selected replicates">
              <span>{picked.length} selected</span>
              <select className="input input-sm" aria-label="Put selected in condition" value=""
                      onChange={(e) => {
                        const v = e.target.value;
                        if (v) void edit(assignOps(project, picked, v === "-" ? null : v), "Assign condition");
                      }}>
                <option value="" disabled>Put in condition…</option>
                {project.conditions.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
                <option value="-">No condition</option>
              </select>
              <button className="btn btn-ghost btn-sm" onClick={() => void edit(excludeOps(project, picked, true), "Exclude replicates")}>Exclude</button>
              <button className="btn btn-ghost btn-sm" onClick={() => void edit(excludeOps(project, picked, false), "Include replicates")}>Include</button>
              <span className="pane-spacer" />
              <button className="btn btn-ghost btn-sm" onClick={() => setChecked(new Set())}>Clear</button>
            </div>
          )}
          <table className="grid-table" aria-label="Replicates">
            <thead>
              <tr>
                {design && (
                  <th style={{ width: 28 }}>
                    <input type="checkbox" aria-label="Select all replicates"
                           checked={picked.length === project.replicates.length}
                           onChange={(e) => setChecked(new Set(e.target.checked ? project.replicates.map((r) => r.id) : []))} />
                  </th>
                )}
                <th>Replicate</th>
                <th>Condition</th>
                {design && <th title="Included in the statistics">Use</th>}
                <th className="num" title={shown ? `Total area of ${shown.molecule?.name ?? ""} ${shown.precursor.charge}+` : undefined}>
                  Area
                </th>
              </tr>
            </thead>
            <tbody>
              {project.replicates.map((r) => {
                const c = r.condition_id ? conds[r.condition_id] : null;
                const ds = datasets[r.dataset_id];
                const extracted = ds?.cache.status === "cached";
                const row = byRep[r.id];
                const area = row?.total_area ?? null;
                return (
                  <tr
                    key={r.id}
                    aria-selected={selection.replicateId === r.id}
                    className={selection.replicateId === r.id ? "sel" : ""}
                    onClick={() => select({ replicateId: r.id })}
                  >
                    {design && (
                      <td onClick={(e) => e.stopPropagation()}>
                        <input type="checkbox" aria-label={`Select ${r.name}`} checked={checked.has(r.id)}
                               onChange={(e) => toggle(r.id, e.target.checked)} />
                      </td>
                    )}
                    <td>
                      <span className="row" style={{ gap: 6 }}>
                        {r.name}
                        {r.excluded && <span className="badge">excluded</span>}
                        {!extracted && <span className="badge badge-warn">{ds ? "not extracted" : "missing"}</span>}
                      </span>
                    </td>
                    <td onClick={design ? (e) => e.stopPropagation() : undefined}>
                      {design ? (
                        <span className="row" style={{ gap: 6 }}>
                          <span className="swatch" style={{ background: swatch(c, dark) }} aria-hidden />
                          <select className="input input-sm" aria-label={`Condition of ${r.name}`} value={r.condition_id ?? ""}
                                  onChange={(e) => void edit(assignOps(project, [r.id], e.target.value || null), "Assign condition")}>
                            <option value="">–</option>
                            {project.conditions.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
                          </select>
                        </span>
                      ) : c ? (
                        <span className="row" style={{ gap: 6 }}>
                          <span className="swatch" style={{ background: swatch(c, dark) }} aria-hidden />
                          {c.name}
                          {c.is_control && <span className="faint">(control)</span>}
                        </span>
                      ) : (
                        <span className="faint">–</span>
                      )}
                    </td>
                    {design && (
                      <td onClick={(e) => e.stopPropagation()}>
                        <input type="checkbox" aria-label={`Use ${r.name}`} checked={!r.excluded}
                               onChange={(e) => void edit(excludeOps(project, [r.id], !e.target.checked), e.target.checked ? "Include replicate" : "Exclude replicate")} />
                      </td>
                    )}
                    <td className="num">
                      <span className="area-cell">
                        <span className="area-bar" style={{ width: maxArea && area ? `${(100 * area) / maxArea}%` : 0 }} aria-hidden />
                        <span>{fmtSI(area)}</span>
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

function excludeOps(project: Project, ids: string[], excluded: boolean) {
  const set = new Set(ids);
  return project.replicates
    .filter((r) => set.has(r.id) && r.excluded !== excluded)
    .map((r) => ({ op: "set" as const, id: r.id, field: "excluded", value: excluded }));
}

/** Conditions: name, colour, control, how many runs; add, remove, guess from run names. */
function ConditionsEditor({ project, dark }: { project: Project; dark: boolean }) {
  const edit = useDoc((s) => s.edit);
  const guess = useMemo(() => guessDesignOps(project), [project]);
  const counts = useMemo(() => {
    const n: Record<string, number> = {};
    for (const r of project.replicates) if (r.condition_id) n[r.condition_id] = (n[r.condition_id] ?? 0) + 1;
    return n;
  }, [project.replicates]);

  return (
    <section className="design" aria-label="Conditions">
      <table className="grid-table">
        <thead>
          <tr><th>Condition</th><th title="Fold changes are relative to the control">Control</th><th className="num">Runs</th><th /></tr>
        </thead>
        <tbody>
          {project.conditions.map((c) => (
            <tr key={c.id}>
              <td>
                <span className="row" style={{ gap: 6 }}>
                  <span className="swatch" style={{ background: swatch(c, dark) }} aria-hidden />
                  <ConditionName project={project} condition={c} />
                </span>
              </td>
              <td>
                <input type="radio" name="control" aria-label={`${c.name} is the control`} checked={c.is_control}
                       onChange={() => void edit(setControlOps(project, c.id), "Set control")} />
              </td>
              <td className="num">{counts[c.id] ?? 0}</td>
              <td>
                <button className="btn btn-ghost btn-sm btn-icon" aria-label={`Remove condition ${c.name}`} title="Remove (its runs keep no condition)"
                        onClick={() => void edit([{ op: "remove", id: c.id }], `Remove condition ${c.name}`)}>
                  <Trash2 size={13} aria-hidden />
                </button>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <div className="row" style={{ gap: 8, flexWrap: "wrap", padding: "6px 8px" }}>
        <button className="btn btn-sm" onClick={() => void edit(addConditionOps(project), "Add condition")}>
          <Plus size={14} aria-hidden /> Add condition
        </button>
        <button className="btn btn-ghost btn-sm" disabled={!guess} onClick={() => guess && void edit(guess, "Conditions from run names")}
                title={guess ? "Make conditions from the run names (Ctrl_1, Ctrl_2 → Ctrl)" : "The run names do not suggest conditions"}>
          <Wand2 size={14} aria-hidden /> From run names
        </button>
        <span className="pane-spacer" />
        <NormalizationSelect />
      </div>
    </section>
  );
}

/** An inline name field: commits on Enter or leaving it, Escape puts it back. */
function ConditionName({ project, condition }: { project: Project; condition: Condition }) {
  const edit = useDoc((s) => s.edit);
  const [draft, setDraft] = useState<string | null>(null);
  const cancelled = useRef(false);
  const commit = () => {
    if (draft != null && !cancelled.current) {
      const ops = renameOps(project, condition.id, draft);
      if (ops.length) void edit(ops, "Rename condition");
    }
    cancelled.current = false;
    setDraft(null);
  };
  return (
    <input className="input input-sm" aria-label={`Name of ${condition.name}`} value={draft ?? condition.name}
           onChange={(e) => setDraft(e.target.value)} onBlur={commit}
           onKeyDown={(e) => {
             if (e.key === "Enter") (e.target as HTMLInputElement).blur();
             if (e.key === "Escape") { cancelled.current = true; (e.target as HTMLInputElement).blur(); }
           }} />
  );
}
