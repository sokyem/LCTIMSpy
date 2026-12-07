import { Database, Plus } from "lucide-react";
import { useMemo } from "react";

import { Empty } from "../components/ui";
import { rowsByReplicate, useDoc } from "../doc/docStore";
import { displayPrecursor } from "../doc/tree";
import { useDocUi } from "../doc/ui";
import { seriesColor } from "../lib/palette";
import { useDarkMode } from "../lib/theme";
import { fmtSI } from "../lib/tiles";
import { useStore } from "../store";

/** The project's runs: condition, extraction state, and the selected precursor's area. */
export function ReplicatesPane() {
  const project = useDoc((s) => s.project);
  const selection = useDoc((s) => s.selection);
  const results = useDoc((s) => s.results);
  const select = useDoc((s) => s.select);
  const datasets = useStore((s) => s.datasets);
  const setDialog = useDocUi((s) => s.setDialog);
  const dark = useDarkMode();

  const shown = useMemo(() => (project ? displayPrecursor(project, selection.nodeId) : null), [project, selection.nodeId]);
  const byRep = useMemo(() => rowsByReplicate(results, shown?.precursor.id ?? null), [results, shown?.precursor.id]);
  const maxArea = Math.max(0, ...Object.values(byRep).map((r) => r.total_area ?? 0));

  if (!project) return null;
  const conds = Object.fromEntries(project.conditions.map((c) => [c.id, c]));

  return (
    <div className="pane">
      <div className="pane-bar">
        <span className="faint pane-count">{project.replicates.length} replicates · {project.conditions.length} conditions</span>
        <span className="pane-spacer" />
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
          <table className="grid-table" aria-label="Replicates">
            <thead>
              <tr>
                <th>Replicate</th>
                <th>Condition</th>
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
                    <td>
                      <span className="row" style={{ gap: 6 }}>
                        {r.name}
                        {r.excluded && <span className="badge">excluded</span>}
                        {!extracted && <span className="badge badge-warn">{ds ? "not extracted" : "missing"}</span>}
                      </span>
                    </td>
                    <td>
                      {c ? (
                        <span className="row" style={{ gap: 6 }}>
                          <span className="swatch" style={{ background: seriesColor(c.slot, dark) ?? "var(--text-faint)" }} aria-hidden />
                          {c.name}
                          {c.is_control && <span className="faint">(control)</span>}
                        </span>
                      ) : (
                        <span className="faint">–</span>
                      )}
                    </td>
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
