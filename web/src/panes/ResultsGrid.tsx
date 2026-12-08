import { useVirtualizer } from "@tanstack/react-virtual";
import { ArrowDown, ArrowUp, Columns3, Download, Table2 } from "lucide-react";
import { useMemo, useRef, useState } from "react";

import { api, ApiError, downloadPost } from "../api/client";
import { Empty, Segmented } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { nodeContext } from "../doc/tree";
import type { PrecursorRow } from "../doc/types";
import { sortRows } from "../lib/sortRows";
import { fmtSI } from "../lib/tiles";
import { useFetch } from "../lib/useFetch";
import { useStore } from "../store";

type Row = Record<string, unknown>;

interface Col {
  id: string;
  label: string;
  title?: string;
  num?: boolean;
  width: number;
  fmt?: (v: unknown) => string;
}

const num = (d: number) => (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v.toFixed(d) : "–");
const si = (v: unknown) => fmtSI(typeof v === "number" ? v : null);
const yes = (v: unknown) => (v === true ? "yes" : v === false ? "" : "–");

export const COLUMNS: Col[] = [
  { id: "group", label: "Group", width: 150 },
  { id: "molecule", label: "Molecule", width: 170 },
  { id: "isomer_label", label: "Isomer", width: 80 },
  { id: "charge", label: "z", num: true, width: 40 },
  { id: "adduct", label: "Adduct", width: 70 },
  { id: "mz", label: "m/z", num: true, width: 90, fmt: num(4) },
  { id: "replicate", label: "Replicate", width: 110 },
  { id: "condition", label: "Condition", width: 100 },
  { id: "total_area", label: "Area", num: true, width: 80, fmt: si, title: "Total area of the quantitative transitions" },
  { id: "normalized_area", label: "Norm. area", num: true, width: 90, fmt: si },
  { id: "height", label: "Height", num: true, width: 80, fmt: si },
  { id: "idotp", label: "idotp", num: true, width: 64, fmt: num(3), title: "Isotope dot product (1 = expected pattern)" },
  { id: "ppm_error", label: "ppm", num: true, width: 60, fmt: num(1), title: "Mass error (ppm)" },
  { id: "apex_rt", label: "RT", num: true, width: 64, fmt: num(2), title: "Apex retention time (min)" },
  { id: "fwhm", label: "FWHM", num: true, width: 64, fmt: num(3), title: "Peak width at half height (min)" },
  { id: "mean_im", label: "1/K0", num: true, width: 72, fmt: num(4), title: "Intensity-weighted mean 1/K0 (V·s/cm²)" },
  { id: "apex_im", label: "Apex 1/K0", num: true, width: 80, fmt: num(4) },
  { id: "ccs", label: "CCS", num: true, width: 64, fmt: num(1), title: "Collision cross section (Å², N2)" },
  { id: "truncated", label: "Truncated", width: 76, fmt: yes },
  { id: "peak_source", label: "Peak", width: 64 },
  { id: "excluded", label: "Excluded", width: 72, fmt: yes },
];
const DEFAULT_COLS = ["molecule", "isomer_label", "charge", "replicate", "condition", "total_area", "idotp", "ppm_error",
                      "apex_rt", "fwhm", "mean_im", "ccs", "truncated"];
const PIVOT_INDEX = ["molecule", "isomer_label", "charge", "mz"];
const METRICS = [
  { value: "total_area", label: "Area" },
  { value: "normalized_area", label: "Normalized area" },
  { value: "apex_rt", label: "RT" },
  { value: "mean_im", label: "1/K0" },
  { value: "ccs", label: "CCS" },
  { value: "idotp", label: "idotp" },
  { value: "ppm_error", label: "ppm error" },
];
const COLS_KEY = "lctimspy-grid-cols-v1";
const ROW_H = 26;

function loadCols(): string[] {
  try {
    const v = JSON.parse(localStorage.getItem(COLS_KEY) ?? "null");
    if (Array.isArray(v) && v.every((x) => typeof x === "string")) return v;
  } catch {
    /* default */
  }
  return DEFAULT_COLS;
}

export function ResultsGridPane() {
  const project = useDoc((s) => s.project);
  const results = useDoc((s) => s.results);
  const rev = useDoc((s) => s.status.rev);
  const resultsVersion = useDoc((s) => s.resultsVersion);
  const selection = useDoc((s) => s.selection);
  const reveal = useDoc((s) => s.reveal);
  const notify = useStore((s) => s.notify);

  const [mode, setMode] = useState<"long" | "pivot">("long");
  const [metric, setMetric] = useState("total_area");
  const [onlySel, setOnlySel] = useState(false);
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState<{ id: string; desc: boolean } | null>(null);
  const [cols, setCols] = useState<string[]>(loadCols);

  const pivot = useFetch<{ replicates: string[]; rows: Row[] }>(
    mode === "pivot" && project ? `${metric}|${rev}|${resultsVersion}` : null,
    (signal) => api.get(`/results/precursors?pivot=true&metric=${encodeURIComponent(metric)}`, signal),
  );

  const columns: Col[] = useMemo(() => {
    if (mode === "long") return COLUMNS.filter((c) => cols.includes(c.id));
    const m = METRICS.find((x) => x.value === metric);
    const fmt = COLUMNS.find((c) => c.id === metric)?.fmt;
    return [
      ...COLUMNS.filter((c) => PIVOT_INDEX.includes(c.id)),
      ...(pivot.data?.replicates ?? []).map((r) => ({ id: r, label: r, num: true, width: 96, fmt, title: `${m?.label} in ${r}` })),
    ];
  }, [mode, cols, metric, pivot.data]);

  // What "selection only" keeps: the selected node's group, molecule or precursor.
  const scope = useMemo(() => {
    const ctx = project ? nodeContext(project, selection.nodeId) : null;
    if (!ctx) return null;
    if (ctx.precursor) return { key: "precursor_id", id: ctx.precursor.id };
    if (ctx.molecule) return { key: "molecule_id", id: ctx.molecule.id };
    return { key: "group", id: ctx.group.label };
  }, [project, selection.nodeId]);

  const rows: Row[] = useMemo(() => {
    let base: Row[] = mode === "long" ? ((results ?? []) as unknown as Row[]) : (pivot.data?.rows ?? []);
    if (onlySel && scope) {
      if (mode === "pivot" && scope.key === "molecule_id") {
        const name = project ? nodeContext(project, scope.id)?.molecule?.name : null;
        base = base.filter((r) => r.molecule === name);
      } else base = base.filter((r) => r[scope.key] === scope.id);
    }
    const f = filter.trim().toLowerCase();
    if (f)
      base = base.filter((r) =>
        ["molecule", "group", "replicate", "condition", "isomer_label"].some((k) => String(r[k] ?? "").toLowerCase().includes(f)),
      );
    return sortRows(base, sort);
  }, [mode, results, pivot.data, onlySel, scope, filter, sort, project]);

  const scrollRef = useRef<HTMLDivElement>(null);
  const virt = useVirtualizer({ count: rows.length, getScrollElement: () => scrollRef.current, estimateSize: () => ROW_H, overscan: 16 });
  const template = columns.map((c) => `${c.width}px`).join(" ");
  const totalWidth = columns.reduce((n, c) => n + c.width, 0);

  const toggleCol = (id: string) => {
    const next = cols.includes(id) ? cols.filter((c) => c !== id) : COLUMNS.map((c) => c.id).filter((c) => c === id || cols.includes(c));
    setCols(next);
    try {
      localStorage.setItem(COLS_KEY, JSON.stringify(next));
    } catch {
      /* not persisted */
    }
  };

  const exportCsv = () =>
    downloadPost("/results/export", { table: "precursors", format: "csv", pivot: mode === "pivot", metric }, "results.csv").catch((e) =>
      notify("err", e instanceof ApiError ? e.message : String(e)),
    );

  if (!project) return null;

  return (
    <div className="pane">
      <div className="pane-bar">
        <Segmented label="Table layout" value={mode} onChange={setMode}
                   options={[{ value: "long", label: "Rows" }, { value: "pivot", label: "By replicate" }]} />
        {mode === "pivot" && (
          <select className="input input-sm" aria-label="Value per replicate" value={metric} onChange={(e) => setMetric(e.target.value)}>
            {METRICS.map((m) => <option key={m.value} value={m.value}>{m.label}</option>)}
          </select>
        )}
        <input className="input input-sm" style={{ width: 160 }} placeholder="Filter" aria-label="Filter rows"
               value={filter} onChange={(e) => setFilter(e.target.value)} />
        <label className="check">
          <input type="checkbox" checked={onlySel} onChange={(e) => setOnlySel(e.target.checked)} /> Selected target only
        </label>
        <span className="pane-spacer" />
        <span className="faint pane-count">{rows.length.toLocaleString()} rows</span>
        {mode === "long" && (
          <details className="menu">
            <summary className="btn btn-ghost btn-sm" aria-label="Choose columns"><Columns3 size={14} aria-hidden /> Columns</summary>
            <div className="menu-list" role="group" aria-label="Columns">
              {COLUMNS.map((c) => (
                <label key={c.id} className="check">
                  <input type="checkbox" checked={cols.includes(c.id)} onChange={() => toggleCol(c.id)} /> {c.label}
                </label>
              ))}
            </div>
          </details>
        )}
        <button className="btn btn-ghost btn-sm" onClick={() => void exportCsv()} title="Export this table as CSV">
          <Download size={14} aria-hidden /> CSV
        </button>
      </div>
      {mode === "long" && results && results.length === 0 ? (
        <Empty icon={<Table2 size={22} />} title="No results yet">
          <span>Add targets and replicates, then pick peaks.</span>
        </Empty>
      ) : (
        <div className="pane-scroll grid" ref={scrollRef} role="grid" aria-label="Results" aria-rowcount={rows.length + 1}
             aria-colcount={columns.length}>
          <div className="grid-head" role="row" style={{ gridTemplateColumns: template, width: totalWidth }}>
            {columns.map((c) => {
              const s = sort?.id === c.id ? (sort.desc ? "descending" : "ascending") : "none";
              return (
                <button key={c.id} role="columnheader" aria-sort={s} className={`grid-th ${c.num ? "num" : ""}`} title={c.title}
                        onClick={() => setSort(sort?.id !== c.id ? { id: c.id, desc: false } : sort.desc ? null : { id: c.id, desc: true })}>
                  {c.label}
                  {s === "ascending" && <ArrowUp size={12} aria-hidden />}
                  {s === "descending" && <ArrowDown size={12} aria-hidden />}
                </button>
              );
            })}
          </div>
          <div style={{ height: virt.getTotalSize(), position: "relative", width: totalWidth }}>
            {virt.getVirtualItems().map((v) => {
              const r = rows[v.index];
              const sel = r.precursor_id === selection.nodeId && (mode === "pivot" || r.replicate_id === selection.replicateId);
              return (
                <div
                  key={v.key}
                  role="row"
                  aria-rowindex={v.index + 2}
                  aria-selected={sel}
                  className={`grid-row ${sel ? "sel" : ""} ${(r as Partial<PrecursorRow>).total_area == null && mode === "long" ? "grid-row-empty" : ""}`}
                  style={{ top: v.start, height: ROW_H, gridTemplateColumns: template }}
                  onClick={() => reveal(String(r.precursor_id), mode === "long" ? String(r.replicate_id) : undefined)}
                >
                  {columns.map((c) => {
                    const val = r[c.id];
                    return (
                      <div key={c.id} role="gridcell" className={`grid-td ${c.num ? "num" : ""}`}>
                        {c.fmt ? c.fmt(val) : val == null || (typeof val === "number" && Number.isNaN(val)) ? "–" : String(val)}
                      </div>
                    );
                  })}
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
