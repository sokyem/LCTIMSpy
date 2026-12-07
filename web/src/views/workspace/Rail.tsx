import { Crosshair, Plus, RotateCcw, Trash2, X } from "lucide-react";
import type { ReactNode } from "react";

import { NumberInput, Segmented } from "../../components/ui";
import { fmtMz } from "../../lib/format";
import { MAX_WINDOWS, seriesColor, WINDOW_DASH, windowName } from "../../lib/palette";
import { round } from "../../lib/relayout";
import { DEFAULT_QUERY, type SmoothMethod, useStore } from "../../store";
import type { Workspace } from "./useWorkspace";

const DASH_CSS: Record<string, string> = { solid: "solid", dash: "dashed", dot: "dotted", dashdot: "dashed" };

function Section({ title, tag, children }: { title: string; tag?: "results" | "display"; children: ReactNode }) {
  return (
    <section className="rail-section" aria-label={title}>
      <div className="rail-title">
        {title}
        {tag && (
          <span className={`rail-tag ${tag === "results" ? "rail-tag-results" : ""}`}>
            {tag === "results" ? "affects results" : "display only"}
          </span>
        )}
      </div>
      {children}
    </section>
  );
}

export function Rail({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const datasets = useStore((s) => s.datasets);
  const selected = useStore((s) => s.selected);
  const targets = useStore((s) => s.targets);
  const windows = useStore((s) => s.windows);
  const armed = useStore((s) => s.armed);
  const query = useStore((s) => s.query);
  const stats = useStore((s) => s.stats);
  const display = useStore((s) => s.display);
  const st = useStore.getState();

  const cached = Object.values(datasets).filter((d) => d.cache.status === "cached");
  const focusId = ws.focus?.id;

  const editBound = (i: number, which: "start" | "end", shown: number) => {
    const off = focusId ? ws.offsetOf(focusId) : 0;
    const w = { ...windows[i], [which]: round(shown - off) };
    if (w.end > w.start) st.setWindow(i, w);
    else st.notify("err", "A window's end must be after its start.");
  };
  const focusOff = focusId ? ws.offsetOf(focusId) : 0;
  const rng = query.mobility_range;

  return (
    <aside className="rail" aria-label="Workspace controls">
      <Section title="Samples" tag="results">
        <div className="rail-list">
          {cached.map((d) => {
            const on = selected.includes(d.id);
            return (
              <div className="rail-item" key={d.id} data-focus={d.id === focusId}>
                <input type="checkbox" checked={on} onChange={(e) => st.toggleSelected(d.id, e.target.checked)} aria-label={`Analyse ${d.name}`} />
                <button className="rail-name" disabled={!on} onClick={() => st.setActiveSample(d.id)} title={on ? "Focus this sample (map, peak detection)" : "Tick to include"}>
                  {d.name}
                  {d.group && <span className="faint"> · {d.group}</span>}
                </button>
                {on && (
                  <NumberInput
                    value={ws.offsetOf(d.id)}
                    step={0.01}
                    width={70}
                    label={`RT offset for ${d.name} (min)`}
                    onCommit={(v) => st.setOffset(d.id, round(v))}
                  />
                )}
              </div>
            );
          })}
        </div>
        <p className="rail-note">Bold = focus sample. The number is its RT offset (min): its windows shift by it.</p>
        {Object.values(ws.offsets).some((v) => v) && (
          <button className="btn btn-ghost btn-sm" onClick={() => ws.samples.forEach((d) => st.setOffset(d.id, 0))}>
            <RotateCcw size={13} aria-hidden /> Reset offsets
          </button>
        )}
      </Section>

      <Section title="Targets">
        <div className="rail-list">
          {targets.map((t, i) => {
            const c = seriesColor(t.slot, dark);
            return (
              <label className="rail-item check" key={t.mz}>
                <input
                  type="checkbox"
                  checked={t.enabled}
                  onChange={(e) => {
                    const w = st.setTargetEnabled(i, e.target.checked);
                    if (w) st.notify("err", w);
                  }}
                />
                <span className={`swatch ${c ? "" : "swatch-empty"}`} style={c ? { background: c } : undefined} aria-hidden />
                <span className="rail-grow">{t.label || `m/z ${fmtMz(t.mz)}`}</span>
                <span className="faint num" style={{ fontSize: 11 }}>{fmtMz(t.mz)}</span>
              </label>
            );
          })}
        </div>
        <button className="btn btn-ghost btn-sm" onClick={() => st.setView("targets")}>Edit targets…</button>
      </Section>

      <Section title="RT windows" tag="results">
        <p className="rail-note">Shown for {ws.focus?.name ?? "the focus sample"}{focusOff ? ` (offset ${focusOff > 0 ? "+" : ""}${focusOff})` : ""}.</p>
        {windows.map((w, i) => (
          <div className="rail-window" key={i} data-armed={armed === i}>
            <span className="dash-sample" style={{ borderTopStyle: DASH_CSS[WINDOW_DASH[i]] as "solid" }} aria-hidden />
            <b>{windowName(i)}</b>
            <NumberInput value={round(w.start + focusOff)} label={`${windowName(i)} start (min)`} width={78} onCommit={(v) => editBound(i, "start", v)} />
            <span className="faint">–</span>
            <NumberInput value={round(w.end + focusOff)} label={`${windowName(i)} end (min)`} width={78} onCommit={(v) => editBound(i, "end", v)} />
            <button
              className="btn btn-ghost btn-icon btn-sm"
              onClick={() => st.arm(armed === i ? null : i)}
              aria-pressed={armed === i}
              aria-label={`Redraw ${windowName(i)}`}
              title="Redraw by dragging on a chromatogram"
            >
              <Crosshair size={13} />
            </button>
            <button className="btn btn-ghost btn-icon btn-sm" onClick={() => st.removeWindow(i)} aria-label={`Remove ${windowName(i)}`}>
              <Trash2 size={13} />
            </button>
          </div>
        ))}
        {armed === windows.length && <p className="rail-note" data-armed="true">Drag on a chromatogram to set {windowName(windows.length)}.</p>}
        {windows.length < MAX_WINDOWS && armed !== windows.length && (
          <button className="btn btn-sm" onClick={() => st.arm(windows.length)}>
            <Plus size={13} aria-hidden /> Add window
          </button>
        )}
      </Section>

      <Section title="Mobilogram processing" tag="results">
        <div className="rail-grid">
          <span>m/z tolerance</span>
          <span className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
            <NumberInput value={query.tolerance.value} step={query.tolerance.unit === "Da" ? 0.005 : 1} min={0.0001} width={70} label="m/z tolerance"
                         onCommit={(v) => st.setQuery({ tolerance: { ...query.tolerance, value: v } })} />
            <select className="select input-sm" aria-label="Tolerance unit" value={query.tolerance.unit}
                    onChange={(e) => st.setQuery({ tolerance: { ...query.tolerance, unit: e.target.value as "Da" | "ppm" } })}>
              <option>Da</option>
              <option>ppm</option>
            </select>
          </span>
          <span>Smoothing σ</span>
          <span className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
            <input type="checkbox" aria-label="Smooth mobilograms" checked={query.mobilogram_sigma != null}
                   onChange={(e) => st.setQuery({ mobilogram_sigma: e.target.checked ? 1 : null })} />
            {query.mobilogram_sigma != null && (
              <NumberInput value={query.mobilogram_sigma} step={0.5} min={0.1} width={60} label="Mobilogram smoothing sigma (bins)"
                           onCommit={(v) => st.setQuery({ mobilogram_sigma: v })} />
            )}
            <span className="faint" style={{ fontSize: 11 }}>bins</span>
          </span>
          <span>Baseline</span>
          <label className="check">
            <input type="checkbox" checked={query.baseline_correction} onChange={(e) => st.setQuery({ baseline_correction: e.target.checked })} />
            subtract minimum
          </label>
          <span>Min. intensity</span>
          <span className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
            <input type="checkbox" aria-label="Apply an intensity threshold" checked={query.intensity_threshold != null}
                   onChange={(e) => st.setQuery({ intensity_threshold: e.target.checked ? DEFAULT_QUERY.intensity_threshold : null })} />
            {query.intensity_threshold != null && (
              <NumberInput value={query.intensity_threshold} step={10} min={0} width={80} label="Intensity threshold"
                           onCommit={(v) => st.setQuery({ intensity_threshold: v })} />
            )}
          </span>
          <span>1/K0 range</span>
          {rng ? (
            <span className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
              <NumberInput value={rng[0]} step={0.001} width={70} label="Mobility range low (1/K0)"
                           onCommit={(v) => (v < rng[1] ? st.setQuery({ mobility_range: [v, rng[1]] }) : st.notify("err", "Low must be below high."))} />
              <span className="faint">–</span>
              <NumberInput value={rng[1]} step={0.001} width={70} label="Mobility range high (1/K0)"
                           onCommit={(v) => (v > rng[0] ? st.setQuery({ mobility_range: [rng[0], v] }) : st.notify("err", "High must be above low."))} />
              <button className="btn btn-ghost btn-icon btn-sm" aria-label="Use every mobility bin" title="Use every mobility bin" onClick={() => st.setQuery({ mobility_range: null })}>
                <X size={13} />
              </button>
            </span>
          ) : (
            <span className="faint" style={{ fontSize: 12 }}>all bins</span>
          )}
        </div>
        {!rng && <p className="rail-note">To leave out an interfering conformer, use "Limit 1/K0 range" on the mobilograms and drag.</p>}
      </Section>

      <Section title="Statistics" tag="results">
        <Segmented
          label="Metric"
          value={stats.metric}
          options={[
            { value: "mobility_difference", label: "Δ mean" },
            { value: "peak_mobility_difference", label: "Δ peak" },
          ]}
          onChange={(v) => st.setStats({ metric: v })}
        />
        <div className="rail-grid">
          <span>Correction</span>
          <select className="select input-sm" aria-label="Multiple-testing correction" value={stats.correction}
                  onChange={(e) => st.setStats({ correction: e.target.value as typeof stats.correction })}>
            <option value="bonferroni">Bonferroni</option>
            <option value="holm">Holm</option>
            <option value="tukey">Tukey HSD</option>
            <option value="none">None</option>
          </select>
          <span>α</span>
          <NumberInput value={stats.alpha} step={0.01} min={0.0001} max={0.5} width={70} label="Alpha" onCommit={(v) => st.setStats({ alpha: v })} />
          <span>Min. samples</span>
          <NumberInput value={stats.min_samples} step={1} min={2} width={70} label="Minimum samples" onCommit={(v) => st.setStats({ min_samples: Math.round(v) })} />
          <span>Test</span>
          <label className="check">
            <input type="checkbox" checked={!stats.equal_var} onChange={(e) => st.setStats({ equal_var: !e.target.checked })} />
            Welch (unequal var.)
          </label>
        </div>
      </Section>

      <Section title="Chromatogram smoothing" tag="display">
        <div className="rail-grid">
          <span>Method</span>
          <select className="select input-sm" aria-label="Chromatogram smoothing" value={display.smoothing.method}
                  onChange={(e) => st.setDisplay({ smoothing: { ...display.smoothing, method: e.target.value as SmoothMethod } })}>
            <option value="none">None</option>
            <option value="savgol">Savitzky–Golay</option>
            <option value="gaussian">Gaussian</option>
          </select>
          {display.smoothing.method === "savgol" && (
            <>
              <span>Window</span>
              <NumberInput value={display.smoothing.points} step={2} min={3} max={101} width={70} label="Savitzky-Golay window (points)"
                           onCommit={(v) => st.setDisplay({ smoothing: { ...display.smoothing, points: Math.round(v) } })} />
            </>
          )}
          {display.smoothing.method === "gaussian" && (
            <>
              <span>σ (points)</span>
              <NumberInput value={display.smoothing.sigma} step={0.5} min={0.1} max={50} width={70} label="Gaussian sigma (points)"
                           onCommit={(v) => st.setDisplay({ smoothing: { ...display.smoothing, sigma: v } })} />
            </>
          )}
        </div>
      </Section>
    </aside>
  );
}
