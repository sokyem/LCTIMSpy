import { FileDown, Microscope, ZoomOut } from "lucide-react";
import { useMemo, useState } from "react";
import { renderToStaticMarkup } from "react-dom/server";

import { api, ApiError } from "../api/client";
import { Banner, Empty } from "../components/ui";
import { useDoc } from "../doc/docStore";
import { AnnotatedSpectrum } from "../figures/AnnotatedSpectrum";
import { savePdf, saveSvg } from "../figures/exportFigure";
import { type Annotation, buildFigure, DEFAULT_OPTIONS, figureTheme, type FigureOptions, mzAt } from "../figures/msms";
import { useDarkMode } from "../lib/theme";
import { useNodeSize } from "../lib/useElementSize";
import { useFetch } from "../lib/useFetch";
import { useStore } from "../store";
import { isomerName, SelectTarget, useFocus } from "./common";

export interface MsmsSpectrum {
  replicate_id: string;
  replicate: string;
  spectrum_id: number;
  rt: number | null;
  mobility: number | null;
  intensity: number | null;
  isotope: number;
  isolation_mz: number | null;
  isolation_width: number | null;
  collision_energy: number | null;
  molecule_id: string | null;
  ambiguous: boolean;
  reasons: string[];
}

interface Settings {
  ionTypes: string[];
  losses: string[];
  maxCharge: number;
  tolPpm: number;
}

const ION_TYPES = ["a", "b", "c", "x", "y", "z"];
const DEFAULT_SETTINGS: Settings = { ionTypes: ["b", "y"], losses: [], maxCharge: 2, tolPpm: 20 };
const EXPORT_WIDTH = 720;
const fmt = (v: number | null | undefined, d: number) => (v == null || !Number.isFinite(v) ? "–" : v.toFixed(d));
const sci = (v: number | null | undefined) => (v == null ? "–" : v >= 1e4 ? v.toExponential(1) : v.toFixed(0));

/** The spectrum to show first: the most intense clean one of the isomer in this replicate, else anywhere. */
export function pickSpectrum(spectra: MsmsSpectrum[], moleculeId: string | null, replicateId: string | null): MsmsSpectrum | null {
  const by = (f: (s: MsmsSpectrum) => boolean) =>
    spectra.filter(f).sort((a, b) => (b.intensity ?? 0) - (a.intensity ?? 0))[0] ?? null;
  return by((s) => s.molecule_id === moleculeId && !s.ambiguous && s.replicate_id === replicateId)
    ?? by((s) => s.molecule_id === moleculeId && !s.ambiguous)
    ?? by((s) => s.molecule_id === moleculeId)
    ?? by((s) => s.replicate_id === replicateId) ?? by(() => true);
}

/**
 * DDA-PASEF MS/MS of the selected target: its spectra in every replicate (with the
 * isomer each belongs to), one annotated with fragment ions as a publication
 * figure, mirrored against the theoretical ions or the other isomer's spectrum,
 * exported as SVG or PDF.
 */
export function MsmsPane() {
  const { project, shown, replicate, isomerId } = useFocus();
  const rev = useDoc((s) => s.status.rev);
  const notify = useStore((s) => s.notify);
  const dark = useDarkMode();
  const [chosen, setChosen] = useState<{ pid: string; replicate_id: string; spectrum_id: number } | null>(null);
  const [allReps, setAllReps] = useState(false);
  const [settings, setSettings] = useState<Settings>(DEFAULT_SETTINGS);
  const [opts, setOpts] = useState<FigureOptions>(DEFAULT_OPTIONS);
  const [mirror, setMirror] = useState<string>("none"); // "none" | "theoretical" | molecule id
  const [range, setRange] = useState<[number, number] | null>(null);
  const [drag, setDrag] = useState<{ x0: number; x1: number } | null>(null);
  const [boxRef, { width }, boxEl] = useNodeSize<HTMLDivElement>();

  const pid = shown?.precursor.id ?? null;
  const list = useFetch<{ precursor_id: string; spectra: MsmsSpectrum[]; extracted: number }>(
    pid ? `${pid}|${rev}` : null, (signal) => api.get(`/msms/${pid}/spectra`, signal), 100);
  // While another target's list is still loading, show none of the previous one's.
  const spectra = useMemo(() => (list.data?.precursor_id === pid ? list.data.spectra : []), [list.data, pid]);
  const current = useMemo(() => {
    if (chosen && chosen.pid === pid) {
      const s = spectra.find((x) => x.replicate_id === chosen.replicate_id && x.spectrum_id === chosen.spectrum_id);
      if (s) return s;
    }
    return pickSpectrum(spectra, isomerId, replicate?.id ?? null);
  }, [spectra, chosen, pid, isomerId, replicate?.id]);
  const asMolecule = current?.molecule_id ?? isomerId;

  const request = (s: MsmsSpectrum | null, moleculeId: string | null) =>
    s && pid ? { precursor_id: pid, replicate_id: s.replicate_id, spectrum_id: s.spectrum_id, molecule_id: moleculeId,
                 ion_types: settings.ionTypes, losses: settings.losses, max_charge: settings.maxCharge, tol_ppm: settings.tolPpm } : null;
  const topReq = request(current, asMolecule);
  const top = useFetch<Annotation>(topReq ? JSON.stringify(topReq) : null, (signal) => api.post("/msms/annotate", topReq, signal), 50);

  const other = mirror !== "none" && mirror !== "theoretical" ? mirror : null;
  const otherSpectrum = useMemo(() => (other ? pickSpectrum(spectra.filter((s) => s.molecule_id === other), other, current?.replicate_id ?? null) : null),
    [other, spectra, current?.replicate_id]);
  const bottomReq = request(otherSpectrum, other);
  const bottom = useFetch<Annotation>(bottomReq ? JSON.stringify(bottomReq) : null, (signal) => api.post("/msms/annotate", bottomReq, signal), 50);

  const bottomData = mirror === "theoretical" ? "theoretical" as const : other ? bottom.data : null;
  const height = mirror !== "none" ? 560 : 420;
  const model = useMemo(() => (top.data && width > 200
    ? buildFigure({ top: top.data, bottom: bottomData, range, width, height, options: opts, theme: figureTheme(dark) })
    : null), [top.data, bottomData, range, width, height, opts, dark]);

  if (!project || !shown) return <SelectTarget what="its MS/MS spectra" />;
  const group = shown.group;
  const shownSpectra = allReps ? spectra : spectra.filter((s) => s.replicate_id === replicate?.id);

  const exportAs = async (kind: "svg" | "pdf") => {
    if (!top.data) return;
    // Always the light theme, at a fixed column-friendly width.
    const m = buildFigure({ top: top.data, bottom: bottomData, range, width: EXPORT_WIDTH, height, options: opts, theme: figureTheme(false) });
    const markup = renderToStaticMarkup(<AnnotatedSpectrum model={m} />);
    const name = `${(top.data.sequence ?? top.data.molecule).replace(/[^\w.-]+/g, "_")}_${top.data.replicate}_${top.data.spectrum_id}.${kind}`;
    try {
      if (kind === "svg") saveSvg(markup, name);
      else await savePdf(markup, m.width, m.height, name);
    } catch (e) {
      notify("err", e instanceof ApiError ? e.message : `Export failed: ${String(e)}`);
    }
  };

  const toggle = (key: "ionTypes" | "losses", v: string) =>
    setSettings((s) => {
      const on = s[key].includes(v);
      const next = on ? s[key].filter((x) => x !== v) : [...s[key], v];
      return key === "ionTypes" && !next.length ? s : { ...s, [key]: next };
    });

  // Drag across the plot to zoom m/z; double-click shows everything again.
  const local = (e: React.PointerEvent) => e.clientX - (boxEl?.getBoundingClientRect().left ?? 0);
  const inPlot = (x: number) => model && x >= model.plot.left && x <= model.plot.right;

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">{shown.group.label} · {shown.precursor.mz.toFixed(4)} {shown.precursor.charge}+</strong>
        <span className="pane-spacer" />
        <button className="btn btn-ghost btn-sm" onClick={() => setRange(null)} disabled={!range} title="Show the whole spectrum (or double-click it)">
          <ZoomOut size={14} aria-hidden /> Reset zoom
        </button>
        <button className="btn btn-ghost btn-sm" onClick={() => void exportAs("svg")} disabled={!top.data}>
          <FileDown size={14} aria-hidden /> SVG
        </button>
        <button className="btn btn-ghost btn-sm" onClick={() => void exportAs("pdf")} disabled={!top.data}>
          <FileDown size={14} aria-hidden /> PDF
        </button>
      </div>
      <div className="pane-bar pane-bar-sub" role="toolbar" aria-label="Annotation">
        <span className="faint">Ions</span>
        {ION_TYPES.map((t) => (
          <button key={t} className="btn btn-ghost btn-sm chip" aria-pressed={settings.ionTypes.includes(t)} onClick={() => toggle("ionTypes", t)}>{t}</button>
        ))}
        {["H2O", "NH3"].map((l) => (
          <button key={l} className="btn btn-ghost btn-sm chip" aria-pressed={settings.losses.includes(l)} onClick={() => toggle("losses", l)}
                  title={`Also label the fragments' ${l} losses`}>−{l}</button>
        ))}
        <select className="input input-sm" aria-label="Fragment charge" value={settings.maxCharge}
                onChange={(e) => setSettings({ ...settings, maxCharge: Number(e.target.value) })}>
          {[1, 2, 3].map((z) => <option key={z} value={z}>≤ {z}+</option>)}
        </select>
        <select className="input input-sm" aria-label="Tolerance" value={settings.tolPpm}
                onChange={(e) => setSettings({ ...settings, tolPpm: Number(e.target.value) })}>
          {[5, 10, 20, 50].map((t) => <option key={t} value={t}>{t} ppm</option>)}
        </select>
        {group.molecules.length > 1 && (
          <label className="row" style={{ gap: 6 }}>
            <span className="faint">mirror</span>
            <select className="input input-sm" aria-label="Mirror" value={mirror} onChange={(e) => setMirror(e.target.value)}>
              <option value="none">none</option>
              <option value="theoretical">theoretical</option>
              {group.molecules.filter((m) => m.id !== asMolecule).map((m) => (
                <option key={m.id} value={m.id}>{isomerName(group, m.id)} spectrum</option>
              ))}
            </select>
          </label>
        )}
        {group.molecules.length <= 1 && (
          <label className="check"><input type="checkbox" checked={mirror === "theoretical"} onChange={(e) => setMirror(e.target.checked ? "theoretical" : "none")} /> Mirror theoretical</label>
        )}
        <select className="input input-sm" aria-label="Labels" value={opts.topN} onChange={(e) => setOpts({ ...opts, topN: Number(e.target.value) })}>
          {[10, 20, 30, 50, 100].map((n) => <option key={n} value={n}>{n} labels</option>)}
        </select>
        <label className="check"><input type="checkbox" checked={opts.ppm} onChange={(e) => setOpts({ ...opts, ppm: e.target.checked })} /> ppm</label>
        <label className="check"><input type="checkbox" checked={opts.ladder} onChange={(e) => setOpts({ ...opts, ladder: e.target.checked })} /> Ladder</label>
      </div>
      <div className="pane-scroll">
        {list.error && <Banner kind="err" title="Could not list the MS/MS spectra">{list.error.message}</Banner>}
        {top.error && <Banner kind="err" title="Could not annotate the spectrum">{top.error.message}</Banner>}
        {list.data && !spectra.length && (
          <Empty icon={<Microscope size={22} />} title="No MS/MS spectra">
            <span>No DDA-PASEF precursor of m/z {shown.precursor.mz.toFixed(4)} ({shown.precursor.charge}+) was fragmented in the {list.data.extracted} extracted replicate(s).</span>
          </Empty>
        )}
        {top.data?.note && <p className="faint pad">{top.data.note}</p>}
        {other && !otherSpectrum && list.data && <p className="faint pad">No spectrum of {isomerName(group, other)} to mirror.</p>}
        {/* Always mounted, so its width is measured from the start. */}
        <div ref={boxRef} className="msms-figure" style={{ height: model ? undefined : spectra.length ? height : 0 }}
                 onPointerDown={(e) => {
                   const x = local(e);
                   if (inPlot(x)) {
                     (e.target as Element).setPointerCapture?.(e.pointerId);
                     setDrag({ x0: x, x1: x });
                   }
                 }}
                 onPointerMove={(e) => drag && setDrag({ ...drag, x1: Math.max(model!.plot.left, Math.min(model!.plot.right, local(e))) })}
                 onPointerUp={() => {
                   if (drag && model && Math.abs(drag.x1 - drag.x0) > 6) {
                     const a = mzAt(model, Math.min(drag.x0, drag.x1));
                     const b = mzAt(model, Math.max(drag.x0, drag.x1));
                     setRange([a, b]);
                   }
                   setDrag(null);
                 }}
                 onDoubleClick={() => setRange(null)}>
              {model && (
                <AnnotatedSpectrum model={model}>
                  {drag && (
                    <rect x={Math.min(drag.x0, drag.x1)} y={model.plot.top} width={Math.abs(drag.x1 - drag.x0)} height={model.plot.bottom - model.plot.top}
                          fill="var(--band)" stroke="var(--primary)" strokeWidth={1} />
                  )}
                </AnnotatedSpectrum>
              )}
            </div>
            {model && model.dropped > 0 && (
              <p className="faint pad">{model.dropped} label(s) left out where they would overlap; zoom in to see them.</p>
            )}
            {spectra.length > 0 && <>
            <div className="pane-bar pane-bar-sub">
              <span className="faint">{shownSpectra.length} of {spectra.length} spectra</span>
              <span className="pane-spacer" />
              <label className="check"><input type="checkbox" checked={allReps} onChange={(e) => setAllReps(e.target.checked)} /> All replicates</label>
            </div>
            <table className="grid-table" aria-label="MS/MS spectra">
              <thead>
                <tr>
                  <th>Replicate</th><th className="num">#</th><th className="num">RT</th><th className="num">1/K0</th>
                  <th className="num">Intensity</th><th className="num" title="Isotope the precursor was picked at (0 = monoisotopic)">Iso</th>
                  <th>Isomer</th>
                </tr>
              </thead>
              <tbody>
                {shownSpectra.map((s) => {
                  const sel = current?.replicate_id === s.replicate_id && current.spectrum_id === s.spectrum_id;
                  return (
                    <tr key={`${s.replicate_id}|${s.spectrum_id}`} className={sel ? "sel" : ""} aria-selected={sel}
                        onClick={() => { if (pid) setChosen({ pid, replicate_id: s.replicate_id, spectrum_id: s.spectrum_id }); setRange(null); }}>
                      <td>{s.replicate}</td>
                      <td className="num">{s.spectrum_id}</td>
                      <td className="num">{fmt(s.rt, 3)}</td>
                      <td className="num">{fmt(s.mobility, 4)}</td>
                      <td className="num">{sci(s.intensity)}</td>
                      <td className="num">{s.isotope}</td>
                      <td title={s.reasons.join("; ")}>
                        {s.molecule_id ? isomerName(group, s.molecule_id) : <span className="faint">–</span>}
                        {s.ambiguous && <span className="badge badge-warn" style={{ marginLeft: 6 }}>{s.molecule_id ? "check" : "ambiguous"}</span>}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            </>}
      </div>
    </div>
  );
}
