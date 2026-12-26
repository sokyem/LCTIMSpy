// Step 4: one group's journal figure: pick panels, a journal width and the data shown,
// preview it at true size, export the figure or any single panel (PDF / SVG / TIFF / PNG,
// and the source data behind every panel).

import { Download, Loader2 } from "lucide-react";
import { useMemo, useState } from "react";

import { api, ApiError } from "../../api/client";
import { Banner } from "../../components/ui";
import { useDoc } from "../../doc/docStore";
import type { IsomerGroup, Project } from "../../doc/types";
import { compose, figureHeightMm } from "../../figures/journal/compose";
import { FORMATS, type JournalFormat, saveFigure, StyleError } from "../../figures/journal/exportJournal";
import { MAX_HEIGHT_MM, type PresetId, PRESETS, presetWidthMm } from "../../figures/journal/journal";
import { toSvg } from "../../figures/journal/scene";
import type { Annotation } from "../../figures/msms";
import {
  availablePanels,
  DEFAULT_PANELS,
  eicData,
  familyOf,
  type FigureData,
  figureRows,
  mobilogramData,
  type PanelId,
  PANELS,
  panelSlot,
  peakLabel,
  precursorOf,
  type SiteResult,
} from "../../lib/isoforms";
import { useFetch } from "../../lib/useFetch";

interface ChromOut {
  replicates: { replicate_id: string; peaks: { molecule_id: string | null; rt_start: number; rt_end: number; excluded: boolean }[];
                traces: { kind: string; mz: number; rt: number[]; intensity: number[] }[] }[];
}
interface MobOut {
  series: { replicate_id: string; molecule_id: string | null; mobility: number[]; intensity: number[] }[];
}

const ZOOMS = [1, 1.5, 2];

export function FigureBuilder({ group, project, result }: { group: IsomerGroup; project: Project; result: SiteResult | null }) {
  const [preset, setPreset] = useState<PresetId>("double");
  const [customMm, setCustomMm] = useState(150);
  const widthMm = presetWidthMm(preset, customMm);
  const reps = project.replicates.filter((r) => !r.excluded);
  const [repId, setRepId] = useState<string>(reps[0]?.id ?? "");
  const rep = reps.find((r) => r.id === repId) ?? reps[0] ?? null;
  const [family, setFamily] = useState(false);
  const comparisons = result?.comparisons ?? [];
  const [other, setOther] = useState<string | null>(null);
  const comparison = comparisons.find((c) => c.other === other) ?? comparisons[0] ?? null;
  const shiftIds = Object.keys(result?.shift_site ?? {}).filter((k) => result!.shift_site[k].candidates.length > 1);
  const [shiftMol, setShiftMol] = useState<string | null>(null);
  const shiftMolecule = shiftIds.includes(shiftMol ?? "") ? shiftMol : shiftIds[0] ?? null;
  const [picked, setPicked] = useState<PanelId[]>(DEFAULT_PANELS);
  const [zoom, setZoom] = useState(1);
  const [format, setFormat] = useState<JournalFormat>("pdf");
  const [busy, setBusy] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);
  const charge = result?.charge ?? group.molecules[0]?.precursors[0]?.charge ?? null;
  const rev = useDoc((s) => s.status.rev);

  // EIC: this group's trace (and optionally the family's) in the chosen run, monoisotopic.
  const fam = family ? familyOf(project, group) : [group];
  const eic = useFetch(rep && charge ? `eic:${rev}:${rep.id}:${charge}:${fam.map((g) => g.id).join(",")}` : null, async (signal) => {
    const out = await Promise.all(fam.map(async (g) => {
      const p = precursorOf(g, g.molecules[0]?.id ?? "", charge);
      if (!p) return null;
      const r = await api.post<ChromOut>(`/quant/${encodeURIComponent(p.id)}/chromatograms`, { replicate_ids: [rep!.id], level: "ms1", max_points: 1500 }, signal);
      const one = r.replicates[0];
      const mono = one?.traces.filter((t) => t.kind === "isotope").sort((a, b) => a.mz - b.mz)[0] ?? one?.traces[0];
      return { g, one, mono };
    }));
    const own = out.find((x) => x?.g.id === group.id);
    return eicData(
      out.filter((x) => x?.mono).map((x) => ({ label: x!.g.origin?.key ?? x!.g.label, x: x!.mono!.rt, y: x!.mono!.intensity, own: x!.g.id === group.id })),
      own?.one?.peaks ?? [], group);
  });

  const mob = useFetch(rep && charge ? `mob:${rev}:${rep.id}:${charge}:${group.id}` : null, async (signal) => {
    const p = precursorOf(group, group.molecules[0]?.id ?? "", charge);
    if (!p) return null;
    const r = await api.post<MobOut>(`/quant/${encodeURIComponent(p.id)}/mobilograms`, { replicate_ids: [rep!.id] }, signal);
    return mobilogramData(r.series, group);
  });

  // The mirror: the best spectrum of each peak of the comparison.
  const pairKey = comparison ? `${comparison.reference}:${comparison.other}` : result?.peaks[0]?.molecule_id ?? "";
  const mirror = useFetch(result && charge ? `mirror:${result.computed ?? ""}:${pairKey}` : null, async (signal) => {
    const ids = comparison ? [comparison.reference, comparison.other] : [result!.peaks.find((p) => p.best)?.molecule_id ?? ""];
    const anns = await Promise.all(ids.map(async (mid) => {
      const best = result!.peaks.find((p) => p.molecule_id === mid)?.best;
      const p = precursorOf(group, mid, charge);
      if (!best || !p) return null;
      return api.post<Annotation>("/msms/annotate", { precursor_id: p.id, replicate_id: best.replicate_id, spectrum_id: best.spectrum_id, molecule_id: mid }, signal);
    }));
    const name = (a: Annotation | null, mid: string) => `${peakLabel(group, mid)}${a?.rt != null ? ` · RT ${a.rt.toFixed(2)} min` : ""}`;
    if (!anns[0]) return null;
    return { top: anns[0], topName: name(anns[0], ids[0]), bottom: anns[1] ?? null, bottomName: anns[1] ? name(anns[1], ids[1]) : "" };
  });

  const data: FigureData = {
    group, result, comparison, shiftMolecule,
    eic: eic.data ?? null, mobilograms: mob.data ?? null, mirror: mirror.data ?? null,
  };
  const available = availablePanels(data);
  const ids = picked.filter((p) => available.has(p));
  const figure = useMemo(() => {
    try {
      return ids.length ? compose({ widthMm, rows: figureRows(ids, data, widthMm) }) : null;
    } catch (e) {
      return e as Error;
    }
    // data's parts are the fetch results above
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ids.join(","), widthMm, eic.data, mob.data, mirror.data, result, comparison, shiftMolecule]);
  const loading = eic.loading || mob.loading || mirror.loading;
  const title = `${group.label}`.replace(/[·]/g, "-");

  const save = async (which: "figure" | PanelId) => {
    setExportError(null);
    setBusy(true);
    try {
      const fig = which === "figure"
        ? (figure instanceof Error || !figure ? null : figure)
        : (() => {
            const slot = panelSlot(which, data, widthMm);
            return slot ? compose({ widthMm, rows: [[slot]], letters: false }) : null;
          })();
      if (!fig) return;
      await saveFigure(fig, format, which === "figure" ? title : `${title} ${which}`);
    } catch (e) {
      setExportError(e instanceof StyleError ? e.issues.join("; ") : e instanceof ApiError ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const toggle = (id: PanelId, on: boolean) => setPicked(on ? [...picked, id] : picked.filter((x) => x !== id));
  const fig = figure instanceof Error ? null : figure;
  const tooTall = fig ? figureHeightMm(fig) > MAX_HEIGHT_MM : false;

  return (
    <section className="card" aria-labelledby="iso-fig-h">
      <div className="card-head">
        <h2 id="iso-fig-h">4 · Figure</h2>
        <span className="faint" style={{ fontSize: 12 }}>Nature style: Helvetica 5–7 pt, lines ≥ 0.25 pt, colour-blind-safe; source data per panel</span>
      </div>
      <div className="card-body stack" style={{ gap: 12 }}>
        <div className="row" style={{ gap: 12, alignItems: "flex-end" }}>
          <label className="field">
            <span>Width</span>
            <select className="select" value={preset} onChange={(e) => setPreset(e.target.value as PresetId)} aria-label="Figure width">
              {Object.values(PRESETS).map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
              <option value="custom">Custom</option>
            </select>
          </label>
          {preset === "custom" && (
            <label className="field">
              <span>mm</span>
              <input className="input" type="number" min={30} max={183} value={customMm} style={{ width: 80 }}
                     onChange={(e) => setCustomMm(Number(e.target.value) || 89)} />
            </label>
          )}
          <label className="field">
            <span>Run (EIC, mobilograms)</span>
            <select className="select" value={rep?.id ?? ""} onChange={(e) => setRepId(e.target.value)}>
              {reps.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
            </select>
          </label>
          {comparisons.length > 1 && (
            <label className="field">
              <span>Pair</span>
              <select className="select" value={comparison?.other ?? ""} onChange={(e) => setOther(e.target.value)}>
                {comparisons.map((c) => <option key={c.other} value={c.other}>{peakLabel(group, c.other)} vs {peakLabel(group, c.reference)}</option>)}
              </select>
            </label>
          )}
          {shiftIds.length > 1 && (
            <label className="field">
              <span>Mass-shift site of</span>
              <select className="select" value={shiftMolecule ?? ""} onChange={(e) => setShiftMol(e.target.value)}>
                {shiftIds.map((m) => <option key={m} value={m}>{peakLabel(group, m)}</option>)}
              </select>
            </label>
          )}
          <label className="row" style={{ gap: 6, paddingBottom: 6 }}>
            <input type="checkbox" checked={family} onChange={(e) => setFamily(e.target.checked)} />
            <span>EIC: overlay the family's other forms</span>
          </label>
        </div>
        <fieldset className="row" style={{ gap: 12, border: 0, padding: 0, margin: "10px 0 0" }}>
          <legend className="faint" style={{ fontSize: 12, marginBottom: 4 }}>Panels</legend>
          {PANELS.map((p) => (
            <label key={p.id} className="row" style={{ gap: 4 }} title={available.has(p.id) ? "" : "no data for this panel yet"}>
              <input type="checkbox" checked={picked.includes(p.id)} disabled={!available.has(p.id)} onChange={(e) => toggle(p.id, e.target.checked)} />
              <span className={available.has(p.id) ? "" : "faint"}>{p.name}</span>
            </label>
          ))}
        </fieldset>
        {!result && <p className="faint" style={{ fontSize: 12 }}>MS/MS, site and CID-TIMS panels appear once the group is analysed.</p>}
        <div className="row" style={{ gap: 8, marginTop: 10 }}>
          <label className="field">
            <span>Format</span>
            <select className="select" value={format} onChange={(e) => setFormat(e.target.value as JournalFormat)} aria-label="Export format">
              {FORMATS.map((f) => <option key={f.id} value={f.id}>{f.name}</option>)}
            </select>
          </label>
          <button className="btn btn-primary" style={{ alignSelf: "flex-end" }} disabled={!fig || busy || (format !== "source" && !!fig?.issues.length)}
                  onClick={() => void save("figure")}>
            {busy ? <Loader2 size={14} className="spin" aria-hidden /> : <Download size={14} aria-hidden />} Export figure
          </button>
          <label className="field">
            <span>Zoom</span>
            <select className="select" value={zoom} onChange={(e) => setZoom(Number(e.target.value))} aria-label="Preview zoom">
              {ZOOMS.map((z) => <option key={z} value={z}>{z === 1 ? "True size" : `${z * 100}%`}</option>)}
            </select>
          </label>
          {fig && <span className="faint" style={{ fontSize: 12, alignSelf: "flex-end" }}>{widthMm} × {figureHeightMm(fig).toFixed(0)} mm</span>}
          {loading && <Loader2 size={14} className="spin" aria-label="Loading figure data" style={{ alignSelf: "flex-end" }} />}
        </div>
        {exportError && <Banner kind="err" title="Cannot export">{exportError}</Banner>}
        {figure instanceof Error && <Banner kind="err" title="Cannot draw the figure">{figure.message}</Banner>}
        {fig && fig.issues.length > 0 && (
          <Banner kind="warn" title={tooTall ? `Taller than ${MAX_HEIGHT_MM} mm: untick a panel or use a wider preset` : "Breaks a journal rule"}>
            {fig.issues.slice(0, 4).map((i) => i.message).join("; ")}
          </Banner>
        )}
        {fig && (
          <div className="figure-preview" style={{ overflow: "auto", marginTop: 10, background: "#fff", padding: 8, border: "1px solid var(--border)" }}>
            {/* toSvg escapes every text run, so project labels cannot inject markup. */}
            <div role="img" aria-label={`Figure preview, ${fig.panels.length} panels`}
                 style={{ width: `${widthMm * zoom}mm` }}
                 dangerouslySetInnerHTML={{ __html: toSvg(fig, "svg").replace(/width="[\d.]+mm" height="[\d.]+mm"/, 'width="100%"') }} />
          </div>
        )}
        {fig && (
          <div className="row" style={{ gap: 6, marginTop: 8 }}>
            <span className="faint" style={{ fontSize: 12 }}>Single panels at {widthMm} mm:</span>
            {ids.map((id) => (
              <button key={id} className="btn btn-sm" disabled={busy} onClick={() => void save(id)}>
                {PANELS.find((p) => p.id === id)!.name}
              </button>
            ))}
          </div>
        )}
        {!fig && !loading && <p className="muted" style={{ marginTop: 10 }}>No panel to draw yet.</p>}
      </div>
    </section>
  );
}
