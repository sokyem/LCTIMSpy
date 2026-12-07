import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { AlignHorizontalJustifyCenter, Download, Loader2, MousePointerSquareDashed, Sparkles } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { api, ApiError, download, type Peak } from "../../api/client";
import { Plot } from "../../components/Plot";
import { Banner } from "../../components/ui";
import { MAX_WINDOWS, seriesColor, WINDOW_DASH, windowName } from "../../lib/palette";
import { normalize, round } from "../../lib/relayout";
import { cssVar } from "../../lib/theme";
import { alignOffset, isMove, shapeEdits, shifted, stackedDomains, yId, yKey } from "../../lib/workspace";
import { useStore } from "../../store";
import { Panel } from "./Panel";
import type { Workspace } from "./useWorkspace";

const ROW_PX = 150;

export function ChromatogramPanel({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { samples, focus, tgs, eic, offsetOf, slotOf, labelOf } = ws;
  const windows = useStore((s) => s.windows);
  const armed = useStore((s) => s.armed);
  const display = useStore((s) => s.display);
  const query = useStore((s) => s.query);
  const { setWindow, setWindows, fillArmed, setOffset, setDisplay, setActiveSample, notify } = useStore.getState();
  const plotRef = useRef<HTMLDivElement | null>(null);
  const [busy, setBusy] = useState<"detect" | "align" | null>(null);

  const n = samples.length;
  const nW = windows.length;
  const domains = useMemo(() => stackedDomains(n, n > 1 ? 0.06 / Math.max(1, n / 3) : 0), [n]);
  const rowOf = (id: string) => samples.findIndex((d) => d.id === id);

  // Shape k = sample (k / nW), window (k % nW): what the relayout parser maps back.
  const shapeXs = useMemo<[number, number][]>(
    () => samples.flatMap((d) => shifted(windows, offsetOf(d.id)).map((w) => [round(w.start), round(w.end)] as [number, number])),
    [samples, windows, ws.offsets],
  );

  const data = useMemo<Data[]>(() => {
    const out: Data[] = [];
    for (const s of eic.data?.series ?? []) {
      const row = rowOf(s.dataset_id);
      if (row < 0) continue;
      const name = labelOf(s.target_mz);
      out.push({
        type: "scatter",
        mode: "lines",
        x: s.x,
        y: display.normEic ? normalize(s.y) : s.y,
        xaxis: "x",
        yaxis: yId(row),
        name,
        legendgroup: String(s.target_mz),
        showlegend: row === 0,
        line: { color: seriesColor(slotOf(s.target_mz), dark) ?? undefined, width: 1.6 },
        hovertemplate: `${samples[row].name} · ${name}<br>RT %{x:.3f} min<br>%{y:.3~s}<extra></extra>`,
      });
    }
    // The RT cursor (aligned time): a rule in every row, at that sample's own RT.
    if (display.cursor != null) {
      const top = new Map<number, number>();
      for (const t of out) {
        const { yaxis, y: ys } = t as { yaxis: string; y: number[] };
        const row = yaxis === "y" ? 0 : Number(yaxis.slice(1)) - 1;
        top.set(row, Math.max(top.get(row) ?? 0, ...ys));
      }
      const ink = cssVar("--text");
      samples.forEach((d, row) => {
        const x = display.cursor! + offsetOf(d.id);
        out.push({
          type: "scatter", mode: "lines", x: [x, x], y: [0, top.get(row) || 1], xaxis: "x", yaxis: yId(row),
          name: "RT cursor", showlegend: false, hoverinfo: "skip",
          line: { color: ink, width: 1, dash: "dot" },
        });
      });
    }
    return out;
  }, [eic.data, display.normEic, display.cursor, ws.offsets, dark, tgs, samples]);

  const layout = useMemo<Partial<Layout>>(() => {
    const band = cssVar("--band");
    const edge = cssVar("--band-edge");
    const text = cssVar("--text");
    const muted = cssVar("--text-muted");
    const shapes: Partial<Shape>[] = [];
    samples.forEach((d, row) => {
      shifted(windows, offsetOf(d.id)).forEach((w, i) => {
        shapes.push({
          type: "rect",
          xref: "x",
          yref: `${yId(row)} domain` as never,
          x0: w.start,
          x1: w.end,
          y0: 0,
          y1: 1,
          fillcolor: band,
          line: { color: edge, width: 1.3, dash: WINDOW_DASH[i] },
          layer: "below",
          label: row === 0 ? { text: windowName(i), textposition: "top left", font: { color: text, size: 11 } } : undefined,
        });
      });
    });
    const annotations: Partial<Annotations>[] = samples.map((d, row) => {
      const off = offsetOf(d.id);
      const isFocus = d.id === focus?.id;
      return {
        xref: "paper",
        yref: `${yId(row)} domain` as never,
        x: 1,
        y: 1,
        xanchor: "right",
        yanchor: "top",
        showarrow: false,
        align: "right",
        text: `${isFocus ? "<b>" : ""}${d.name}${isFocus ? "</b>" : ""}${off ? `  <span style="color:${muted}">${off > 0 ? "+" : ""}${off.toFixed(3)} min</span>` : ""}`,
        font: { color: text, size: 11 },
        bgcolor: dark ? "rgba(17,26,46,0.85)" : "rgba(255,255,255,0.85)",
      };
    });
    const l: Record<string, unknown> = {
      dragmode: armed != null ? "select" : "zoom",
      selectdirection: "h",
      selections: [],
      shapes,
      annotations,
      hovermode: "closest",
      showlegend: tgs.length > 1,
      margin: { t: 8, b: 40, l: 64, r: 12 },
      xaxis: { title: { text: "Retention time (min)" }, anchor: yId(n - 1) },
      uirevision: "eic",
      editrevision: JSON.stringify(shapeXs),
    };
    domains.forEach((dom, row) => {
      l[yKey(row)] = {
        domain: dom,
        anchor: "x",
        rangemode: "tozero",
        nticks: 4,
        exponentformat: "SI",
        title: row === Math.floor((n - 1) / 2) ? { text: display.normEic ? "Normalized intensity" : "Intensity" } : undefined,
      };
    });
    return l as Partial<Layout>;
  }, [samples, windows, ws.offsets, focus?.id, armed, tgs.length, domains, display.normEic, dark, shapeXs]);

  const config = useMemo(() => ({ edits: { shapePosition: armed == null } }), [armed]);

  // ---- peaks: detect on the focus sample, align every other sample to it --------
  const peaksOf = useCallback(
    async (id: string, k: number) =>
      (await api.post<{ peaks: Peak[] }>("/chromatograms/peaks", {
        dataset_id: id,
        targets: tgs.map((t) => ({ mz: t.mz })),
        tolerance: query.tolerance,
        n: k,
      })).peaks,
    [tgs, query.tolerance],
  );

  const detect = useCallback(async () => {
    if (!focus || !tgs.length) return;
    setBusy("detect");
    try {
      const peaks = await peaksOf(focus.id, Math.max(2, nW));
      if (peaks.length < 2) notify("err", `Found ${peaks.length} peak${peaks.length === 1 ? "" : "s"}; drag across a chromatogram to set windows.`);
      if (peaks.length) {
        const off = offsetOf(focus.id);
        setWindows(peaks.map((p) => ({ start: round(p.start_rt - off), end: round(p.end_rt - off) })));
      }
    } catch (e) {
      notify("err", `Peak detection failed: ${e instanceof ApiError ? e.message : String(e)}`);
    } finally {
      setBusy(null);
    }
  }, [focus, tgs, nW, peaksOf, offsetOf, setWindows, notify]);

  const align = useCallback(async () => {
    if (!focus || samples.length < 2) return;
    setBusy("align");
    try {
      const k = Math.max(2, nW);
      const ref = (await peaksOf(focus.id, k)).map((p) => p.apex_rt);
      const refOff = offsetOf(focus.id);
      let moved = 0;
      for (const d of samples) {
        if (d.id === focus.id) continue;
        const shift = alignOffset(ref, (await peaksOf(d.id, k)).map((p) => p.apex_rt));
        if (shift == null) continue;
        setOffset(d.id, round(refOff + shift));
        moved++;
      }
      notify("ok", `Aligned ${moved} sample${moved === 1 ? "" : "s"} to ${focus.name} by peak apex.`);
    } catch (e) {
      notify("err", `Alignment failed: ${e instanceof ApiError ? e.message : String(e)}`);
    } finally {
      setBusy(null);
    }
  }, [focus, samples, nW, peaksOf, offsetOf, setOffset, notify]);

  // The isomer workflow is definitionally two peaks: land on them once.
  const autoRan = useRef(false);
  useEffect(() => {
    if (!autoRan.current && windows.length === 0 && eic.data?.series.some((s) => s.y.some((v) => v > 0))) {
      autoRan.current = true;
      void detect();
    }
  }, [eic.data, windows.length, detect]);

  // ---- gestures ---------------------------------------------------------------------
  const onSelected = (e: unknown) => {
    const range = (e as { range?: Record<string, unknown> } | null)?.range;
    const x = range?.x;
    if (!Array.isArray(x) || x.length !== 2 || armed == null) return;
    const yk = Object.keys(range ?? {}).find((k) => /^y\d*$/.test(k));
    const row = yk ? (yk === "y" ? 0 : Number(yk.slice(1)) - 1) : rowOf(focus?.id ?? "");
    const off = offsetOf(samples[row]?.id ?? "");
    const [a, b] = [Number(x[0]), Number(x[1])].sort((p, q) => p - q);
    if (!(b > a)) return;
    if (armed >= MAX_WINDOWS) return;
    fillArmed({ start: round(a - off), end: round(b - off) });
  };

  const onRelayout = (payload: Record<string, unknown>) => {
    for (const [k, after] of shapeEdits(payload, shapeXs)) {
      const row = Math.floor(k / nW);
      const w = k % nW;
      const d = samples[row];
      if (!d) continue;
      const off = offsetOf(d.id);
      const before = shapeXs[k];
      if (!display.linkWindows && isMove(before, after)) {
        // Per-sample alignment: dragging a band shifts only this sample.
        setOffset(d.id, round(off + (after[0] - before[0])));
      } else {
        setWindow(w, { start: round(after[0] - off), end: round(after[1] - off) });
      }
    }
  };

  const hint =
    armed != null
      ? `Drag across any chromatogram to set ${windowName(armed)}.`
      : display.linkWindows
        ? "Drag a band to move that window for every sample; drag its edges to resize. Drag elsewhere to zoom; double-click resets."
        : "Per-sample alignment: dragging a band shifts only that sample's RT offset. Edges still resize the shared window.";

  const exportReq = { dataset_ids: samples.map((d) => d.id), targets: ws.apiTargets, tolerance: query.tolerance };

  return (
    <Panel
      id="ws-eic"
      title="Extracted-ion chromatograms"
      sub={`${n} sample${n === 1 ? "" : "s"} · one row each · windows follow each sample's RT offset`}
      plotRef={plotRef}
      exportName="chromatograms"
      actions={
        <>
          {eic.loading && <Loader2 size={14} className="spin faint" aria-label="Loading" />}
          <label className="check" title="Off: dragging a band aligns only that sample">
            <input type="checkbox" checked={display.linkWindows} onChange={(e) => setDisplay({ linkWindows: e.target.checked })} />
            Move windows together
          </label>
          <label className="check">
            <input type="checkbox" checked={display.normEic} onChange={(e) => setDisplay({ normEic: e.target.checked })} />
            Normalize
          </label>
          <button className="btn btn-sm" onClick={() => void detect()} disabled={busy != null} title={`Detect peaks on ${focus?.name}`}>
            {busy === "detect" ? <Loader2 size={13} className="spin" aria-hidden /> : <Sparkles size={13} aria-hidden />} Detect peaks
          </button>
          <button
            className="btn btn-sm"
            onClick={() => void align()}
            disabled={busy != null || samples.length < 2}
            title={`Set each sample's RT offset so its peaks line up with ${focus?.name}`}
          >
            {busy === "align" ? <Loader2 size={13} className="spin" aria-hidden /> : <AlignHorizontalJustifyCenter size={13} aria-hidden />} Auto-align RT
          </button>
          <button className="btn btn-ghost btn-sm" onClick={() => void download("chromatograms", "csv", exportReq).catch((e) => notify("err", String(e)))}>
            <Download size={13} aria-hidden /> CSV
          </button>
        </>
      }
    >
      {eic.error && <Banner kind="err" title="Could not load chromatograms">{eic.error.message}</Banner>}
      <div className="ws-plot-wrap" style={{ height: Math.max(280, 70 + n * ROW_PX) }}>
      <Plot
        className="plot-fill plot-ws-eic"
        dark={dark}
        data={data}
        layout={layout}
        config={config}
        onSelected={onSelected}
        onRelayout={onRelayout}
        onPlotClick={({ x, yaxis }) => {
          const row = yaxis === "y" ? 0 : Number(yaxis.slice(1)) - 1;
          const d = samples[row];
          if (!d) return;
          setActiveSample(d.id);
          // Place the RT cursor (in aligned time) and show the spectra / maps around it.
          setDisplay({ cursor: round(x - offsetOf(d.id)), specSource: "cursor" });
        }}
        plotRef={plotRef}
        ariaLabel={`Extracted-ion chromatograms for ${n} samples and ${tgs.length} targets, ${nW} RT windows`}
      />
      </div>
      <div className="plot-hint">
        <MousePointerSquareDashed size={14} aria-hidden />
        {hint} Click a trace to focus its sample and place the RT cursor (spectra and maps follow it).
      </div>
    </Panel>
  );
}
