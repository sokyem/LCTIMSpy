import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { useMemo, useState } from "react";

import { api } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner } from "../components/ui";
import type { Peak } from "../doc/types";
import { seriesColor } from "../lib/palette";
import { cssVar, useDarkMode } from "../lib/theme";
import { useFetch } from "../lib/useFetch";
import { stackedDomains, yId, yKey } from "../lib/workspace";
import { isomerName, SelectReplicate, SelectTarget, useFocus } from "./common";

interface Spectrum {
  rt_start: number;
  rt_end: number;
  n_frames: number;
  mz: number[];
  intensity: number[];
}

/** Vertical sticks as one trace: x = [m, m, null, ...]. */
export function sticks(mz: number[], y: number[], raw: number[]) {
  const x: (number | null)[] = [];
  const yy: (number | null)[] = [];
  const cd: (number | null)[] = [];
  mz.forEach((m, i) => {
    x.push(m, m, null);
    yy.push(0, y[i], null);
    cd.push(raw[i], raw[i], null);
  });
  return { x, y: yy, customdata: cd };
}

/**
 * The MS1 spectrum summed inside each isomer's peak (RT bounds, and its 1/K0 box
 * when "in box" is on) in the selected replicate, around the isotope envelope.
 * Two isomers are mirrored; dotted rules mark the transitions.
 */
export function SpectrumPane() {
  const { project, shown, replicate, peaks } = useFocus();
  const dark = useDarkMode();
  const [inBox, setInBox] = useState(true);
  const [relative, setRelative] = useState(true);

  const pre = shown?.precursor ?? null;
  const shownPeaks = useMemo(() => peaks.slice(0, 4), [peaks]);
  const mzRange = useMemo<[number, number] | null>(() => {
    if (!pre) return null;
    const ms1 = pre.transitions.filter((t) => t.level === "ms1").map((t) => t.mz);
    const lo = Math.min(pre.mz, ...ms1);
    const hi = Math.max(pre.mz, ...ms1);
    return [lo - 1.2 / pre.charge, hi + 1.2 / pre.charge];
  }, [pre]);
  const dsId = replicate?.dataset_id ?? null;
  const req = dsId && mzRange && shownPeaks.length
    ? shownPeaks.map((k) => ({
        dataset_id: dsId, rt_ranges: [{ start: k.rt_start, end: k.rt_end }], mz_range: mzRange,
        mobility_range: inBox && k.im_start != null && k.im_end != null ? [k.im_start, k.im_end] : null,
        bin_width: 0.001, max_points: 4000,
      }))
    : null;
  const res = useFetch<Spectrum[]>(
    req && JSON.stringify(req),
    async (signal) => Promise.all(req!.map(async (r) => (await api.post<{ spectra: Spectrum[] }>("/signals/spectrum", r, signal)).spectra[0])),
    150,
  );
  const spectra = res.data && res.data.length === shownPeaks.length ? res.data : [];

  const figure = useMemo(() => {
    if (!shown || !pre || !spectra.length) return null;
    const mirror = spectra.length === 2;
    const rows = mirror ? 1 : spectra.length;
    const inks = [cssVar("--text-muted"), dark ? "#8796ad" : "#64748b"];
    const text = cssVar("--text");
    const name = (k: Peak) => isomerName(shown.group, k.molecule_id);
    const data: Data[] = spectra.map((s, i) => {
      const top = Math.max(...s.intensity, 0) || 1;
      const sign = mirror && i === 1 ? -1 : 1;
      return {
        type: "scatter", mode: "lines", ...sticks(s.mz, s.intensity.map((v) => sign * (relative ? (100 * v) / top : v)), s.intensity),
        yaxis: mirror ? "y" : yId(i), name: name(shownPeaks[i]), line: { color: inks[i % 2], width: 1.1 },
        hovertemplate: `${name(shownPeaks[i])}<br>m/z %{x:.4f}<br>intensity %{customdata:.3~s}<extra></extra>`,
      } as Data;
    });
    const ms1 = pre.transitions.filter((t) => t.level === "ms1");
    const shapes: Partial<Shape>[] = ms1.map((t) => ({
      type: "line", xref: "x", yref: "paper", x0: t.mz, x1: t.mz, y0: 0, y1: 1, layer: "below",
      line: { color: seriesColor(t.slot, dark) ?? inks[0], width: 1.2, dash: "dot" },
    }));
    const annotations: Partial<Annotations>[] = ms1.map((t) => ({
      x: t.mz, xref: "x", y: 1, yref: "paper", yanchor: "bottom", showarrow: false, text: t.label, font: { size: 10, color: text },
    }));
    const label = (i: number) => {
      const k = shownPeaks[i];
      const box = inBox && k.im_start != null ? ` · 1/K0 ${k.im_start.toFixed(3)}–${k.im_end!.toFixed(3)}` : "";
      return `${name(k)} · ${k.rt_start.toFixed(2)}–${k.rt_end.toFixed(2)} min${box} · ${spectra[i].n_frames} frames`;
    };
    const ytitle = relative ? "Relative intensity (%)" : "Intensity";
    const l: Record<string, unknown> = {
      shapes, annotations, hovermode: "closest", showlegend: false,
      margin: { t: 22, b: 40, l: 60, r: 10 },
      xaxis: { title: { text: "m/z" }, anchor: mirror ? "y" : yId(rows - 1) },
    };
    if (mirror) {
      const top = relative ? 110 : Math.max(...spectra.flatMap((s) => s.intensity), 1) * 1.1;
      l.yaxis = { title: { text: ytitle }, range: [-top, top], fixedrange: true,
                  tickvals: relative ? [-100, -50, 0, 50, 100] : undefined, ticktext: relative ? ["100", "50", "0", "50", "100"] : undefined };
      [0, 1].forEach((i) => annotations.push({
        xref: "paper", yref: "paper", x: 0.005, y: i === 0 ? 0.98 : 0.02, xanchor: "left", yanchor: i === 0 ? "top" : "bottom",
        showarrow: false, align: "left", font: { size: 11, color: text }, text: `${i === 0 ? "▲" : "▼"} ${label(i)}`,
      }));
    } else {
      stackedDomains(rows, 0.08).forEach((dom, i) => {
        l[yKey(i)] = { domain: dom, anchor: "x", rangemode: "tozero", nticks: 4, exponentformat: "SI", fixedrange: true,
                       title: i === Math.floor((rows - 1) / 2) ? { text: ytitle } : undefined };
        annotations.push({ xref: "paper", yref: `${yId(i)} domain` as never, x: 0.005, y: 1, xanchor: "left", yanchor: "top",
                           showarrow: false, font: { size: 11, color: text }, text: label(i) });
      });
    }
    return { data, layout: l as Partial<Layout> };
  }, [shown, pre, spectra, shownPeaks, relative, inBox, dark]);

  if (!project || !shown) return <SelectTarget what="its spectrum" />;

  return (
    <div className="pane">
      <div className="pane-bar">
        <strong className="pane-title">{replicate?.name ?? "–"} · MS1 in each peak</strong>
        {res.loading && <span className="faint">Loading…</span>}
        <span className="pane-spacer" />
        <label className="check" title="Only the points inside each isomer's 1/K0 box">
          <input type="checkbox" checked={inBox} onChange={(e) => setInBox(e.target.checked)} /> In 1/K0 box
        </label>
        <label className="check"><input type="checkbox" checked={relative} onChange={(e) => setRelative(e.target.checked)} /> Relative</label>
      </div>
      <div className="pane-scroll">
        {!replicate && <SelectReplicate what="its spectrum" />}
        {res.error && <Banner kind="err" title="Could not load the spectrum">{res.error.message}</Banner>}
        {replicate && !shownPeaks.length && <p className="faint pad">No peaks in {replicate.name} yet.</p>}
        {figure && (
          <Plot className="plot-fill plot-spectrum" data={figure.data} layout={figure.layout} dark={dark}
                ariaLabel={`MS1 spectra inside each isomer's peak in ${replicate?.name}`} />
        )}
      </div>
    </div>
  );
}
