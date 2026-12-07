import type { Annotations, Data, Layout, Shape } from "plotly.js";
import { Download, Loader2, MousePointerClick, ZoomOut } from "lucide-react";
import { useMemo, useRef } from "react";

import { api, saveBlob, type Spectra } from "../../api/client";
import { Plot } from "../../components/Plot";
import { Banner, Empty, Segmented } from "../../components/ui";
import { fmtMz } from "../../lib/format";
import { seriesColor } from "../../lib/palette";
import { cssVar } from "../../lib/theme";
import { useFetch } from "../../lib/useFetch";
import { axisRange, stackedDomains, yId, yKey } from "../../lib/workspace";
import { useStore } from "../../store";
import { Panel } from "./Panel";
import { PickChip, SliceSource, useSlices } from "./slices";
import type { Workspace } from "./useWorkspace";

/** Vertical sticks as one trace: x = [m, m, null, ...]. */
function sticks(mz: number[], y: number[], raw: number[]) {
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

/** Finer bins when zoomed in, so isotope peaks separate; coarse for the whole range. */
const binFor = (view: [number, number] | null) => {
  const span = view ? view[1] - view[0] : Infinity;
  return span <= 30 ? 0.001 : span <= 200 ? 0.005 : 0.01;
};

export function SpectrumPanel({ ws, dark }: { ws: Workspace; dark: boolean }) {
  const { focus, tgs, slotOf, labelOf } = ws;
  const d = useStore((s) => s.display);
  const query = useStore((s) => s.query);
  const { setDisplay, setPicked } = useStore.getState();
  const plotRef = useRef<HTMLDivElement | null>(null);
  const slices = useSlices(ws);

  const useRange = d.specUseRange && query.mobility_range != null;
  const req = focus && slices.ranges.length
    ? {
        dataset_id: focus.id,
        rt_ranges: slices.ranges,
        mz_range: d.mzView,
        mobility_range: useRange ? query.mobility_range : null,
        bin_width: binFor(d.mzView),
        max_points: 3000,
      }
    : null;
  const res = useFetch<Spectra>(req && JSON.stringify(req), (signal) => api.post("/signals/spectrum", req, signal), 200);

  const spectra = res.data?.spectra ?? [];
  const mirror = spectra.length === 2 && d.specLayout === "mirror";
  const rows = mirror ? 1 : Math.max(1, spectra.length);

  const { data, layout } = useMemo(() => {
    const ink = cssVar("--text-muted");
    const inkB = dark ? "#8796ad" : "#64748b";
    const text = cssVar("--text");
    const data: Data[] = spectra.map((s, i) => {
      const top = Math.max(...s.intensity, 0) || 1;
      const sign = mirror && i === 1 ? -1 : 1;
      const y = s.intensity.map((v) => sign * (d.specRelative ? (100 * v) / top : v));
      return {
        type: "scatter",
        mode: "lines",
        ...sticks(s.mz, y, s.intensity),
        xaxis: "x",
        yaxis: mirror ? "y" : yId(i),
        name: slices.names[i] ?? `slice ${i + 1}`,
        line: { color: i === 0 ? ink : inkB, width: 1.1 },
        connectgaps: false,
        hovertemplate: `${slices.names[i]}<br>m/z %{x:.4f}<br>intensity %{customdata:.3~s}<extra></extra>`,
      } as Data;
    });

    // Targets, as thin coloured rules with their label: where the fragments you follow are.
    const view = d.mzView;
    const shown = tgs.filter((t) => !view || (t.mz >= view[0] && t.mz <= view[1]));
    const shapes: Partial<Shape>[] = shown.map((t) => ({
      type: "line", xref: "x", yref: "paper", x0: t.mz, x1: t.mz, y0: 0, y1: 1, layer: "below",
      line: { color: seriesColor(slotOf(t.mz), dark) ?? ink, width: 1.2, dash: "dot" },
    }));
    const annotations: Partial<Annotations>[] = shown.length <= 8
      ? shown.map((t) => ({
          x: t.mz, xref: "x", y: 1, yref: "paper", yanchor: "bottom", showarrow: false,
          text: labelOf(t.mz), font: { size: 10, color: text },
        }))
      : [];
    if (mirror) {
      spectra.forEach((s, i) =>
        annotations.push({
          xref: "paper", yref: "paper", x: 0.005, y: i === 0 ? 0.98 : 0.02, xanchor: "left", yanchor: i === 0 ? "top" : "bottom",
          showarrow: false, align: "left", font: { size: 11, color: text },
          text: `${i === 0 ? "▲" : "▼"} ${slices.names[i]} · ${s.rt_start.toFixed(2)}–${s.rt_end.toFixed(2)} min · ${s.n_frames} frames`,
        }),
      );
    }
    const ytitle = d.specRelative ? "Relative intensity (%)" : "Intensity";
    const l: Record<string, unknown> = {
      shapes, annotations, hovermode: "closest", showlegend: false,
      margin: { t: 22, b: 40, l: 64, r: 12 },
      xaxis: {
        title: { text: "m/z" }, anchor: mirror ? "y" : yId(rows - 1),
        ...(view ? { range: view, autorange: false } : { autorange: true }),
      },
      uirevision: `${focus?.id}|${slices.ranges.length}`,
    };
    if (mirror) {
      const top = d.specRelative ? 110 : Math.max(...spectra.flatMap((s) => s.intensity), 1) * 1.1;
      l.yaxis = { title: { text: ytitle }, range: [-top, top], zeroline: true, tickformat: d.specRelative ? "~s" : "~s",
                  // Both halves read as positive.
                  tickvals: d.specRelative ? [-100, -50, 0, 50, 100] : undefined,
                  ticktext: d.specRelative ? ["100", "50", "0", "50", "100"] : undefined };
    } else {
      stackedDomains(rows, 0.08).forEach((dom, i) => {
        l[yKey(i)] = { domain: dom, anchor: "x", rangemode: "tozero", nticks: 4, exponentformat: "SI",
                       title: i === Math.floor((rows - 1) / 2) ? { text: ytitle } : undefined };
        if (spectra[i]) {
          (l.annotations as Partial<Annotations>[]).push({
            xref: "paper", yref: `${yId(i)} domain` as never, x: 0.005, y: 1, xanchor: "left", yanchor: "top",
            showarrow: false, font: { size: 11, color: text },
            text: `${slices.names[i]} · ${spectra[i].rt_start.toFixed(2)}–${spectra[i].rt_end.toFixed(2)} min`,
          });
        }
      });
    }
    return { data, layout: l as Partial<Layout> };
  }, [spectra, mirror, rows, d.specRelative, d.mzView, dark, tgs, slices.names.join("|"), focus?.id]);

  const exportCsv = () => {
    const lines = ["slice,rt_start,rt_end,mz,intensity"];
    spectra.forEach((s, i) => s.mz.forEach((m, j) => lines.push(`${slices.names[i]},${s.rt_start},${s.rt_end},${m},${s.intensity[j]}`)));
    saveBlob(new Blob([lines.join("\n")], { type: "text/csv" }), `spectrum_${focus?.name ?? ""}.csv`);
  };

  return (
    <Panel
      id="ws-spec"
      title="Mass spectra"
      sub={
        <>
          {focus?.name} · MS1 summed over each RT slice{mirror ? " · W1 up, W2 mirrored down" : ""}
          {useRange && " · 1/K0 range only"} · dotted rules = targets
        </>
      }
      plotRef={plotRef}
      exportName={`spectrum_${focus?.name ?? ""}`}
      actions={
        <>
          {res.loading && <Loader2 size={14} className="spin faint" aria-label="Loading" />}
          <PickChip from="spectrum" />
          <SliceSource />
          {spectra.length === 2 && (
            <Segmented label="Spectrum layout" value={d.specLayout} onChange={(v) => setDisplay({ specLayout: v })}
                       options={[{ value: "mirror", label: "Mirror" }, { value: "stacked", label: "Stacked" }]} />
          )}
          <label className="check">
            <input type="checkbox" checked={d.specRelative} onChange={(e) => setDisplay({ specRelative: e.target.checked })} />
            Relative
          </label>
          <label className="check" title={query.mobility_range ? "Only points inside the 1/K0 range set for the statistics" : "Set a 1/K0 range on the mobilograms first"}>
            <input type="checkbox" disabled={!query.mobility_range} checked={useRange} onChange={(e) => setDisplay({ specUseRange: e.target.checked })} />
            1/K0 range only
          </label>
          {d.mzView && (
            <button className="btn btn-ghost btn-sm" onClick={() => setDisplay({ mzView: null })} title="Show the whole m/z range">
              <ZoomOut size={13} aria-hidden /> Full m/z
            </button>
          )}
          <button className="btn btn-ghost btn-sm" disabled={!spectra.length} onClick={exportCsv}>
            <Download size={13} aria-hidden /> CSV
          </button>
        </>
      }
    >
      {res.error && <Banner kind="err" title="Could not load the spectrum">{res.error.message}</Banner>}
      {!slices.ranges.length ? (
        <Empty icon={<MousePointerClick size={28} aria-hidden />} title="Nothing to show yet">
          Set RT windows, or click a chromatogram to place the RT cursor.
        </Empty>
      ) : (
        <>
          <div className="ws-plot-wrap" style={{ height: mirror ? 360 : Math.max(260, 60 + rows * 150) }}>
            <Plot
              className="plot-fill"
              dark={dark}
              data={data}
              layout={layout}
              plotRef={plotRef}
              onRelayout={(p) => {
                const r = axisRange(p, "x");
                if (r !== undefined) setDisplay({ mzView: r && [Math.round(r[0] * 1e4) / 1e4, Math.round(r[1] * 1e4) / 1e4] });
              }}
              onClick={(e) => {
                const x = e.points?.[0]?.x;
                if (typeof x === "number") setPicked({ mz: x, from: "spectrum" });
              }}
              ariaLabel={`MS1 spectra of ${focus?.name} for ${slices.names.join(", ")}`}
            />
          </div>
          <div className="plot-hint">
            <MousePointerClick size={14} aria-hidden />
            Drag to zoom in m/z (finer bins are fetched); double-click for the full range. Click a peak to add it as a target.
            {res.data && ` Showing ${spectra.map((s) => s.mz.length).join(" / ")} peaks${d.mzView ? ` in ${fmtMz(d.mzView[0])}–${fmtMz(d.mzView[1])}` : ""}.`}
          </div>
        </>
      )}
    </Panel>
  );
}
