import Plotly from "plotly.js-cartesian-dist-min";
import type { Config, Data, Layout, PlotlyHTMLElement } from "plotly.js";
import { type MutableRefObject, useEffect, useRef } from "react";

import { cssVar } from "../lib/theme";

interface Props {
  data: Data[];
  layout?: Partial<Layout>;
  config?: Partial<Config>;
  className?: string;
  /** Changes when the theme does, so chrome colours are re-read. */
  dark: boolean;
  ariaLabel: string;
  onSelected?: (event: unknown) => void;
  onRelayout?: (payload: Record<string, unknown>) => void;
  /**
   * A click anywhere inside a subplot (not only on a data point, and also over
   * editable shapes, which swallow Plotly's own click), in data coordinates.
   */
  onPlotClick?: (p: { x: number; y: number; xaxis: string; yaxis: string }) => void;
  onClick?: (event: { points?: { customdata?: unknown; curveNumber: number; pointNumber: number; x?: unknown; y?: unknown }[] }) => void;
  /** Receives the plot element, e.g. for image export. */
  plotRef?: MutableRefObject<HTMLDivElement | null>;
}

/** Plotly chrome built from the design tokens: recessive grid and axes, text in text ink. */
export function baseLayout(): Partial<Layout> {
  const text = cssVar("--text");
  const muted = cssVar("--text-muted");
  const grid = cssVar("--grid");
  const axis = cssVar("--axis");
  const axisStyle = {
    gridcolor: grid,
    linecolor: axis,
    zerolinecolor: axis,
    tickcolor: axis,
    tickfont: { color: muted, size: 11 },
    title: { font: { color: muted, size: 12 } },
    showline: true,
    ticks: "outside" as const,
    ticklen: 4,
  };
  return {
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(0,0,0,0)",
    font: { family: cssVar("--font"), color: text, size: 12 },
    margin: { l: 64, r: 16, t: 12, b: 44 },
    xaxis: { ...axisStyle },
    yaxis: { ...axisStyle, exponentformat: "SI" },
    legend: { orientation: "h", x: 0, y: 1.02, yanchor: "bottom", font: { color: text, size: 12 } },
    hoverlabel: {
      bgcolor: cssVar("--surface"),
      bordercolor: cssVar("--border-strong"),
      font: { color: text, family: cssVar("--font"), size: 12 },
    },
  };
}

function merge(base: Partial<Layout>, over: Partial<Layout> = {}): Partial<Layout> {
  const out: Record<string, unknown> = { ...base };
  for (const [k, v] of Object.entries(over)) {
    // Extra subplot axes (yaxis2, xaxis3, ...) get the same chrome as the first.
    const axis = /^([xy])axis\d+$/.exec(k);
    const b = (base as Record<string, unknown>)[axis ? `${axis[1]}axis` : k];
    out[k] = b && v && typeof b === "object" && typeof v === "object" && !Array.isArray(v) ? { ...b, ...v } : v;
  }
  return out as Partial<Layout>;
}

export function Plot({ data, layout, config, className, dark, ariaLabel, onSelected, onRelayout, onClick, onPlotClick, plotRef }: Props) {
  const ref = useRef<HTMLDivElement | null>(null);
  const handlers = useRef({ onSelected, onRelayout, onClick, onPlotClick });
  handlers.current = { onSelected, onRelayout, onClick, onPlotClick };

  // Clicks resolved from pixels: mousedown inside the plot, mouseup within a few
  // pixels of it (Plotly's drag layers may take the mouseup, so listen on window).
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    let down: [number, number] | null = null;
    const onDown = (e: MouseEvent) => {
      down = e.button === 0 ? [e.clientX, e.clientY] : null;
    };
    const onUp = (e: MouseEvent) => {
      const start = down;
      down = null;
      const cb = handlers.current.onPlotClick;
      if (!cb || !start || Math.hypot(e.clientX - start[0], e.clientY - start[1]) > 4) return;
      const hit = subplotAt(el, e.clientX, e.clientY);
      if (hit) cb(hit);
    };
    el.addEventListener("mousedown", onDown, true);
    window.addEventListener("mouseup", onUp, true);
    return () => {
      el.removeEventListener("mousedown", onDown, true);
      window.removeEventListener("mouseup", onUp, true);
    };
  }, []);

  const attached = useRef(false);
  // The last Plotly.react: purging while it is still drawing breaks Plotly's own continuation.
  const drawing = useRef<Promise<unknown>>(Promise.resolve());

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const draw = Plotly.react(el, data, merge(baseLayout(), layout), {
      displaylogo: false,
      responsive: true,
      modeBarButtonsToRemove: ["lasso2d", "toImage"],
      ...config,
    }).then((gd: PlotlyHTMLElement) => {
      // Plotly adds .on() to the element on first plot; attach once, through a
      // ref so handlers always see the latest props.
      if (attached.current) return;
      attached.current = true;
      gd.on("plotly_selected", (e) => handlers.current.onSelected?.(e));
      gd.on("plotly_relayout", (e) => handlers.current.onRelayout?.(e as unknown as Record<string, unknown>));
      gd.on("plotly_click", (e) => handlers.current.onClick?.(e as never));
    });
    drawing.current = draw.catch(() => {});
    // `dark` is a dependency so chrome colours are re-read from the CSS tokens.
  }, [data, layout, config, dark]);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      // A plot in a hidden tab (display: none) cannot be resized; it is when shown again.
      if ((el as unknown as { _fullLayout?: unknown })._fullLayout && el.offsetParent !== null)
        void Promise.resolve(Plotly.Plots.resize(el)).catch(() => {});
    });
    ro.observe(el);
    return () => {
      ro.disconnect();
      // Purge once the last draw has finished (a pane hidden right after it opens).
      // Purging also drops the event listeners, so the next plot re-attaches them.
      void drawing.current.then(() => {
        Plotly.purge(el);
        attached.current = false;
      });
    };
  }, []);

  return (
    <div
      ref={(el) => {
        ref.current = el;
        if (plotRef) plotRef.current = el;
      }}
      className={`plot ${className ?? ""}`}
      role="img"
      aria-label={ariaLabel}
    />
  );
}

/**
 * Save what a plot shows as PNG (2x) or SVG, on the panel's own background so
 * light-on-dark text stays readable outside the app.
 */
export async function savePlotImage(el: HTMLElement | null, name: string, format: "png" | "svg"): Promise<void> {
  if (!el || !(el as unknown as { _fullLayout?: unknown })._fullLayout) return;
  const { saveBlob } = await import("../api/client");
  const gd = el as unknown as { data: Data[]; layout: Partial<Layout> };
  const bg = cssVar("--surface") || "#ffffff";
  const url = await Plotly.toImage(
    { data: gd.data, layout: { ...gd.layout, paper_bgcolor: bg, plot_bgcolor: bg } } as never,
    { format, width: el.clientWidth, height: el.clientHeight, scale: format === "png" ? 2 : 1 } as never,
  );
  const blob = await (await fetch(url)).blob();
  saveBlob(blob, `${name}.${format}`);
}

interface AxisLike {
  _offset: number;
  _length: number;
  p2d: (px: number) => unknown;
}

/** The subplot under a client point, and the point in its data coordinates. */
function subplotAt(el: HTMLElement, cx: number, cy: number) {
  const fl = (el as unknown as { _fullLayout?: Record<string, unknown> & { _subplots?: { cartesian?: string[] } } })._fullLayout;
  if (!fl) return null;
  const r = el.getBoundingClientRect();
  const px = cx - r.left;
  const py = cy - r.top;
  for (const sp of fl._subplots?.cartesian ?? []) {
    const m = /^(x\d*)(y\d*)$/.exec(sp);
    if (!m) continue;
    const xa = fl[m[1].replace("x", "xaxis")] as AxisLike | undefined;
    const ya = fl[m[2].replace("y", "yaxis")] as AxisLike | undefined;
    if (!xa || !ya) continue;
    const dx = px - xa._offset;
    const dy = py - ya._offset;
    if (dx < 0 || dx > xa._length || dy < 0 || dy > ya._length) continue;
    const x = Number(xa.p2d(dx));
    const y = Number(ya.p2d(dy));
    if (Number.isFinite(x) && Number.isFinite(y)) return { x, y, xaxis: m[1], yaxis: m[2] };
  }
  return null;
}
