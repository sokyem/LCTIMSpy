import { ImageDown, Maximize2, Minimize2 } from "lucide-react";
import { type MutableRefObject, type ReactNode, useEffect, useState } from "react";

import { savePlotImage } from "../../components/Plot";
import { useStore } from "../../store";

/**
 * A workspace card: title, actions, and for plots a maximize toggle and image
 * export. Maximized, the card covers the main pane (Esc restores) and the plot
 * re-fits through its ResizeObserver.
 */
export function Panel({
  id,
  title,
  sub,
  actions,
  plotRef,
  exportName,
  children,
  className = "",
}: {
  id: string;
  title: string;
  sub?: ReactNode;
  actions?: ReactNode;
  plotRef?: MutableRefObject<HTMLDivElement | null>;
  exportName?: string;
  children: ReactNode;
  className?: string;
}) {
  const [max, setMax] = useState(false);
  const notify = useStore((s) => s.notify);

  useEffect(() => {
    if (!max) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setMax(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [max]);

  const save = (format: "png" | "svg") =>
    savePlotImage(plotRef?.current ?? null, exportName ?? id, format).catch((e) => notify("err", `Could not save the image: ${e}`));

  return (
    <section className={`card ws-panel ${max ? "ws-panel-max" : ""} ${className}`} aria-labelledby={`${id}-h`}>
      <div className="card-head ws-panel-head">
        <div className="stack" style={{ gap: 0, minWidth: 0 }}>
          <h2 id={`${id}-h`}>{title}</h2>
          {sub && <span className="faint ws-sub">{sub}</span>}
        </div>
        <div className="row" style={{ gap: 6 }}>
          {actions}
          {plotRef && (
            <>
              <span className="ws-tools" role="group" aria-label={`Save ${title}`}>
                <button className="btn btn-ghost btn-sm" onClick={() => void save("png")} title="Save as PNG (2x resolution)">
                  <ImageDown size={14} aria-hidden /> PNG
                </button>
                <button className="btn btn-ghost btn-sm" onClick={() => void save("svg")} title="Save as SVG (vector, for figures)">
                  SVG
                </button>
              </span>
              <button
                className="btn btn-ghost btn-icon btn-sm"
                onClick={() => setMax(!max)}
                aria-pressed={max}
                aria-label={max ? `Restore ${title}` : `Maximize ${title}`}
                title={max ? "Restore (Esc)" : "Maximize"}
              >
                {max ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
              </button>
            </>
          )}
        </div>
      </div>
      <div className="card-body ws-panel-body">{children}</div>
    </section>
  );
}
