import type { ReactNode } from "react";

import { type FigureModel, LABEL_SIZE, type LabelText } from "./msms";

/** A label's text: ion and number, loss, and charge as a superscript. */
function Label({ t, x, y }: { t: LabelText; x: number; y: number }) {
  return (
    <text x={x} y={y} fontSize={LABEL_SIZE} fill={t.color} textAnchor="middle">
      {t.base}
      {t.loss}
      {t.sup && <tspan fontSize={LABEL_SIZE * 0.72} dy={-4}>{t.sup}</tspan>}
    </text>
  );
}

/**
 * The annotated MS/MS figure (see figures/msms.ts for the layout): sequence with
 * its fragment ladder, spectrum with collision-free labels, optional mirror
 * below, and the fragment mass errors. Plain SVG with literal colours and a
 * standard font, so the same markup exports to SVG and PDF.
 */
export function AnnotatedSpectrum({ model, children }: { model: FigureModel; children?: ReactNode }) {
  const { theme: th, plot: P } = model;
  const axisFont = 10;
  return (
    <svg xmlns="http://www.w3.org/2000/svg" width={model.width} height={model.height} viewBox={`0 0 ${model.width} ${model.height}`}
         fontFamily={th.font} role="img" aria-label={`Annotated MS/MS spectrum of ${model.title ?? "the target"}`}>
      <rect x={0} y={0} width={model.width} height={model.height} fill={th.bg} />
      {model.title && (
        <g>
          <text x={P.left} y={20} fontSize={14} fontWeight="bold" fill={th.text}>{model.title}</text>
          <text x={P.left} y={35} fontSize={10} fill={th.muted}>{model.subtitle}</text>
        </g>
      )}

      {model.ladder && (
        <g className="ladder">
          {model.ladder.letters.map((l, i) => (
            <g key={i}>
              {l.modified && (
                <rect x={l.x - model.ladder!.cell / 2 + 2} y={model.ladder!.y - 10} width={model.ladder!.cell - 4} height={18} rx={3}
                      fill="none" stroke={th.muted} strokeWidth={0.8}>
                  <title>{l.mods.join(", ")}</title>
                </rect>
              )}
              <text x={l.x} y={model.ladder!.y + 5} fontSize={15} fontWeight="bold" fill={th.text} textAnchor="middle">{l.aa}</text>
            </g>
          ))}
          {model.ladder.marks.map((m) => {
            const yy = model.ladder!.y;
            return m.side === "y" ? (
              <g key={`y${m.site}`}>
                <path d={`M${m.x},${yy + 2} V${yy - 12} H${m.x + 6}`} fill="none" stroke={m.color} strokeWidth={1.4} />
                <text x={m.x + 2} y={yy - 15} fontSize={8} fill={m.color}>{m.ordinal}</text>
              </g>
            ) : (
              <g key={`b${m.site}`}>
                <path d={`M${m.x},${yy - 2} V${yy + 12} H${m.x - 6}`} fill="none" stroke={m.color} strokeWidth={1.4} />
                <text x={m.x - 2} y={yy + 21} fontSize={8} fill={m.color} textAnchor="end">{m.ordinal}</text>
              </g>
            );
          })}
        </g>
      )}

      <g className="legend" fontSize={10}>
        {model.legend.map((l) => (
          <g key={l.name}>
            <rect x={l.x} y={P.top - 19} width={10} height={10} rx={2} fill={l.color} />
            <text x={l.x + 14} y={P.top - 10} fill={th.muted}>{l.name}</text>
          </g>
        ))}
        <text x={P.right} y={P.top - 10} fill={th.muted} textAnchor="end">{model.stats}</text>
      </g>

      {/* axes and grid */}
      <g className="axes" fontSize={axisFont} fill={th.muted}>
        {model.yTicks.map((t, i) => (
          <g key={i}>
            <line x1={P.left} x2={P.right} y1={t.pos} y2={t.pos} stroke={th.grid} strokeWidth={t.text === "0" ? 0 : 0.6} />
            <text x={P.left - 6} y={t.pos + 3.5} textAnchor="end">{t.text}</text>
          </g>
        ))}
        <text transform={`translate(${P.left - 40},${(P.top + P.bottom) / 2}) rotate(-90)`} textAnchor="middle">Relative intensity (%)</text>
        <line x1={P.left} x2={P.right} y1={P.baseline} y2={P.baseline} stroke={th.muted} strokeWidth={1} />
        <line x1={P.left} x2={P.left} y1={P.top} y2={P.bottom} stroke={th.muted} strokeWidth={1} />
      </g>

      <g className="sticks">
        {model.sticks.map((s, i) => (
          <line key={i} x1={s.x} x2={s.x} y1={s.y0} y2={s.y1} stroke={s.color} strokeWidth={s.width} strokeOpacity={s.opacity}>
            <title>{s.title}</title>
          </line>
        ))}
      </g>

      <g className="labels">
        {model.labels.map((l) => {
          const cx = (l.box.x0 + l.box.x1) / 2;
          const above = l.box.y1 <= l.tipY;
          const ty = above ? l.box.y1 - 2 : l.box.y0 + 8.5;
          return (
            <g key={l.key}>
              {l.leader && (
                <line x1={l.tipX} y1={l.tipY + (above ? -1 : 1)} x2={cx} y2={above ? l.box.y1 : l.box.y0}
                      stroke={th.faint} strokeWidth={0.6} />
              )}
              <Label t={l.text} x={cx} y={ty} />
            </g>
          );
        })}
      </g>

      {model.captions.map((c, i) => (
        <text key={i} x={c.x} y={c.y} fontSize={9.5} fill={th.muted}>{c.text}</text>
      ))}

      {model.ppm && (
        <g className="ppm" fontSize={axisFont} fill={th.muted}>
          {model.ppm.ticks.map((t, i) => (
            <g key={i}>
              <line x1={P.left} x2={P.right} y1={t.pos} y2={t.pos} stroke={t.text === "0" ? th.faint : th.grid} strokeWidth={0.6}
                    strokeDasharray={t.text === "0" ? "3 2" : undefined} />
              <text x={P.left - 6} y={t.pos + 3.5} textAnchor="end">{t.text}</text>
            </g>
          ))}
          <text transform={`translate(${P.left - 40},${(model.ppm.top + model.ppm.bottom) / 2}) rotate(-90)`} textAnchor="middle">ppm</text>
          <line x1={P.left} x2={P.left} y1={model.ppm.top} y2={model.ppm.bottom} stroke={th.muted} strokeWidth={1} />
          {model.ppm.points.map((p, i) => (
            <circle key={i} cx={p.x} cy={p.y} r={2.6} fill={p.color}><title>{p.title}</title></circle>
          ))}
        </g>
      )}

      <g className="xaxis" fontSize={axisFont} fill={th.muted}>
        {(() => {
          const y0 = model.ppm ? model.ppm.bottom : P.bottom;
          return (
            <>
              <line x1={P.left} x2={P.right} y1={y0} y2={y0} stroke={th.muted} strokeWidth={1} />
              {model.xTicks.map((t, i) => (
                <g key={i}>
                  <line x1={t.pos} x2={t.pos} y1={y0} y2={y0 + 4} stroke={th.muted} strokeWidth={1} />
                  <text x={t.pos} y={y0 + 15} textAnchor="middle">{t.text}</text>
                </g>
              ))}
              <text x={(P.left + P.right) / 2} y={y0 + 29} textAnchor="middle" fontStyle="italic">m/z</text>
            </>
          );
        })()}
      </g>
      {children}
    </svg>
  );
}
