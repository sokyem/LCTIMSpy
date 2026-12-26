// Where is the isomerized residue? The localisation (DDA-PASEF fragment changes along a
// database-free ladder) and its CID-TIMS confirmation, for one discovery candidate.

import type { Data, Layout, Shape } from "plotly.js";
import { Download, FileDown, Link2, Loader2 } from "lucide-react";
import { useMemo, useState } from "react";
import { renderToStaticMarkup } from "react-dom/server";

import { api, ApiError, type CandidateDetail, type CidTims, type Job, type Localization, saveBlob } from "../api/client";
import { Plot } from "../components/Plot";
import { Banner } from "../components/ui";
import { AnnotatedSpectrum } from "../figures/AnnotatedSpectrum";
import { savePdf, saveSvg } from "../figures/exportFigure";
import { buildFigure, DEFAULT_OPTIONS, figureTheme } from "../figures/msms";
import { fmtMz } from "../lib/format";
import { bracketSpan, CID_BADGE, CONFIDENCE_BADGE, localizationCsv, ratioPoints, residueTicks, siteSegments } from "../lib/localization";
import { useNodeSize } from "../lib/useElementSize";
import { useStore } from "../store";

const EXPORT_WIDTH = 720;

export function LocalizationSection({ d, dark, runId, col }: { d: CandidateDetail; dark: boolean; runId: string; col: Record<string, string> }) {
  const loc = d.msms.localization ?? null;
  const changes = d.msms.fragment_changes ?? [];
  const cid = d.candidate.cid_tims ?? null;
  if (!d.candidate.species_b) return null;
  const exportCsv = () => {
    const csv = localizationCsv(changes, loc, cid);
    saveBlob(new Blob([csv], { type: "text/csv" }), `lctimspy_site_candidate_${d.candidate.candidate_id}.csv`);
  };
  return (
    <section className="stack" style={{ gap: 14, borderTop: "1px solid var(--border)", paddingTop: 14 }} aria-labelledby="site-h">
      <div className="row" style={{ gap: 8 }}>
        <h3 id="site-h" style={{ fontSize: 15 }}>Isomerized residue</h3>
        {loc && <span className={`badge ${CONFIDENCE_BADGE[loc.confidence]}`}>{loc.confidence}</span>}
        {loc && <span className="badge" title={loc.mode_reason}>{loc.mode} mode</span>}
        <span className="faint" style={{ fontSize: 12, flex: 1 }}>no database search: from the two species' own fragments</span>
        <button className="btn btn-sm" onClick={exportCsv} disabled={!changes.length}>
          <Download size={13} aria-hidden /> Fragments CSV
        </button>
      </div>
      {d.candidate.isomerization_family && d.candidate.isomerization_family.length > 0 && (
        <Banner kind="info" title="Asn/Asp isomerization family in MS1">
          {d.candidate.isomerization_family.map((x) => `feature ${x.feature_id} (m/z ${fmtMz(x.mz)} ${x.charge}+, RT ${x.rt.toFixed(2)}): ${x.relation}`).join(" · ")}
        </Banner>
      )}
      {!changes.length ? (
        <p className="muted">No fragment comparison: both species need MS/MS spectra.</p>
      ) : (
        <>
          {loc && <SitePanel loc={loc} />}
          {loc && loc.fragments.length > 0 && <RatioPlot loc={loc} dark={dark} />}
          {d.figure && <AnnotatedMirror figure={d.figure} dark={dark} candidateId={d.candidate.candidate_id} />}
          <FragmentTable d={d} />
        </>
      )}
      <CidPanel d={d} cid={cid} dark={dark} runId={runId} col={col} />
    </section>
  );
}

export function SitePanel({ loc }: { loc: Localization }) {
  const inBracket = new Set(loc.bracket?.segments ?? []);
  const segs = siteSegments(loc);
  const top = Math.max(...segs.map(({ seg }) => seg.posterior), 1e-9);
  return (
    <div className="stack" style={{ gap: 8 }}>
      {loc.bracket && loc.confidence !== "not localisable" ? (
        <p style={{ fontSize: 14 }}>
          Most likely in <strong className="mono">{loc.bracket.label}</strong>
          {loc.bracket.segments.length > 1 && loc.residues.length > 0 && (
            <> · allowed residue{loc.residues.length > 1 ? "s" : ""} <strong>{loc.residues.join(", ")}</strong></>
          )}
          <span className="faint"> · {(loc.bracket.posterior * 100).toFixed(0)}% of the site probability</span>
          {loc.evidence_log_lr != null && <span className="faint"> · log LR {loc.evidence_log_lr.toFixed(1)} over no site</span>}
        </p>
      ) : (
        <p className="muted">Not localisable{loc.notes.length ? `: ${loc.notes[0]}` : ""}.</p>
      )}
      <div className="ladder-chips" role="list" aria-label="Ladder segments with site probability">
        {loc.segments.map((seg, k) => (
          <div key={k} role="listitem" className={`ladder-chip${inBracket.has(k) ? " in-bracket" : ""}${seg.kind === "gap" ? " gap" : ""}`}
               title={`${seg.label}: ${(seg.posterior * 100).toFixed(1)}% · ${seg.start.toFixed(2)}–${seg.end.toFixed(2)} Da${seg.allowed ? "" : " · excluded by the mode"}`}>
            <span className="mono">{seg.label}</span>
            {(seg.kind === "residue" || seg.kind === "pair" || seg.kind === "gap") && (
              <span className="ladder-bar" style={{ height: `${Math.max(1, (seg.posterior / top) * 18)}px` }} aria-hidden />
            )}
          </div>
        ))}
      </div>
      <p className="faint" style={{ fontSize: 12 }}>
        Ladder: {loc.ladder?.source ?? "–"}
        {loc.ladder && <> · {(loc.ladder.coverage * 100).toFixed(0)}% of the mass read as residues</>}
        {loc.ladder?.complementary_fraction != null && <> · {(loc.ladder.complementary_fraction * 100).toFixed(0)}% of nodes seen as b and y</>}
        {loc.denovo && <> · de novo {loc.denovo.sequence_text} ({loc.denovo.engine}, score {loc.denovo.score.toFixed(2)})</>}
        {loc.spectrum_graph && <> · spectrum graph read {loc.spectrum_graph.sequence}</>}
        . Bars: site probability per segment; boxed: the credible bracket. L/I and K/Q cannot be told apart by mass at this
        tolerance; a de novo ladder is not an identification.
      </p>
      {loc.notes.filter((n) => !n.startsWith("putative")).map((n) => (
        <p key={n} className="faint" style={{ fontSize: 12 }}>{n}</p>
      ))}
    </div>
  );
}

function RatioPlot({ loc, dark }: { loc: Localization; dark: boolean }) {
  const plot = useMemo(() => {
    const th = figureTheme(dark);
    const span = bracketSpan(loc);
    const shapes: Partial<Shape>[] = [
      { type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 0, y1: 0, line: { color: th.faint, width: 1 } },
    ];
    if (span && loc.confidence !== "not localisable")
      shapes.push({ type: "rect", xref: "x", yref: "paper", x0: span[0], x1: span[1], y0: 0, y1: 1,
                    fillcolor: th.faint, opacity: 0.18, line: { width: 0 }, layer: "below" });
    const data: Data[] = ratioPoints(loc).filter((s) => s.x.length).map((s) => ({
      x: s.x, y: s.y, text: s.text, type: "scatter", mode: "markers", name: `${s.series} ions`,
      marker: { color: th.series[s.series], size: 10, symbol: s.changed.map((c) => (c ? (s.series === "b" ? "circle" : "diamond") : (s.series === "b" ? "circle-open" : "diamond-open"))),
                line: { width: 2, color: th.series[s.series] } },
      hovertemplate: "%{text}<br>log₂ B/A %{y:.2f}<extra></extra>",
    }) as Data);
    const ticks = residueTicks(loc);
    const layout: Partial<Layout> = {
      xaxis: { title: { text: "Position along the ladder (residue)" }, tickvals: ticks.map((t) => t.pos), ticktext: ticks.map((t) => t.text), tickangle: 0 },
      yaxis: { title: { text: "log₂ intensity B / A" }, zeroline: false },
      shapes: shapes as Layout["shapes"], margin: { t: 28 }, showlegend: true,
    };
    return { data, layout };
  }, [loc, dark]);
  return (
    <div className="stack" style={{ gap: 4 }}>
      <h4 style={{ fontSize: 13 }}>Fragment change along the ladder</h4>
      <Plot className="plot-mob" dark={dark} data={plot.data} layout={plot.layout}
            ariaLabel={`log2 B/A intensity of ${loc.fragments.length} ladder fragments by cleavage position, with the site bracket shaded`} />
      <p className="faint" style={{ fontSize: 12 }}>
        A b ion at a position contains every residue to its left, a y ion every residue to its right. Filled: changed (q ≤ 0.05 and
        ≥ 1.5-fold, or seen in one species only); open: unchanged. Shaded: the bracket.
      </p>
    </div>
  );
}

function AnnotatedMirror({ figure, dark, candidateId }: { figure: NonNullable<CandidateDetail["figure"]>; dark: boolean; candidateId: number }) {
  const [boxRef, { width }] = useNodeSize<HTMLDivElement>();
  const notify = useStore((s) => s.notify);
  const height = 540;
  const model = useMemo(() => (width > 200
    ? buildFigure({ top: figure.a, bottom: figure.b, range: null, width, height, options: DEFAULT_OPTIONS, theme: figureTheme(dark) })
    : null), [figure, width, dark]);
  const exportAs = async (kind: "svg" | "pdf") => {
    const m = buildFigure({ top: figure.a, bottom: figure.b, range: null, width: EXPORT_WIDTH, height, options: DEFAULT_OPTIONS, theme: figureTheme(false) });
    const markup = renderToStaticMarkup(<AnnotatedSpectrum model={m} />);
    const name = `lctimspy_candidate_${candidateId}_A_vs_B.${kind}`;
    try {
      if (kind === "svg") saveSvg(markup, name);
      else await savePdf(markup, m.width, m.height, name);
    } catch (e) {
      notify("err", `Export failed: ${String(e)}`);
    }
  };
  return (
    <div className="stack" style={{ gap: 6 }}>
      <div className="row" style={{ gap: 8 }}>
        <h4 style={{ fontSize: 13, flex: 1 }}>Annotated MS/MS: species A (up) vs B (down)</h4>
        <button className="btn btn-ghost btn-sm" onClick={() => void exportAs("svg")}><FileDown size={13} aria-hidden /> SVG</button>
        <button className="btn btn-ghost btn-sm" onClick={() => void exportAs("pdf")}><FileDown size={13} aria-hidden /> PDF</button>
      </div>
      <div ref={boxRef} style={{ width: "100%" }}>{model && <AnnotatedSpectrum model={model} />}</div>
      <p className="faint" style={{ fontSize: 12 }}>
        Labels from the {figure.source ?? "spectrum-graph"} ladder{figure.sequence ? ` (${figure.sequence})` : "; the ladder has gaps, so only ions with a known number are labelled"}.
      </p>
    </div>
  );
}

function FragmentTable({ d }: { d: CandidateDetail }) {
  const s = d.msms.fragment_summary;
  const rows = [...(d.msms.fragment_changes ?? [])].sort((a, b) => Number(b.changed) - Number(a.changed) || a.mz - b.mz);
  return (
    <details>
      <summary style={{ cursor: "pointer", fontSize: 13 }}>
        {s ? `${s.n_changed} of ${s.n_fragments} fragments change (${s.n_spectra_a} spectra of A, ${s.n_spectra_b} of B; ${s.test})` : "Fragments"}
        {s?.indicative && <span className="badge badge-warn" style={{ marginLeft: 6 }}>indicative</span>}
      </summary>
      <div className="table-wrap" style={{ maxHeight: 280, marginTop: 8 }}>
        <table className="data">
          <thead><tr><th className="r">m/z</th><th className="r">z</th><th className="r">A (rel.)</th><th className="r">B (rel.)</th><th className="r">log₂ B/A</th><th className="r">q</th><th>Changed</th></tr></thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.mz}>
                <td className="r num">{fmtMz(r.mz)}</td>
                <td className="r num">{r.charge ?? "?"}</td>
                <td className="r num">{r.rel_a.toFixed(4)}</td>
                <td className="r num">{r.rel_b.toFixed(4)}</td>
                <td className="r num">{r.log2_ratio != null ? r.log2_ratio.toFixed(2) : r.presence}</td>
                <td className="r num">{r.q != null ? r.q.toExponential(1) : "–"}</td>
                <td>{r.changed ? "yes" : ""}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function CidPanel({ d, cid, dark, runId, col }: { d: CandidateDetail; cid: CidTims | null; dark: boolean; runId: string; col: Record<string, string> }) {
  const [selected, setSelected] = useState<number | null>(null);
  const observed = cid?.fragments.filter((f) => f.verdict === "differs" || f.verdict === "same") ?? [];
  const pick = selected ?? (cid ? cid.fragments.indexOf(observed.find((f) => f.verdict === "differs") ?? observed[0]) : -1);
  const mob = pick >= 0 ? d.cid_mobilograms?.[pick] : undefined;

  const plot = useMemo(() => {
    if (!mob || !cid) return null;
    const norm = (y: number[]) => { const m = Math.max(...y, 1); return y.map((v) => v / m); };
    const data: Data[] = cid.rt_map?.shared
      ? [{ x: mob.a.x, y: norm(mob.a.y), type: "scatter", mode: "lines", name: "Shared RT window", line: { color: dark ? "#c8ccd2" : "#3b4048", width: 1.8 } } as Data]
      : (["a", "b"] as const).map((k) => ({ x: mob[k].x, y: norm(mob[k].y), type: "scatter", mode: "lines", name: `Species ${k.toUpperCase()}`,
                                            line: { color: col[k.toUpperCase()], width: 1.8, dash: k === "a" ? "solid" : "dash" } }) as Data);
    const layout: Partial<Layout> = { xaxis: { title: { text: "1/K0 (V·s/cm²)" } }, yaxis: { title: { text: "Normalized intensity" } }, margin: { t: 28 } };
    return { data, layout };
  }, [mob, cid, pick, col, dark]);

  return (
    <div className="stack" style={{ gap: 8, borderTop: "1px solid var(--border)", paddingTop: 12 }}>
      <div className="row" style={{ gap: 8 }}>
        <h4 style={{ fontSize: 13 }}>CID-TIMS confirmation</h4>
        {cid && <span className={`badge ${CID_BADGE[cid.verdict]}`}>{cid.verdict}</span>}
        <span className="faint" style={{ fontSize: 12, flex: 1 }}>
          in-source CID fragments carry their own 1/K0 (PASEF fragments inherit the precursor's)
        </span>
        <AttachCid runId={runId} attached={cid?.dataset_id ?? null} />
      </div>
      {!cid ? (
        <p className="muted">No CID-TIMS run attached. Attach an extracted in-source-CID run of the same sample (same LC gradient).</p>
      ) : (
        <>
          {cid.summary && <p style={{ fontSize: 13 }}>{cid.summary}</p>}
          {cid.rt_map && (
            <p className="faint" style={{ fontSize: 12 }}>
              Pair found {cid.rt_map.shared ? "in one shared RT window" : "as two RT peaks"} via the {cid.rt_map.method}, {cid.rt_map.offset >= 0 ? "+" : ""}
              {cid.rt_map.offset.toFixed(2)} min from the DDA run.
            </p>
          )}
          {cid.notes.map((n) => <p key={n} className="faint" style={{ fontSize: 12 }}>{n}</p>)}
          {cid.fragments.length > 0 && (
            <div className="grid-2">
              <div className="table-wrap" style={{ maxHeight: 320 }}>
                <table className="data">
                  <thead><tr><th>Ion</th><th className="r">m/z</th><th>Contains site</th><th className="r">Δ1/K0 (%)</th><th className="r">ΔCCS (Å²)</th><th>Verdict</th></tr></thead>
                  <tbody>
                    {cid.fragments.map((f, i) => (
                      <tr key={i} aria-selected={i === pick} tabIndex={0} style={{ cursor: "pointer" }}
                          onClick={() => setSelected(i)} onKeyDown={(e) => e.key === "Enter" && setSelected(i)}>
                        <td className="mono">{f.label ?? "–"}</td>
                        <td className="r num">{fmtMz(f.mz)}</td>
                        <td>{f.contains_site ? "yes" : "no"}</td>
                        <td className="r num">{f.rel_diff_pct != null ? f.rel_diff_pct.toFixed(2) : "–"}</td>
                        <td className="r num">{f.delta_ccs != null ? f.delta_ccs.toFixed(1) : "–"}</td>
                        <td>{f.verdict}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {plot ? (
                <div className="stack" style={{ gap: 4 }}>
                  <p className="cid-caption" style={{ fontSize: 13 }}>
                    <span className="mono">{cid.fragments[pick].label ?? "fragment"}</span> m/z {fmtMz(cid.fragments[pick].mz)}: {cid.fragments[pick].verdict}
                  </p>
                  <Plot className="plot-mob" dark={dark} data={plot.data} layout={plot.layout}
                        ariaLabel="Mobilograms of the selected fragment in species A's and B's windows of the CID-TIMS run" />
                </div>
              ) : (
                <p className="muted">{d.cid_mobilograms == null ? "The CID-TIMS extraction is no longer cached." : "Select an observed fragment."}</p>
              )}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function AttachCid({ runId, attached }: { runId: string; attached: string | null }) {
  const datasets = useStore((s) => s.datasets);
  const jobs = useStore((s) => s.jobs);
  const { notify, upsertJob } = useStore.getState();
  const extracted = Object.values(datasets).filter((x) => x.cache.status === "cached");
  const [choice, setChoice] = useState<string>(attached ?? "");
  const busy = Object.values(jobs).some((j) => j.kind === "discover-cid" && ["queued", "running"].includes(j.state));
  const go = async () => {
    try {
      upsertJob(await api.post<Job>(`/discovery/runs/${runId}/cid`, { dataset_id: choice }));
      notify("ok", "CID-TIMS confirmation started; the run updates when it finishes");
    } catch (e) {
      notify("err", e instanceof ApiError ? e.message : String(e));
    }
  };
  return (
    <span className="row" style={{ gap: 6 }}>
      <select className="select input-sm" value={choice} onChange={(e) => setChoice(e.target.value)} aria-label="CID-TIMS dataset">
        <option value="">CID-TIMS run…</option>
        {extracted.map((x) => <option key={x.id} value={x.id}>{x.name}</option>)}
      </select>
      <button className="btn btn-sm" disabled={!choice || busy} onClick={() => void go()}>
        {busy ? <Loader2 size={13} className="spin" aria-hidden /> : <Link2 size={13} aria-hidden />} {attached ? "Re-run" : "Attach"}
      </button>
    </span>
  );
}
