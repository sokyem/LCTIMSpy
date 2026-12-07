import { LayoutDashboard } from "lucide-react";

import { Banner, Empty } from "../../components/ui";
import { useDarkMode } from "../../lib/theme";
import { useStore } from "../../store";
import { ChromatogramPanel } from "./ChromatogramPanel";
import { DifferencePanel } from "./DifferencePanel";
import { MapPanel } from "./MapPanel";
import { MobilogramPanel } from "./MobilogramPanel";
import { MzMobilityMapPanel } from "./MzMobilityMapPanel";
import { Rail } from "./Rail";
import { SpectrumPanel } from "./SpectrumPanel";
import { MeasurementsTable, PairsPanel } from "./Tables";
import { useWorkspace } from "./useWorkspace";

/**
 * The analysis workspace: every plot of the isomer workflow on one screen, each
 * editable where the data allows (windows, per-sample RT offsets, mobility range,
 * which measurements enter the statistics), with all panels recomputed together.
 */
export function WorkspaceView() {
  const dark = useDarkMode();
  const ws = useWorkspace();
  const stats = useStore((s) => s.stats);
  const windows = useStore((s) => s.windows);
  const setView = useStore((s) => s.setView);

  if (!ws.samples.length || !ws.tgs.length) {
    const noSamples = !ws.samples.length;
    return (
      <div className="view">
        <h1>Analysis workspace</h1>
        <div className="card">
          <Empty icon={<LayoutDashboard size={32} aria-hidden />} title={noSamples ? "No extracted datasets selected" : "No targets plotted"}>
            <p>{noSamples ? "Select extracted replicates first." : "Choose at least one target to plot."}</p>
            <button className="btn btn-primary" style={{ marginTop: 8 }} onClick={() => setView(noSamples ? "datasets" : "targets")}>
              Go to {noSamples ? "Datasets" : "Targets"}
            </button>
          </Empty>
        </div>
      </div>
    );
  }

  const { diff, compare } = ws;
  const nSig = compare?.pairs.filter((p) => p.reject).length ?? 0;
  const nAuto = diff?.excluded.filter((r) => r.reason !== "excluded manually").length ?? 0;
  const nManual = diff?.excluded.filter((r) => r.reason === "excluded manually").length ?? 0;

  return (
    <div className="ws">
      <Rail ws={ws} dark={dark} />
      <div className="ws-main">
        <div className="ws-head">
          <div>
            <h1>Analysis workspace</h1>
            <p className="muted" style={{ fontSize: 13 }}>
              Edit windows, offsets, the mobility range or which samples count, and every plot and test below updates.
            </p>
          </div>
          <div className="ws-tiles" aria-label="Summary">
            <Tile label="Samples" value={ws.samples.length} />
            <Tile label="Targets" value={ws.tgs.length} />
            <Tile label="Windows" value={windows.length} />
            <Tile label="Excluded" value={nAuto + nManual} sub={nManual ? `${nManual} by you` : nAuto ? "by checks" : "none"} />
            <Tile
              label="Significant"
              value={compare ? `${nSig} / ${compare.pairs.length}` : "–"}
              sub={compare ? `${stats.correction}, α ${stats.alpha}` : ws.withStats ? "too few targets" : `needs ${stats.min_samples} samples`}
            />
          </div>
        </div>
        {ws.res.error && <Banner kind="err" title="Could not compute results">{ws.res.error.message}</Banner>}

        <nav className="ws-jump" aria-label="Jump to a plot">
          {JUMPS.map(([id, label]) => (
            <a key={id} href={`#${id}-h`} onClick={(e) => { e.preventDefault(); document.getElementById(`${id}-h`)?.scrollIntoView({ behavior: "smooth", block: "start" }); }}>
              {label}
            </a>
          ))}
        </nav>

        <ChromatogramPanel ws={ws} dark={dark} />
        <SpectrumPanel ws={ws} dark={dark} />
        <MzMobilityMapPanel ws={ws} dark={dark} />
        <div className="ws-grid">
          <MobilogramPanel ws={ws} dark={dark} />
          <MapPanel ws={ws} dark={dark} />
        </div>
        <div className="ws-grid ws-grid-side">
          <DifferencePanel ws={ws} dark={dark} />
          <PairsPanel ws={ws} />
        </div>
        <MeasurementsTable ws={ws} dark={dark} />
      </div>
    </div>
  );
}

const JUMPS: [string, string][] = [
  ["ws-eic", "Chromatograms"],
  ["ws-spec", "Mass spectra"],
  ["ws-4d", "m/z × 1/K0 maps"],
  ["ws-mob", "Mobilograms"],
  ["ws-map", "RT × 1/K0 map"],
  ["ws-diff", "Differences"],
];

function Tile({ label, value, sub }: { label: string; value: number | string; sub?: string }) {
  return (
    <div className="tile ws-tile">
      <div className="tile-label">{label}</div>
      <div className="tile-value">{value}</div>
      {sub && <div className="tile-sub">{sub}</div>}
    </div>
  );
}
