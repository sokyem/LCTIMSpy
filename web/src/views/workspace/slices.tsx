// The RT slices the spectrum and the m/z x mobility maps show, and the "picked
// m/z" chip both offer. Shared so the two panels always describe the same slice.

import { Plus, X } from "lucide-react";

import { fmtMz } from "../../lib/format";
import { windowName } from "../../lib/palette";
import type { RtWindow } from "../../lib/relayout";
import { shifted } from "../../lib/workspace";
import { useStore } from "../../store";
import type { Workspace } from "./useWorkspace";

export interface Slices {
  ranges: RtWindow[];
  names: string[];
  isCursor: boolean;
}

export function useSlices(ws: Workspace): Slices {
  const windows = useStore((s) => s.windows);
  const d = useStore((s) => s.display);
  const off = ws.focus ? ws.offsetOf(ws.focus.id) : 0;
  if (d.specSource === "cursor" && d.cursor != null) {
    const c = d.cursor + off;
    const r = { start: round4(c - d.cursorHalf), end: round4(c + d.cursorHalf) };
    return { ranges: [r], names: [`RT ${c.toFixed(2)} ± ${d.cursorHalf}`], isCursor: true };
  }
  const ranges = shifted(windows, off).map((w) => ({ start: round4(w.start), end: round4(w.end) }));
  return { ranges, names: ranges.map((_, i) => windowName(i)), isCursor: false };
}

const round4 = (x: number) => Math.round(x * 1e4) / 1e4;

/** Chooses what the spectra and maps show: the RT windows, or a slice around the RT cursor. */
export function SliceSource() {
  const d = useStore((s) => s.display);
  const setDisplay = useStore((s) => s.setDisplay);
  return (
    <span className="row" style={{ gap: 6, flexWrap: "nowrap" }}>
      <div className="segmented" role="group" aria-label="RT slice">
        <button type="button" aria-pressed={d.specSource === "windows"} onClick={() => setDisplay({ specSource: "windows" })}>
          RT windows
        </button>
        <button
          type="button"
          aria-pressed={d.specSource === "cursor"}
          disabled={d.cursor == null}
          title={d.cursor == null ? "Click a chromatogram to place the RT cursor" : "Slice around the RT cursor"}
          onClick={() => setDisplay({ specSource: "cursor" })}
        >
          RT cursor
        </button>
      </div>
      {d.specSource === "cursor" && d.cursor != null && (
        <label className="row faint" style={{ gap: 4, fontSize: 12, flexWrap: "nowrap" }}>
          ±
          <input
            className="input input-sm num"
            type="number"
            step={0.01}
            min={0.005}
            style={{ width: 64 }}
            aria-label="RT cursor half-width (min)"
            value={d.cursorHalf}
            onChange={(e) => Number(e.target.value) > 0 && setDisplay({ cursorHalf: Number(e.target.value) })}
          />
          min
        </label>
      )}
    </span>
  );
}

/** An m/z picked on a spectrum or a map, offered as a new target (in the panel it was picked on). */
export function PickChip({ from }: { from: string }) {
  const picked = useStore((s) => s.picked);
  const { setPicked, addTargets, notify } = useStore.getState();
  if (!picked || picked.from !== from) return null;
  return (
    <span className="pick-chip" role="status">
      m/z <b className="num">{fmtMz(picked.mz)}</b>
      <button
        className="btn btn-sm btn-primary"
        onClick={() => {
          const w = addTargets([{ mz: Math.round(picked.mz * 1e4) / 1e4, label: null }]);
          notify(w ? "err" : "ok", w ?? `Added m/z ${fmtMz(picked.mz)} as a target.`);
          setPicked(null);
        }}
      >
        <Plus size={13} aria-hidden /> Add as target
      </button>
      <button className="btn btn-ghost btn-icon btn-sm" aria-label="Dismiss picked m/z" onClick={() => setPicked(null)}>
        <X size={13} />
      </button>
    </span>
  );
}

