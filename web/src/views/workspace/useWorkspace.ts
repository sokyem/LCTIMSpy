// Everything the workspace panels share: the request built from the session, and
// the four queries (chromatograms, mobilograms, mobility differences + stats).
// One place, so every panel shows the same numbers for the same settings.

import { useMemo } from "react";

import { api, type Compare, type Dataset, type MobilityDiff, type MobilogramSeries, type Series } from "../../api/client";
import { fmtMz } from "../../lib/format";
import { useFetch } from "../../lib/useFetch";
import { enabledTargets, type Target, useReadySamples, useStore } from "../../store";

export interface Workspace {
  samples: Dataset[];
  focus: Dataset | undefined;
  tgs: Target[];
  apiTargets: { mz: number; label: string | null }[];
  offsets: Record<string, number>;
  offsetOf: (id: string) => number;
  slotOf: (mz: number) => number | null;
  labelOf: (mz: number) => string;
  eic: ReturnType<typeof useFetch<{ series: Series[] }>>;
  mob: ReturnType<typeof useFetch<{ series: MobilogramSeries[] }>>;
  res: ReturnType<typeof useFetch<Compare | MobilityDiff>>;
  compare: Compare | null;
  diff: MobilityDiff | null;
  withStats: boolean;
  /** The body of the differences / compare request, for exports. */
  diffReq: Record<string, unknown> | null;
}

export function useWorkspace(): Workspace {
  const samples = useReadySamples();
  const activeSample = useStore((s) => s.activeSample);
  const targets = useStore((s) => s.targets);
  const windows = useStore((s) => s.windows);
  const offsets = useStore((s) => s.offsets);
  const query = useStore((s) => s.query);
  const stats = useStore((s) => s.stats);
  const excluded = useStore((s) => s.excluded);
  const smoothing = useStore((s) => s.display.smoothing);

  const focus = samples.find((d) => d.id === activeSample) ?? samples[0];
  const tgs = useMemo(() => enabledTargets(targets), [targets]);
  const apiTargets = useMemo(() => tgs.map((t) => ({ mz: t.mz, label: t.label })), [tgs]);
  const ids = samples.map((d) => d.id);
  const rtOffsets = Object.fromEntries(ids.map((id) => [id, offsets[id] ?? 0]));

  const eicReq = ids.length && tgs.length
    ? { dataset_ids: ids, targets: apiTargets, tolerance: query.tolerance, max_points: 1500, smoothing }
    : null;
  const eic = useFetch<{ series: Series[] }>(
    eicReq && JSON.stringify(eicReq),
    (signal) => api.post("/signals/chromatograms", eicReq, signal),
    120,
  );

  // Drawn without the 1/K0 range, so the part a range leaves out stays visible
  // (shaded); the statistics below do use the range.
  const mobReq = ids.length && tgs.length && windows.length
    ? { dataset_ids: ids, targets: apiTargets, windows, query: { ...query, mobility_range: null }, rt_offsets: rtOffsets }
    : null;
  // Debounced so dragging a window edge does not fire a query per pixel.
  const mob = useFetch<{ series: MobilogramSeries[] }>(
    mobReq && JSON.stringify(mobReq),
    (signal) => api.post("/signals/mobilograms", mobReq, signal),
    300,
  );

  const withStats = samples.length >= stats.min_samples;
  const diffReq = ids.length && tgs.length && windows.length >= 2
    ? {
        dataset_ids: ids,
        targets: apiTargets,
        windows,
        query,
        rt_offsets: rtOffsets,
        exclude: excluded.filter((k) => ids.includes(k.dataset_id)),
        ...(withStats ? { stats, include_figure: false } : {}),
      }
    : null;
  const res = useFetch<Compare | MobilityDiff>(
    diffReq && JSON.stringify(diffReq),
    async (signal) => {
      if (!withStats) return api.post<MobilityDiff>("/analysis/mobility-difference", diffReq, signal);
      try {
        return await api.post<Compare>("/analysis/compare", diffReq, signal);
      } catch (e) {
        // Too few targets measured in enough samples: show differences without stats.
        if (e instanceof Error && /at least/.test(e.message)) {
          const { stats: _s, include_figure: _f, ...plain } = diffReq as Record<string, unknown>;
          return api.post<MobilityDiff>("/analysis/mobility-difference", plain, signal);
        }
        throw e;
      }
    },
    300,
  );
  const compare = res.data && "pairs" in res.data ? res.data : null;
  const diff: MobilityDiff | null = compare ? compare.differences : (res.data as MobilityDiff | null);

  const slotOf = (mz: number) => tgs.find((t) => Math.abs(t.mz - mz) < 1e-6)?.slot ?? null;
  const labelOf = (mz: number) => tgs.find((t) => Math.abs(t.mz - mz) < 1e-6)?.label || `m/z ${fmtMz(mz)}`;

  return {
    samples, focus, tgs, apiTargets, offsets,
    offsetOf: (id) => offsets[id] ?? 0,
    slotOf, labelOf, eic, mob, res, compare, diff, withStats,
    diffReq,
  };
}
