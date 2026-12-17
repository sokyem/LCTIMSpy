"""Full extraction of a ``.d`` folder or an mzML file into the Parquet cache.

The cache must be mz-sorted (that is what makes every later query a pushdown
read), but a full extraction is 1-10 GB -- too big to sort in memory. So it runs
in two passes with memory bounded by one bucket rather than the whole dataset:

1. **Spill.** Frames are read in batches; each batch's rows are split into
   fixed m/z buckets and appended to one Arrow IPC file per bucket.
2. **Finalize.** Buckets are read back in m/z order, sorted, and appended to
   ``data.parquet``. Concatenating sorted, non-overlapping buckets yields a
   globally sorted file.

With ``ExtractionConfig.ms2`` a third pass does the same for the diaPASEF /
prm-PASEF MS2 frames, bucketed by isolation window instead of m/z, into
``ms2.parquet`` sorted by (window, m/z) (see ``core.io.ms2``).

Both passes report progress and poll the CancelToken; any exit other than
success leaves nothing behind (see ``Cache.writer``).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from contextlib import ExitStack, closing
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ExtractionConfig
from ..errors import DatasetError
from ..progress import CancelToken, ProgressEvent, ProgressReporter, StageTimer, null_reporter
from .bruker import FrameSource, open_frame_source, read_dataset_meta, read_frames
from .cache import (
    DATA_FILE,
    EXTRACTOR_VERSION,
    FRAMES_FILE,
    META_FILE,
    MS2_FILE,
    MS2_FRAMES_FILE,
    MS2_WINDOWS_FILE,
    MSMS_FILE,
    PRECURSORS_FILE,
    SCHEMA_VERSION,
    Cache,
    CacheEntry,
    source_fingerprint,
)
from .ms2 import MS2_TYPES, has_ms2_frames, read_ms2_windows, window_mobility
from .mzml import MzmlFrameSource, index_mzml, is_mzml
from .pasef import MSMS_BATCH, add_mobility, read_pasef_tables, summarize_precursors
from .paths import validate_source

TDF_MOBILITY = {"present": True, "coordinate": "1/K0", "unit": "V·s/cm²",
                "representation": "TDF scan number via Bruker TDF-SDK", "cv_name": None}

FRAME_BATCH = 50
N_BUCKETS = 256
ROW_GROUP_ROWS = 1 << 20          # ~20 MB per row group at 20 bytes/row
DEFAULT_MZ_RANGE = (0.0, 4000.0)  # used when GlobalMetadata has no acquisition range


def _schema():
    import pyarrow as pa

    return pa.schema([
        ("mz", pa.float64()),
        ("intensity", pa.float32()),
        ("mobility", pa.float32()),
        ("frame", pa.int32()),
    ])


def _ms2_schema():
    import pyarrow as pa

    return pa.schema([
        ("window", pa.int32()),
        ("mz", pa.float64()),
        ("intensity", pa.float32()),
        ("mobility", pa.float32()),
        ("frame", pa.int32()),
    ])


@dataclass
class ExtractStats:
    rows: int = 0
    frames_read: int = 0
    frames_empty: int = 0
    frames_failed: int = 0
    first_error: str | None = None
    mz_min: float | None = None
    mz_max: float | None = None
    seconds: float = 0.0
    failed_frames: list[int] = field(default_factory=list)
    pasef: dict = field(default_factory=dict)
    ms2: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["failed_frames"] = self.failed_frames[:100]
        return d


def extract_to_cache(
    d_path: str | Path,
    config: ExtractionConfig | None = None,
    *,
    cache: Cache | None = None,
    force: bool = False,
    reporter: ProgressReporter = null_reporter,
    cancel: CancelToken | None = None,
    frame_source: FrameSource | None = None,
    on_temp_dir: Callable[[Path], None] | None = None,
) -> CacheEntry:
    """Extract ``d_path`` into the cache and return the entry.

    Returns the existing entry immediately if one is valid, unless ``force``.
    ``frame_source`` replaces the TDF-SDK reader; tests use it to run the whole
    pipeline without the SDK. ``on_temp_dir`` is told the private temp folder
    as soon as it exists, so a supervising process can remove it if this one
    is killed before it can clean up after itself.
    """
    config = config or ExtractionConfig()
    cache = cache or Cache()
    cancel = cancel or CancelToken()
    d = validate_source(d_path)
    key = cache.key_for(d, config)

    if not force:
        existing = cache.get(key)
        if existing is not None:
            reporter(ProgressEvent("cached", 1, 1, f"Using cached extraction {key}"))
            return existing

    cache.sweep_partials()
    if is_mzml(d):
        index = index_mzml(d, reporter=reporter, cancel=cancel)
        dataset, frames = index.dataset_meta(), index.frames
        mobility = dict(index.mobility)

        def open_source():
            return closing(MzmlFrameSource(index))

        def msms_plan(source):
            return index.precursors, getattr(source, "read_pasef_msms", None), list(index.notes)

        def ms2_pass(source, tmp):
            return {"windows": 0, "frames": 0, "rows": 0,
                    "notes": ["diaPASEF / prm-PASEF extraction reads .d folders only"]}
    else:
        dataset = read_dataset_meta(d)
        all_frames = read_frames(d)
        frames = all_frames[all_frames["MsMsType"] == 0] if config.ms1_only else all_frames
        mobility = dict(TDF_MOBILITY)

        def open_source():
            return open_frame_source(d)

        def msms_plan(source):
            return _pasef_plan(source, d, all_frames)

        def ms2_pass(source, tmp):
            return extract_ms2(source, d, all_frames, config, tmp, reporter, cancel)
    # Binning is defined in 1/K0 units; other coordinates are kept as measured.
    mobility["binned"] = mobility.get("coordinate") == "1/K0"
    if frames.empty:
        raise DatasetError(f"{d} has no {'MS1 ' if config.ms1_only else ''}frames to extract.")
    fingerprint = source_fingerprint(d)

    with ExitStack() as stack:
        # Open the source before creating the temp dir, so a missing SDK fails
        # fast without touching the cache.
        source = (
            frame_source if frame_source is not None
            else stack.enter_context(open_source())
        )
        tmp = stack.enter_context(cache.writer(key))
        if on_temp_dir is not None:
            on_temp_dir(tmp)
        mz_range = (
            (dataset.mz_acq_lower, dataset.mz_acq_upper)
            if dataset.mz_acq_lower is not None and dataset.mz_acq_upper is not None
            else DEFAULT_MZ_RANGE
        )
        stats = _extract(source, frames, config, tmp, mz_range, reporter, cancel,
                         bin_mobility=mobility["binned"])
        summary, read_msms, notes = msms_plan(source)
        stats.pasef = _write_msms(summary, read_msms, notes, tmp, reporter, cancel)
        if config.ms2:
            stats.ms2 = ms2_pass(source, tmp)

        _write_json(tmp / FRAMES_FILE, {
            "frame": frames["Id"].astype(int).tolist(),
            "retention_time": (frames["Time"] / 60.0).astype(float).tolist(),
            "polarity": frames["Polarity"].astype(str).tolist(),
        })
        data_bytes = sum(f.stat().st_size for f in tmp.iterdir() if f.is_file())
        _write_json(tmp / META_FILE, {
            "schema": SCHEMA_VERSION,
            "extractor_version": EXTRACTOR_VERSION,
            "key": key,
            "source_path": str(d),
            "source_fingerprint": fingerprint,
            "config": config.to_dict(),
            "dataset": dataset.to_dict(),
            "rows": stats.rows,
            "bytes": data_bytes,
            "created": time.time(),
            "stats": stats.to_dict(),
            "mobility": mobility,
        })

    entry = cache.get(key)
    if entry is None:
        raise DatasetError(f"Extraction of {d} finished but the cache entry is unreadable.")
    cache.evict(keep={key})
    return entry


def default_config(source: str | Path, mobility_bin_width: float = 0.0005) -> ExtractionConfig:
    """The extraction a run gets by default: MS1, plus its MS2 windows if it has
    diaPASEF or prm-PASEF frames."""
    return ExtractionConfig(mobility_bin_width=mobility_bin_width, ms2=has_ms2_frames(source))


def find_entry(cache: Cache, source: Path, mobility_bin_width: float = 0.0005) -> CacheEntry | None:
    """The run's extraction: the one with MS2 windows when the run has them and it
    exists, else the MS1-only one (made before MS2 extraction, or without it)."""
    if has_ms2_frames(source):
        entry = cache.lookup(source, ExtractionConfig(mobility_bin_width=mobility_bin_width, ms2=True))
        if entry is not None:
            return entry
    return cache.lookup(source, ExtractionConfig(mobility_bin_width=mobility_bin_width))


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def _extract(
    source: FrameSource,
    frames: pd.DataFrame,
    config: ExtractionConfig,
    tmp: Path,
    mz_range: tuple[float, float],
    reporter: ProgressReporter,
    cancel: CancelToken,
    bin_mobility: bool = True,
) -> ExtractStats:
    import pyarrow as pa

    start = time.perf_counter()
    stats = ExtractStats()
    schema = _schema()
    edges = np.linspace(mz_range[0], mz_range[1], N_BUCKETS + 1)
    spill_dir = tmp / "spill"
    spill_dir.mkdir()
    # bucket -> (writer, sink). Sinks are owned explicitly: a writer opened
    # from a path does not close its file, which keeps it locked on Windows.
    writers: dict[int, tuple[pa.ipc.RecordBatchFileWriter, pa.NativeFile]] = {}
    width = config.mobility_bin_width

    ids = frames["Id"].to_numpy(dtype=np.int64)
    num_scans = frames["NumScans"].to_numpy(dtype=np.int64)
    timer = StageTimer("extract", len(ids), reporter)
    timer.update(0, "Reading frames")

    try:
        for batch_start in range(0, len(ids), FRAME_BATCH):
            mz_parts, int_parts, mob_parts, frame_parts = [], [], [], []
            for frame_id, n_scans in zip(
                ids[batch_start:batch_start + FRAME_BATCH],
                num_scans[batch_start:batch_start + FRAME_BATCH],
            ):
                # Per frame, not per batch: a batch of slow frames (network
                # drive, large frames) must not outlast the server's grace period.
                cancel.raise_if_cancelled()
                try:
                    spectrum = source.read_frame(int(frame_id), int(n_scans))
                except Exception as exc:  # one bad frame should not lose an hour of work
                    stats.frames_failed += 1
                    stats.failed_frames.append(int(frame_id))
                    if stats.first_error is None:
                        stats.first_error = f"frame {frame_id}: {type(exc).__name__}: {exc}"
                    continue
                stats.frames_read += 1
                if spectrum is None:
                    stats.frames_empty += 1
                    continue
                mz, intensity, mobility = spectrum
                mz_parts.append(np.asarray(mz, dtype=np.float64))
                int_parts.append(np.asarray(intensity, dtype=np.float32))
                mob_parts.append(np.asarray(mobility, dtype=np.float64))
                frame_parts.append(np.full(len(mz), frame_id, dtype=np.int32))

            if mz_parts:
                _spill_batch(
                    np.concatenate(mz_parts),
                    np.concatenate(int_parts),
                    _mobility_column(np.concatenate(mob_parts), width, bin_mobility),
                    np.concatenate(frame_parts),
                    edges, spill_dir, writers, schema, stats,
                )
            Cache.heartbeat(tmp)
            done = min(batch_start + FRAME_BATCH, len(ids))
            timer.update(done, f"{stats.rows:,} points")
    finally:
        for writer, sink in writers.values():
            writer.close()
            sink.close()

    if stats.rows == 0:
        detail = f" First error: {stats.first_error}" if stats.first_error else ""
        raise DatasetError(f"No spectra could be extracted.{detail}")

    _finalize(spill_dir, tmp / DATA_FILE, sorted(writers), schema, reporter, cancel)
    spill_dir.rmdir()
    stats.seconds = time.perf_counter() - start
    return stats


def _spill(bucket, columns, spill_dir, writers, schema):
    """Append each row of ``columns`` (in ``schema`` order) to its bucket's spill file."""
    import pyarrow as pa

    order = np.argsort(bucket, kind="stable")
    bucket = bucket[order]
    bounds = np.flatnonzero(np.diff(bucket)) + 1
    starts = np.concatenate(([0], bounds))
    stops = np.concatenate((bounds, [len(bucket)]))
    for s, e in zip(starts, stops):
        b = int(bucket[s])
        idx = order[s:e]
        batch = pa.record_batch([pa.array(c[idx]) for c in columns], schema=schema)
        if b not in writers:
            sink = pa.OSFile(str(spill_dir / f"b{b:04d}.arrow"), "wb")
            writers[b] = (pa.ipc.new_file(sink, schema), sink)
        writers[b][0].write_batch(batch)


def _spill_batch(mz, intensity, mobility, frame, edges, spill_dir, writers, schema, stats):
    bucket = np.clip(np.searchsorted(edges, mz, side="right") - 1, 0, len(edges) - 2)
    _spill(bucket, [mz, intensity, mobility, frame], spill_dir, writers, schema)
    stats.rows += len(mz)
    lo, hi = float(mz.min()), float(mz.max())
    stats.mz_min = lo if stats.mz_min is None else min(stats.mz_min, lo)
    stats.mz_max = hi if stats.mz_max is None else max(stats.mz_max, hi)


def _finalize(spill_dir, out_path, buckets, schema, reporter, cancel,
              sort_keys=(("mz", "ascending"),), stage="finalize", message="Sorting by m/z"):
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    timer = StageTimer(stage, len(buckets), reporter)
    timer.update(0, message)
    with pq.ParquetWriter(
        str(out_path), schema, compression="zstd", compression_level=3, write_statistics=True
    ) as writer:
        for i, b in enumerate(buckets, start=1):
            cancel.raise_if_cancelled()
            path = spill_dir / f"b{b:04d}.arrow"
            # Read through Python bytes: pyarrow file readers keep the handle
            # open, which on Windows makes the unlink below fail.
            table = pa.ipc.open_file(pa.py_buffer(path.read_bytes())).read_all()
            table = table.take(pc.sort_indices(table, sort_keys=list(sort_keys)))
            writer.write_table(table, row_group_size=ROW_GROUP_ROWS)
            del table
            path.unlink()
            timer.update(i)


def _mobility_column(values: np.ndarray, width: float, bin_mobility: bool) -> np.ndarray:
    if bin_mobility:
        values = np.round(values / width) * width
    return values.astype(np.float32)


def _pasef_plan(source, d: Path, all_frames: pd.DataFrame):
    """DDA-PASEF precursors of a ``.d`` run, with 1/K0 if the source can convert scans."""
    precursors, pasef = read_pasef_tables(d)
    if precursors.empty:
        return None, None, ["no DDA-PASEF precursors in this run"]
    summary = summarize_precursors(precursors, pasef, all_frames)
    notes = []
    convert = getattr(source, "scan_to_mobility", None)
    if convert is not None:
        summary = add_mobility(summary, convert)
    else:
        notes.append("frame source cannot convert scans to 1/K0; precursor mobility missing")
        for col in ("mobility", "isolation_mobility_low", "isolation_mobility_high"):
            summary[col] = np.nan
    return summary, getattr(source, "read_pasef_msms", None), notes


def _write_msms(summary: pd.DataFrame | None, read_msms, notes: list[str], tmp: Path,
                reporter: ProgressReporter, cancel: CancelToken) -> dict:
    """Cache precursors and their MS/MS spectra (DDA-PASEF or mzML MS2).

    Writes ``precursors.parquet`` (one row per precursor) and ``msms.parquet``
    (precursor_id, mz, intensity; sorted by precursor_id). Anything the source
    cannot provide is recorded, not faked: no SDK conversion means no
    mobility; no MS/MS reader means no spectra.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    if summary is None or summary.empty:
        return {"precursors": 0, "msms_spectra": 0, "msms_peaks": 0,
                "notes": notes or ["no MS/MS precursors in this run"]}
    pq.write_table(pa.Table.from_pandas(summary, preserve_index=False), tmp / PRECURSORS_FILE,
                   compression="zstd")
    if read_msms is None:
        notes.append("frame source cannot read PASEF MS/MS spectra")
        return {"precursors": len(summary), "msms_spectra": 0, "msms_peaks": 0, "notes": notes}

    schema = pa.schema([("precursor_id", pa.int64()), ("mz", pa.float64()),
                        ("intensity", pa.float32())])
    ids = summary.loc[summary["n_msms_frames"].fillna(0) > 0, "precursor_id"].to_numpy(np.int64)
    timer = StageTimer("msms", len(ids), reporter)
    timer.update(0, "Reading MS/MS spectra")
    n_spectra = n_peaks = 0
    with pq.ParquetWriter(str(tmp / MSMS_FILE), schema, compression="zstd",
                          write_statistics=True) as writer:
        for start in range(0, len(ids), MSMS_BATCH):
            cancel.raise_if_cancelled()
            batch = [int(i) for i in ids[start:start + MSMS_BATCH]]
            spectra = read_msms(batch)
            cols = {"precursor_id": [], "mz": [], "intensity": []}
            for pid in sorted(spectra):
                mz, intensity = spectra[pid]
                if len(mz) == 0:
                    continue
                cols["precursor_id"].append(np.full(len(mz), pid, dtype=np.int64))
                cols["mz"].append(np.asarray(mz, dtype=np.float64))
                cols["intensity"].append(np.asarray(intensity, dtype=np.float32))
                n_spectra += 1
                n_peaks += len(mz)
            if cols["mz"]:
                writer.write_table(pa.table({k: np.concatenate(v) for k, v in cols.items()},
                                            schema=schema))
            Cache.heartbeat(tmp)
            timer.update(min(start + MSMS_BATCH, len(ids)))
    return {"precursors": len(summary), "msms_spectra": n_spectra, "msms_peaks": n_peaks,
            "notes": notes}


def extract_ms2(source: FrameSource, d: Path, all_frames: pd.DataFrame, config: ExtractionConfig,
                tmp: Path, reporter: ProgressReporter, cancel: CancelToken) -> dict:
    """Extract the run's diaPASEF / prm-PASEF frames into ``ms2.parquet`` (module docstring).

    Each frame's points are split among the windows it acquired by 1/K0: a point
    belongs to the first window whose scan range, converted with that frame's
    calibration, contains it; points outside every window are dropped. Without a
    scan -> 1/K0 conversion the windows cannot be told apart, so nothing is
    written and a note says why.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    start = time.perf_counter()
    windows, frame_windows = read_ms2_windows(d, all_frames)
    out = {"kinds": sorted(set(windows["kind"])) if len(windows) else [], "windows": len(windows),
           "frames": 0, "frames_failed": 0, "rows": 0, "notes": []}
    if windows.empty:
        out["notes"].append("no diaPASEF or prm-PASEF frames in this run")
        return out
    convert = getattr(source, "scan_to_mobility", None)
    if convert is None:
        out["notes"].append("frame source cannot convert scans to 1/K0; MS2 windows not extracted")
        return out

    windows = window_mobility(windows, frame_windows, convert)
    pq.write_table(pa.Table.from_pandas(windows, preserve_index=False), tmp / MS2_WINDOWS_FILE,
                   compression="zstd")
    pq.write_table(pa.Table.from_pandas(frame_windows, preserve_index=False), tmp / MS2_FRAMES_FILE,
                   compression="zstd")

    ms2_frames = all_frames[all_frames["MsMsType"].isin(list(MS2_TYPES))]
    n_scans = dict(zip(ms2_frames["Id"].astype(int), ms2_frames["NumScans"].astype(int)))
    by_frame = {int(f): g["window"].to_numpy(np.int64) for f, g in frame_windows.groupby("frame")}
    # Window numbers are 0..n-1 in row order, so they index these directly.
    scan_begin = windows["scan_begin"].to_numpy(float)
    scan_end = windows["scan_end"].to_numpy(float)
    n_windows = len(windows)
    schema = _ms2_schema()
    spill_dir = tmp / "spill_ms2"
    spill_dir.mkdir()
    writers: dict = {}
    width = config.mobility_bin_width
    frame_ids = sorted(f for f in by_frame if f in n_scans)
    timer = StageTimer("ms2", len(frame_ids), reporter)
    timer.update(0, "Reading MS2 frames")
    try:
        for batch_start in range(0, len(frame_ids), FRAME_BATCH):
            cols: list[list[np.ndarray]] = [[], [], [], [], []]
            for frame_id in frame_ids[batch_start:batch_start + FRAME_BATCH]:
                cancel.raise_if_cancelled()
                try:
                    spectrum = source.read_frame(frame_id, n_scans[frame_id])
                except Exception as exc:  # noqa: BLE001 - one bad frame should not lose the run
                    out["frames_failed"] += 1
                    out.setdefault("first_error", f"frame {frame_id}: {type(exc).__name__}: {exc}")
                    continue
                out["frames"] += 1
                if spectrum is None:
                    continue
                mz, intensity, mobility = (np.asarray(a) for a in spectrum)
                wins = by_frame[frame_id]
                edges = np.asarray(convert(frame_id, np.concatenate(
                    [scan_begin[wins], scan_end[wins]])), float)
                lo = np.minimum(edges[:len(wins)], edges[len(wins):])
                hi = np.maximum(edges[:len(wins)], edges[len(wins):])
                free = np.ones(len(mz), dtype=bool)
                for w, a, b in zip(wins, lo, hi):
                    sel = free & (mobility >= a) & (mobility <= b)
                    if not sel.any():
                        continue
                    free &= ~sel
                    cols[0].append(np.full(int(sel.sum()), w, dtype=np.int32))
                    cols[1].append(np.asarray(mz[sel], dtype=np.float64))
                    cols[2].append(np.asarray(intensity[sel], dtype=np.float32))
                    cols[3].append(np.asarray(mobility[sel], dtype=np.float64))
                    cols[4].append(np.full(int(sel.sum()), frame_id, dtype=np.int32))
            if cols[0]:
                win = np.concatenate(cols[0])
                # Contiguous windows share a bucket, so buckets in order are windows in order.
                bucket = win.astype(np.int64) * N_BUCKETS // n_windows
                _spill(bucket, [win, np.concatenate(cols[1]), np.concatenate(cols[2]),
                                _mobility_column(np.concatenate(cols[3]), width, True),
                                np.concatenate(cols[4])], spill_dir, writers, schema)
                out["rows"] += len(win)
            Cache.heartbeat(tmp)
            timer.update(min(batch_start + FRAME_BATCH, len(frame_ids)), f"{out['rows']:,} MS2 points")
    finally:
        for writer, sink in writers.values():
            writer.close()
            sink.close()
    if out["rows"]:
        _finalize(spill_dir, tmp / MS2_FILE, sorted(writers), schema, reporter, cancel,
                  sort_keys=(("window", "ascending"), ("mz", "ascending")),
                  stage="ms2_finalize", message="Sorting MS2 points")
    else:
        out["notes"].append("the MS2 frames held no points inside their windows")
    spill_dir.rmdir()
    out["seconds"] = time.perf_counter() - start
    return out
