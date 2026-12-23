"""Reading Bruker timsTOF ``.d`` folders.

Two levels of access:

* **Metadata** (``read_frames``, ``read_dataset_meta``) reads ``analysis.tdf``
  with plain sqlite3. No SDK needed, and fast even on a 50 GB dataset.
* **Spectra** (``open_frame_source``) goes through the TDF-SDK and yields a
  ``FrameSource``. The context manager closes the native handle on exit; the
  legacy code never closed it, so ``.d`` files stayed locked until GC.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from ..errors import DatasetError
from ..results import DatasetMeta
from .paths import validate_d_folder

FRAME_COLUMNS = ("Id", "Time", "Polarity", "MsMsType", "NumScans")

Spectrum = tuple[np.ndarray, np.ndarray, np.ndarray]   # mz, intensity, mobility (1/K0)


def _connect(tdf: Path) -> sqlite3.Connection:
    # Read-only so instrument drives and read-only shares work. sqlite rejects
    # URIs with an authority, so UNC paths fall back to a plain connect.
    try:
        return sqlite3.connect(f"{tdf.as_uri()}?mode=ro", uri=True)
    except (sqlite3.OperationalError, ValueError):
        return sqlite3.connect(str(tdf))


def read_frames(d_path: str | Path) -> pd.DataFrame:
    """The ``Frames`` table: one row per frame with RT in seconds (``Time``)."""
    d = validate_d_folder(d_path)
    try:
        with closing(_connect(d / "analysis.tdf")) as conn:
            return pd.read_sql_query(
                f"SELECT {', '.join(FRAME_COLUMNS)} FROM Frames ORDER BY Id", conn
            )
    except (sqlite3.DatabaseError, pd.errors.DatabaseError) as exc:
        raise DatasetError(f"Could not read the Frames table of {d}: {exc}") from exc


def read_global_metadata(d_path: str | Path) -> dict[str, str]:
    d = validate_d_folder(d_path)
    try:
        with closing(_connect(d / "analysis.tdf")) as conn:
            return dict(conn.execute("SELECT Key, Value FROM GlobalMetadata").fetchall())
    except sqlite3.DatabaseError:
        return {}


def _float_or_none(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_dataset_meta(d_path: str | Path) -> DatasetMeta:
    d = validate_d_folder(d_path)
    frames = read_frames(d)
    if frames.empty:
        raise DatasetError(f"{d} contains no frames.")
    meta = read_global_metadata(d)
    ms1 = frames[frames["MsMsType"] == 0]
    rt = (ms1 if not ms1.empty else frames)["Time"] / 60.0
    return DatasetMeta(
        source_path=str(d),
        name=d.stem,
        n_frames=len(frames),
        n_ms1_frames=len(ms1),
        rt_min=float(rt.min()),
        rt_max=float(rt.max()),
        mz_acq_lower=_float_or_none(meta.get("MzAcqRangeLower")),
        mz_acq_upper=_float_or_none(meta.get("MzAcqRangeUpper")),
        mobility_acq_lower=_float_or_none(meta.get("OneOverK0AcqRangeLower")),
        mobility_acq_upper=_float_or_none(meta.get("OneOverK0AcqRangeUpper")),
        instrument=meta.get("InstrumentName"),
        acquisition_software=meta.get("AcquisitionSoftware"),
        acquisition_datetime=meta.get("AcquisitionDateTime"),
    )


class FrameSource(Protocol):
    """Reads the 3D spectrum of one frame. Implemented by the SDK and by test fakes.

    Optional capabilities, used when present: ``scan_to_mobility(frame_id,
    scans)`` and ``read_pasef_msms(precursor_ids)`` (see ``BrukerFrameSource``).
    """

    def read_frame(self, frame_id: int, num_scans: int) -> Spectrum | None: ...


class BrukerFrameSource:
    def __init__(self, tdf_data):
        self._tdf = tdf_data
        # Reused across frames; grown when a frame needs more.
        self._buf = np.empty(1 << 20, dtype=np.uint32)

    def read_frame(self, frame_id: int, num_scans: int) -> Spectrum | None:
        """All scans of a frame, sorted by (m/z, intensity, 1/K0).

        Replaces pyTDFSDK's ``extract_3d_tdf_spectrum``, which makes two SDK
        calls per scan, re-reads every frame after growing a 128-entry buffer,
        and sorts rows with ``np.unique``; on a network drive the re-read alone
        doubles the I/O. Output is identical.
        """
        from ctypes import POINTER, c_double, c_uint32

        from pyTDFSDK.error import throw_last_timsdata_error

        api, handle = self._tdf.api, self._tdf.handle
        frame_id, num_scans = int(frame_id), int(num_scans)
        while True:
            need = api.tims_read_scans_v2(handle, frame_id, 0, num_scans,
                                          self._buf.ctypes.data_as(POINTER(c_uint32)),
                                          self._buf.nbytes)
            if need == 0:
                throw_last_timsdata_error(api)
            if need <= self._buf.nbytes:
                break
            self._buf = np.empty(need // 4 + 1, dtype=np.uint32)

        # Layout: num_scans peak counts, then per scan its indices, then its intensities.
        counts = self._buf[:num_scans].astype(np.int64)
        total = int(counts.sum())
        if total == 0:
            return None
        before = np.cumsum(counts) - counts
        block = num_scans + 2 * before
        pos = np.repeat(block - before, counts) + np.arange(total)
        indices = self._buf[pos].astype(np.float64)
        intensity = self._buf[pos + np.repeat(counts, counts)]

        mz = np.empty(total, dtype=np.float64)
        if api.tims_index_to_mz(handle, frame_id, indices.ctypes.data_as(POINTER(c_double)),
                                mz.ctypes.data_as(POINTER(c_double)), total) == 0:
            throw_last_timsdata_error(api)
        scan_mobility = self.scan_to_mobility(frame_id, np.arange(num_scans, dtype=np.float64))
        mobility = np.repeat(scan_mobility, counts)

        order = np.lexsort((mobility, intensity, mz))
        return mz[order], intensity[order], mobility[order]

    def scan_to_mobility(self, frame_id: int, scans: np.ndarray) -> np.ndarray:
        """TIMS scan numbers -> 1/K0 (V·s/cm²), with this dataset's calibration."""
        from pyTDFSDK.tims import tims_scannum_to_oneoverk0

        scans = np.asarray(scans, dtype=np.float64)
        if scans.size == 0:
            return scans
        return np.asarray(tims_scannum_to_oneoverk0(self._tdf.api, self._tdf.handle,
                                                    int(frame_id), scans), dtype=np.float64)

    def read_pasef_msms(self, precursor_ids: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
        """Bruker-centroided MS/MS spectrum per PASEF precursor (frames summed by the SDK)."""
        # Called directly rather than through pyTDFSDK: its _v2 wrapper passes a
        # callback of the wrong ctypes type ("argument 4: expected CFunctionType
        # instance"), and both wrappers copy every peak through a Python list.
        from ctypes import POINTER, c_int64

        from pyTDFSDK.ctypes_data_structures import MSMS_SPECTRUM_FUNCTOR
        from pyTDFSDK.error import throw_last_timsdata_error

        api = self._tdf.api
        ids = np.asarray(precursor_ids, dtype=np.int64)
        result: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        @MSMS_SPECTRUM_FUNCTOR
        def on_spectrum(precursor_id, num_peaks, mz_values, area_values):
            # The SDK owns these buffers only for the duration of the call.
            result[int(precursor_id)] = (
                np.ctypeslib.as_array(mz_values, (num_peaks,)).astype(np.float64),
                np.ctypeslib.as_array(area_values, (num_peaks,)).astype(np.float64),
            ) if num_peaks else (np.empty(0), np.empty(0))

        if api.tims_read_pasef_msms(self._tdf.handle, ids.ctypes.data_as(POINTER(c_int64)),
                                    len(ids), on_spectrum) == 0:
            throw_last_timsdata_error(api)
        return result

    def close(self) -> None:
        tdf = self._tdf
        if getattr(tdf, "handle", None) is not None:
            tdf.api.tims_close(tdf.handle)
            # TdfData.__del__ closes again if handle is set; clear it so it won't.
            tdf.handle = None


@contextmanager
def open_frame_source(d_path: str | Path) -> Iterator[BrukerFrameSource]:
    """Open a ``.d`` through the TDF-SDK. Raises SdkUnavailableError without it."""
    from ..sdk import load_sdk

    d = validate_d_folder(d_path)
    sdk = load_sdk()
    from pyTDFSDK.classes import TdfData
    from pyTDFSDK.ctypes_data_structures import PressureCompensationStrategy

    try:
        tdf = TdfData(
            bruker_d_folder_name=str(d),
            tdf_sdk=sdk,
            pressure_compensation_strategy=PressureCompensationStrategy.PerFramePressureCompensation,
        )
    except Exception as exc:
        raise DatasetError(f"TDF-SDK could not open {d}: {exc}") from exc
    source = BrukerFrameSource(tdf)
    try:
        yield source
    finally:
        source.close()
