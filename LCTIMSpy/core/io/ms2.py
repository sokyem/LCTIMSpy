"""diaPASEF and prm-PASEF MS2 frames: their isolation windows, read from ``analysis.tdf``.

A *window* is one isolation: an m/z range (``IsolationMz`` ± ``IsolationWidth``/2)
over a TIMS scan range. An MS2 frame acquires one or more windows, each in its
own scan range, so a point of the frame belongs to the window whose scan range
(as 1/K0, with that frame's calibration) contains it.

Bruker's tables:

* diaPASEF (``MsMsType`` 9): ``DiaFrameMsMsWindows`` (WindowGroup, ScanNumBegin,
  ScanNumEnd, IsolationMz, IsolationWidth, CollisionEnergy) lists each window
  group's windows; ``DiaFrameMsMsInfo`` (Frame, WindowGroup) says which group a
  frame acquired.
* prm-PASEF (``MsMsType`` 10): ``PrmFrameMsMsInfo`` (Frame, ScanNumBegin,
  ScanNumEnd, IsolationMz, IsolationWidth, CollisionEnergy, Target) has a row per
  target per frame; ``PrmTargets`` (Id, Time, OneOverK0, MonoisotopicMz, Charge,
  Description) describes the targets. A prm window is one distinct isolation of
  one target.

The extracted cache holds three files (written by ``extract.extract_ms2``):
``ms2_windows.parquet`` (one row per window), ``ms2_frames.parquet`` (frame,
window, retention_time: the frames that acquired each window, i.e. its RT axis)
and ``ms2.parquet`` (window, mz, intensity, mobility, frame; sorted by window,
then m/z, so a window's m/z range is a pushdown read).
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..errors import DatasetError
from .bruker import _connect, read_frames
from .paths import validate_d_folder

MS2_TYPES = {9: "dia", 10: "prm"}

WINDOW_COLUMNS = ["window", "kind", "window_group", "isolation_mz", "isolation_width",
                  "isolation_low", "isolation_high", "scan_begin", "scan_end", "collision_energy",
                  "target_id", "target_mz", "target_charge", "target_rt", "target_im", "target_name"]


def ms2_kinds(frames: pd.DataFrame) -> list[str]:
    """Which MS2 acquisition kinds (``dia``, ``prm``) a Frames table contains."""
    present = set(frames["MsMsType"].astype(int).unique()) if len(frames) else set()
    return [kind for t, kind in MS2_TYPES.items() if t in present]


@lru_cache(maxsize=256)
def _has_ms2(path: str, mtime_ns: int) -> bool:
    return bool(ms2_kinds(read_frames(path)))


def has_ms2_frames(source: str | Path) -> bool:
    """True if ``source`` is a ``.d`` with diaPASEF or prm-PASEF frames (cheap: cached
    on the path and ``analysis.tdf``'s mtime). Never raises."""
    try:
        d = Path(source)
        if not d.is_dir():
            return False
        return _has_ms2(str(d), (d / "analysis.tdf").stat().st_mtime_ns)
    except (OSError, DatasetError):
        return False


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def read_ms2_windows(d_path: str | Path, frames: pd.DataFrame | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``(windows, frame_windows)`` of a run's diaPASEF and prm-PASEF frames.

    ``windows`` has WINDOW_COLUMNS (``window`` numbers 0..n-1); ``frame_windows`` has
    one row per (frame, window) acquired, with the frame's retention time in minutes.
    Both are empty when the run has no such frames.
    """
    d = validate_d_folder(d_path)
    frames = read_frames(d) if frames is None else frames
    ms2 = frames[frames["MsMsType"].isin(list(MS2_TYPES))]
    rt = dict(zip(ms2["Id"].astype(int), ms2["Time"].astype(float) / 60.0))
    parts, links = [], []
    try:
        with closing(_connect(d / "analysis.tdf")) as conn:
            have = _tables(conn)
            if 9 in set(ms2["MsMsType"]) and {"DiaFrameMsMsWindows", "DiaFrameMsMsInfo"} <= have:
                w, fw = _dia(conn)
                parts.append(w)
                links.append(fw)
            if 10 in set(ms2["MsMsType"]) and "PrmFrameMsMsInfo" in have:
                w, fw = _prm(conn, "PrmTargets" in have)
                parts.append(w)
                links.append(fw)
    except (sqlite3.DatabaseError, pd.errors.DatabaseError) as exc:
        raise DatasetError(f"Could not read the MS2 window tables of {d}: {exc}") from exc
    if not parts:
        return pd.DataFrame(columns=WINDOW_COLUMNS), pd.DataFrame(columns=["frame", "window", "retention_time"])

    # Number windows 0..n-1 across both kinds; links carry a per-kind key until then.
    windows, frame_windows, offset = [], [], 0
    for w, fw in zip(parts, links):
        w = w.reset_index(drop=True)
        w["window"] = np.arange(offset, offset + len(w))
        fw = fw.merge(w[["_key", "window"]], on="_key")[["frame", "window"]]
        windows.append(w.drop(columns="_key"))
        frame_windows.append(fw)
        offset += len(w)
    windows = pd.concat(windows, ignore_index=True)
    windows["isolation_low"] = windows["isolation_mz"] - windows["isolation_width"] / 2
    windows["isolation_high"] = windows["isolation_mz"] + windows["isolation_width"] / 2
    for col in WINDOW_COLUMNS:
        if col not in windows:
            windows[col] = np.nan
    fw = pd.concat(frame_windows, ignore_index=True)
    fw = fw[fw["frame"].isin(list(rt))].copy()
    fw["retention_time"] = fw["frame"].map(rt).astype(float)
    fw = fw.sort_values(["window", "frame"]).reset_index(drop=True)
    windows = windows[WINDOW_COLUMNS].astype({"window": np.int32, "scan_begin": np.int32,
                                               "scan_end": np.int32})
    return windows, fw.astype({"frame": np.int32, "window": np.int32})


def _dia(conn) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = pd.read_sql_query(
        "SELECT WindowGroup, ScanNumBegin, ScanNumEnd, IsolationMz, IsolationWidth, CollisionEnergy "
        "FROM DiaFrameMsMsWindows ORDER BY WindowGroup, ScanNumBegin", conn)
    info = pd.read_sql_query("SELECT Frame, WindowGroup FROM DiaFrameMsMsInfo", conn)
    w = w.rename(columns={"WindowGroup": "window_group", "ScanNumBegin": "scan_begin",
                          "ScanNumEnd": "scan_end", "IsolationMz": "isolation_mz",
                          "IsolationWidth": "isolation_width", "CollisionEnergy": "collision_energy"})
    w["kind"] = "dia"
    w["_key"] = np.arange(len(w))
    fw = info.rename(columns={"Frame": "frame", "WindowGroup": "window_group"}).merge(
        w[["window_group", "_key"]], on="window_group")[["frame", "_key"]]
    return w, fw


def _prm(conn, with_targets: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    info = pd.read_sql_query(
        "SELECT Frame, ScanNumBegin, ScanNumEnd, IsolationMz, IsolationWidth, CollisionEnergy, Target "
        "FROM PrmFrameMsMsInfo", conn)
    info = info.rename(columns={"Frame": "frame", "ScanNumBegin": "scan_begin", "ScanNumEnd": "scan_end",
                                "IsolationMz": "isolation_mz", "IsolationWidth": "isolation_width",
                                "CollisionEnergy": "collision_energy", "Target": "target_id"})
    key_cols = ["target_id", "scan_begin", "scan_end", "isolation_mz", "isolation_width", "collision_energy"]
    w = info[key_cols].drop_duplicates().sort_values(["target_id", "scan_begin"]).reset_index(drop=True)
    w["_key"] = np.arange(len(w))
    w["kind"] = "prm"
    fw = info.merge(w, on=key_cols)[["frame", "_key"]]
    if with_targets:
        t = pd.read_sql_query("SELECT * FROM PrmTargets", conn)
        cols = {"Id": "target_id", "Time": "target_rt", "OneOverK0": "target_im",
                "MonoisotopicMz": "target_mz", "Charge": "target_charge", "Description": "target_name"}
        t = t[[c for c in cols if c in t.columns]].rename(columns=cols)
        if "target_rt" in t:
            t["target_rt"] = t["target_rt"].astype(float) / 60.0
        w = w.merge(t, on="target_id", how="left")
    return w, fw


def window_mobility(windows: pd.DataFrame, frame_windows: pd.DataFrame, convert) -> pd.DataFrame:
    """``windows`` with ``mobility_low`` / ``mobility_high`` (1/K0), converted from the scan
    range with the calibration of each window's first frame (NaN without ``convert``)."""
    out = windows.copy()
    out["mobility_low"] = np.nan
    out["mobility_high"] = np.nan
    if convert is None or out.empty:
        return out
    first = frame_windows.groupby("window")["frame"].min()
    for i, row in out.iterrows():
        frame = first.get(row["window"])
        if frame is None:
            continue
        a, b = np.asarray(convert(int(frame), np.array([row["scan_begin"], row["scan_end"]], float)))
        out.at[i, "mobility_low"] = float(min(a, b))
        out.at[i, "mobility_high"] = float(max(a, b))
    return out


def windows_for(windows: pd.DataFrame, precursor_mz: float) -> pd.DataFrame:
    """The windows whose isolation range contains ``precursor_mz``."""
    if windows.empty:
        return windows
    m = (windows["isolation_low"] <= precursor_mz) & (windows["isolation_high"] >= precursor_mz)
    return windows[m]
