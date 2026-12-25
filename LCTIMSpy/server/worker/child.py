"""Worker process entry point: ``python -m LCTIMSpy.server.worker.child '<spec json>'``.

Under PyInstaller there is no ``python.exe``, so the frozen app re-invokes itself
as ``LCTIMSpy.exe --lctims-worker '<spec json>'`` and dispatches here before any
heavy import.

Spec kinds:
    {"kind": "extract", "path", "cache_dir", "config", "force"}
    {"kind": "copy", "src", "dest_root"}
    {"kind": "discover", "cache_dir", "cache_key", "out_dir", ...}
    {"kind": "integrate", "cache_dir", "payload", "out"}  (payload: a JSON file, see run_integrate)
Every spec may carry "cancel_file" and "parent_pid" (see watch_for_cancel).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

from .protocol import encode

PROGRESS_INTERVAL_S = 0.2
CANCEL_POLL_S = 0.2
COPY_CHUNK = 8 * 1024 * 1024


def emit(kind: str, **data) -> None:
    sys.stdout.write(encode(kind, **data) + "\n")
    sys.stdout.flush()


class ThrottledReporter:
    """Forward progress at most every PROGRESS_INTERVAL_S, plus stage starts and ends."""

    def __init__(self):
        self._last = 0.0
        self._stage = None

    def __call__(self, event) -> None:
        now = time.monotonic()
        boundary = event.stage != self._stage or event.done >= event.total or event.done == 0
        if not boundary and now - self._last < PROGRESS_INTERVAL_S:
            return
        self._stage, self._last = event.stage, now
        emit("progress", stage=event.stage, done=event.done, total=event.total,
             rate=event.rate, eta_s=event.eta_s, message=event.message)


def _parent_alive_check(pid: int | None):
    """A zero-cost probe for "is the server still running?"."""
    if not pid:
        return lambda: True
    if os.name == "nt":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        SYNCHRONIZE, WAIT_OBJECT_0 = 0x00100000, 0
        # Holding the handle pins the process object, so pid reuse cannot fool us.
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, pid)
        if not handle:
            return lambda: False
        return lambda: kernel32.WaitForSingleObject(handle, 0) != WAIT_OBJECT_0
    original = os.getppid()
    return lambda: os.getppid() == original


def watch_for_cancel(token, cancel_file: str | None, parent_pid: int | None) -> threading.Thread:
    """Cancel when the server creates ``cancel_file`` or the server process exits.

    Deliberately not a blocking read on stdin: on Windows, while a synchronous
    read is pending on a pipe, loading a DLL whose C runtime inspects the
    standard handles blocks -- ``import numpy`` hangs, and so could the Bruker
    library. Polling a file and a process handle never blocks.
    """
    parent_alive = _parent_alive_check(parent_pid)
    flag = Path(cancel_file) if cancel_file else None

    def run():
        while not token.cancelled:
            if (flag is not None and flag.exists()) or not parent_alive():
                token.cancel()
                return
            time.sleep(CANCEL_POLL_S)

    t = threading.Thread(target=run, name="cancel-watch", daemon=True)
    t.start()
    return t


def _frame_source(spec: dict):
    """Test hook: a fake frame source, honoured only when LCTIMSPY_TESTING=1."""
    target = spec.get("frame_source")
    if not target:
        return None
    if os.environ.get("LCTIMSPY_TESTING") != "1":
        raise RuntimeError("frame_source overrides are only allowed when LCTIMSPY_TESTING=1")
    import importlib

    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)(**spec.get("frame_source_kwargs", {}))


def run_extract(spec: dict, token) -> dict:
    from ...core.config import ExtractionConfig
    from ...core.io.cache import Cache
    from ...core.io.extract import extract_to_cache

    entry = extract_to_cache(
        spec["path"],
        ExtractionConfig.from_dict(spec.get("config") or {}),
        cache=Cache(spec.get("cache_dir")),
        force=bool(spec.get("force")),
        reporter=ThrottledReporter(),
        cancel=token,
        frame_source=_frame_source(spec),
        on_temp_dir=announce_temp_dir,
    )
    return {"key": entry.key, "rows": entry.rows, "bytes": entry.bytes, "stats": entry.stats}


def announce_temp_dir(path: Path) -> None:
    """Tell the server where partial output lives, so it can remove it if it must kill us."""
    emit("log", message=f"writing to {path}", temp_dir=str(path))


def run_copy(spec: dict, token) -> dict:
    """Copy a .d folder to local scratch; atomic, resumable only by restarting."""
    from ...core.io.paths import validate_d_folder
    from ...core.progress import StageTimer

    src = validate_d_folder(spec["src"])
    dest_root = Path(spec["dest_root"])
    dest_root.mkdir(parents=True, exist_ok=True)
    final = dest_root / src.name
    files = [p for p in src.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)

    if final.exists() and _same_tree(src, final, files):
        return {"path": str(final), "bytes": total, "skipped": True}

    tmp = dest_root / f"{src.name}.tmp-{uuid.uuid4().hex[:8]}"
    announce_temp_dir(tmp)
    timer = StageTimer("copy", total, ThrottledReporter())
    done = 0
    try:
        for f in files:
            target = tmp / f.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "rb") as fin, open(target, "wb") as fout:
                while chunk := fin.read(COPY_CHUNK):
                    token.raise_if_cancelled()
                    fout.write(chunk)
                    done += len(chunk)
                    timer.update(done, f.name)
            shutil.copystat(f, target)
        timer.update(total)
        if final.exists():
            shutil.rmtree(final)
        os.replace(tmp, final)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return {"path": str(final), "bytes": total, "skipped": False}


def _same_tree(src: Path, dest: Path, files: list[Path]) -> bool:
    for f in files:
        other = dest / f.relative_to(src)
        if not other.is_file():
            return False
        a, b = f.stat(), other.stat()
        if a.st_size != b.st_size or abs(a.st_mtime - b.st_mtime) > 2:
            return False
    return True


def run_discover(spec: dict, token) -> dict:
    """Untargeted isomer discovery on a cached dataset (cache only: no SDK needed)."""
    from ...core.errors import CacheError
    from ...core.io.cache import Cache
    from ...discovery.pipeline import DiscoveryConfig, run_discovery

    cache = Cache(spec.get("cache_dir"))
    entry = cache.get(spec["cache_key"])
    if entry is None:
        raise CacheError("the dataset's extraction is no longer in the cache; extract it again")
    out_dir = Path(spec["out_dir"])
    announce_temp_dir(out_dir)
    cid_entry = None
    if spec.get("cid_cache_key"):
        cid_entry = cache.get(spec["cid_cache_key"])
        if cid_entry is None:
            raise CacheError("the CID-TIMS dataset's extraction is no longer in the cache")
    meta = run_discovery(cache, entry, out_dir, psm_path=spec.get("psm_path"),
                         psm_engine=spec.get("psm_engine"),
                         cfg=DiscoveryConfig().with_overrides(spec.get("overrides")),
                         reporter=ThrottledReporter(), cancel=token,
                         dataset_name=spec.get("dataset_name"),
                         denovo_path=spec.get("denovo_path"),
                         denovo_engine=spec.get("denovo_engine"),
                         cid_entry=cid_entry, cid_dataset_id=spec.get("cid_dataset_id"))
    return {"run_id": out_dir.name, "counts": meta["counts"], "notes": meta["notes"]}


def run_discover_cid(spec: dict, token) -> dict:
    """CID-TIMS confirmation on a saved discovery run (cache only)."""
    from ...core.errors import CacheError
    from ...core.io.cache import Cache
    from ...discovery.pipeline import DiscoveryConfig, attach_cid

    cache = Cache(spec.get("cache_dir"))
    cid_entry = cache.get(spec["cid_cache_key"])
    if cid_entry is None:
        raise CacheError("the CID-TIMS dataset's extraction is no longer in the cache")
    run_dir = Path(spec["run_dir"])
    cfg = DiscoveryConfig().with_overrides(spec.get("overrides")).cid
    meta = attach_cid(run_dir, cache, cid_entry, spec.get("cid_dataset_id"), cfg,
                      reporter=ThrottledReporter())
    return {"run_id": run_dir.name, "verdicts": meta["cid_tims"]["verdicts"]}


def run_integrate(spec: dict, token) -> dict:
    """Auto-pick and/or integrate a project's peak sets (cache only: no SDK needed).

    The payload file holds ``{"project": <document>, "keys": [...],
    "entries": {dataset_id: cache key}, "pick": bool}``: a project can be far
    larger than a command line. The result (``QuantRun.to_dict()``) is written
    to ``out``; the server merges whatever still matches the document.
    """
    from ...core.io.cache import Cache
    from ...core.progress import StageTimer
    from ...core.project.model import from_dict
    from ...core.quant.run import quantify

    payload = json.loads(Path(spec["payload"]).read_text(encoding="utf-8"))
    cache = Cache(spec.get("cache_dir"))
    keys = payload["entries"]
    entries = {ds: cache.get(k, touch=False) for ds, k in keys.items()}
    project = from_dict(payload["project"])
    timer = StageTimer("integrate", len(payload["keys"]), ThrottledReporter())
    run = quantify(project, payload["keys"], cache, entries.get, pick=bool(payload.get("pick")),
                   cancel=token, progress=lambda done, total, key: timer.update(done, key))
    out = Path(spec["out"])
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    os.replace(tmp, out)
    return {"out": str(out), "picked": len(run.picked), "integrated": len(run.results),
            "skipped": len(run.skipped)}


def run_isoforms(spec: dict, token) -> dict:
    """Sequence -> Asn/Asp family -> every peak in the project's runs (cache only)."""
    from ...core.errors import CacheError
    from ...core.io.cache import Cache
    from ...core.quant.isoforms import IsoformConfig, preview

    cache = Cache(spec.get("cache_dir"))
    runs = []
    for ds, key in spec["runs"]:
        entry = cache.get(key)
        if entry is None:
            raise CacheError(f"the extraction of dataset {ds} is no longer in the cache")
        runs.append((ds, entry))
    cfg = IsoformConfig().with_overrides(spec.get("overrides"))
    out = preview(cache, runs, spec["lines"], spec["charges"], cfg, reporter=ThrottledReporter())
    out["preview_id"] = spec["preview_id"]
    from ...discovery.pipeline import to_jsonable

    out = to_jsonable(out)                  # NaN -> null: the server serves it as JSON
    Path(spec["out"]).write_text(json.dumps(out), encoding="utf-8")
    groups = [g for s in out["sequences"] for g in s["groups"]]
    return {"preview_id": spec["preview_id"], "sequences": len(out["sequences"]),
            "groups": len(groups), "peaks": sum(len(g["peaks"]) for g in groups)}


def run_sites(spec: dict, token) -> dict:
    """MS/MS similarity and site localisation for project groups (cache only).

    The payload holds ``{"project": <document>, "groups": {group id: SiteConfig dict},
    "entries": {dataset_id: cache key}}``; results go to ``out`` with each group's input
    ``hash``, and the server keeps those that still match the document.
    """
    import time

    from ...core.io.cache import Cache
    from ...core.progress import ProgressEvent
    from ...core.project.model import from_dict
    from ...core.quant.sites import SiteConfig, compare_group, family_seen, group_hash
    from ...discovery.pipeline import to_jsonable

    payload = json.loads(Path(spec["payload"]).read_text(encoding="utf-8"))
    project = from_dict(payload["project"])
    cache = Cache(spec.get("cache_dir"))
    entries = {ds: cache.get(key) for ds, key in payload["entries"].items()}
    runs = [(r, entries.get(r.dataset_id)) for r in project.replicates]
    entry_keys = {r.id: payload["entries"].get(r.dataset_id) for r in project.replicates}
    cid_keys = {r.id: payload["entries"].get(r.cid_dataset_id) for r in project.replicates
                if r.cid_dataset_id}
    cid_runs = {r.id: (r.cid_dataset_id, entries.get(r.cid_dataset_id))
                for r in project.replicates if r.cid_dataset_id and not r.excluded}
    report = ThrottledReporter()
    results = []
    todo = list(payload["groups"].items())
    for i, (gid, cfg_dict) in enumerate(todo):
        token.raise_if_cancelled()
        group = next(g for g in project.groups if g.id == gid)
        report(ProgressEvent("sites", i, len(todo), group.label))
        cfg = SiteConfig().with_overrides(cfg_dict)
        res = compare_group(project, group, runs, cache, cfg, family_seen(project, group),
                            cid_runs)
        res["hash"] = group_hash(project, group, entry_keys, cfg, cid_keys)
        res["settings"] = cfg_dict
        res["computed"] = time.time()
        results.append(to_jsonable(res))
    report(ProgressEvent("sites", len(todo), len(todo), "done"))
    Path(spec["out"]).write_text(json.dumps({"results": results}), encoding="utf-8")
    return {"groups": len(results)}


RUNNERS = {"extract": run_extract, "copy": run_copy, "discover": run_discover,
           "discover-cid": run_discover_cid, "integrate": run_integrate,
           "isoforms": run_isoforms, "sites": run_sites}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except (AttributeError, ValueError):
        pass
    from ...core.errors import CancelledError, LCTIMSError
    from ...core.progress import CancelToken

    try:
        spec = json.loads(argv[0])
        runner = RUNNERS[spec["kind"]]
    except (IndexError, ValueError, KeyError) as exc:
        emit("error", error="BadSpec", message=f"invalid worker spec: {exc}", remediation=None)
        return 2

    token = CancelToken()
    watch_for_cancel(token, spec.get("cancel_file"), spec.get("parent_pid"))
    try:
        result = runner(spec, token)
    except (CancelledError, KeyboardInterrupt):
        emit("cancelled")
        return 0
    except LCTIMSError as exc:
        emit("error", error=type(exc).__name__, message=str(exc),
             remediation=getattr(exc, "remediation", None))
        return 1
    except Exception as exc:  # report, don't traceback into the void
        emit("error", error=type(exc).__name__, message=str(exc), remediation=None)
        return 1
    emit("result", **result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
