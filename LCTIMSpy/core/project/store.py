"""The open project: edits with undo/redo, autosave, saving, and integration results.

One ``ProjectService`` holds at most one open document. Every edit is a list of
ops (``ops.apply_ops``) sent against a revision number: an edit based on an
older revision than the live one is refused (``RevisionConflict``), so two
windows can never silently overwrite each other. Each accepted edit is one undo
step.

Files, for ``study.lctims``::

    study.lctims                     the document (JSON, written atomically)
    study.lctims.data/results_*.parquet   integration results, saved with it
    study.lctims.data/autosave.json  the unsaved state, written shortly after each edit

An unsaved new project autosaves to ``<state_dir>/projects/untitled.autosave.json``.
Opening a file whose autosave is newer reports ``recoverable``; open it again
with ``recover=True`` to continue from the autosave.

Results are kept per peak set with the fingerprint of their inputs
(``quant.peakset_hash``); a result whose fingerprint no longer matches the
document (a peak moved, a setting changed) is stale and is not reported.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .io import SUFFIX, load_project, save_project
from .model import Project, ProjectError, from_dict, new_id, to_dict
from .ops import OpError, apply_ops

AUTOSAVE_DELAY_S = 1.0
MAX_UNDO = 200
MAX_RECENT = 10


class RevisionConflict(ProjectError):
    def __init__(self, live: int):
        super().__init__(f"the project changed (now at revision {live}); reload and retry")
        self.live = live


class NoProject(ProjectError):
    def __init__(self):
        super().__init__("no project is open")


def data_dir_for(path: Path) -> Path:
    return path.with_name(path.name + ".data")


class ProjectService:
    def __init__(self, state_dir: Path, entry_for: Callable[[str], object | None] | None = None,
                 cache=None, on_change: Callable[[str, dict], None] | None = None):
        """``entry_for(dataset_id)`` gives a replicate's cache entry (None if not extracted)."""
        self.state_dir = Path(state_dir)
        self.entry_for = entry_for or (lambda _ds: None)
        self.cache = cache
        self.on_change = on_change or (lambda _kind, _data: None)
        self._lock = threading.RLock()
        self._timer: threading.Timer | None = None
        self._reset(None, None)

    def _reset(self, project: Project | None, path: Path | None) -> None:
        self.project = project
        self.path = path
        self.rev = 0
        self.saved_rev = 0
        self.undo_stack: list[dict] = []
        self.redo_stack: list[dict] = []
        self.results: dict[str, dict] = {}
        # Site analyses (core.quant.sites) per group id, each with the ``hash`` of its inputs.
        self.sites: dict[str, dict] = {}

    # ---- state ----------------------------------------------------------------------------

    def require(self) -> Project:
        if self.project is None:
            raise NoProject()
        return self.project

    @property
    def dirty(self) -> bool:
        return self.project is not None and self.rev != self.saved_rev

    def status(self) -> dict:
        with self._lock:
            return {
                "open": self.project is not None,
                "rev": self.rev,
                "path": str(self.path) if self.path else None,
                "name": self.project.name if self.project else None,
                "dirty": self.dirty,
                "can_undo": bool(self.undo_stack), "can_redo": bool(self.redo_stack),
                "undo_label": self.undo_stack[-1]["label"] if self.undo_stack else None,
                "redo_label": self.redo_stack[-1]["label"] if self.redo_stack else None,
            }

    def snapshot(self) -> dict:
        with self._lock:
            return {**self.status(), "project": to_dict(self.project) if self.project else None}

    # ---- open / new / save / close ---------------------------------------------------------

    def new(self, name: str = "Untitled") -> dict:
        with self._lock:
            self._cancel_autosave()
            self._reset(Project(new_id("proj"), name or "Untitled"), None)
            self._changed("project_opened")
            return self.snapshot()

    def adopt(self, project: Project, label: str = "Imported") -> dict:
        """Open an in-memory document (an import) as a new, unsaved project."""
        with self._lock:
            self._cancel_autosave()
            self._reset(project, None)
            self.saved_rev = -1          # not saved anywhere yet
            self._changed("project_opened")
            self._schedule_autosave()
            return self.snapshot()

    def autosave_path(self, path: Path | None = None) -> Path:
        path = path if path is not None else self.path
        if path is None:
            return self.state_dir / "projects" / "untitled.autosave.json"
        return data_dir_for(path) / "autosave.json"

    def recoverable(self, path: Path) -> bool:
        auto = self.autosave_path(path)
        return auto.is_file() and (not path.is_file() or auto.stat().st_mtime > path.stat().st_mtime)

    def open(self, path: str | Path, recover: bool = False) -> dict:
        path = Path(path)
        if path.suffix != SUFFIX:
            raise ProjectError(f"a project file ends in {SUFFIX}")
        with self._lock:
            if recover and self.recoverable(path):
                data = json.loads(self.autosave_path(path).read_text(encoding="utf-8"))
                project = from_dict(data["project"])
                recovered = True
            else:
                project = load_project(path)
                recovered = False
            self._cancel_autosave()
            self._reset(project, path)
            self.results = _load_results(data_dir_for(path))
            self.sites = _load_sites(data_dir_for(path))
            if recovered:
                self.saved_rev = -1
            self._remember(path)
            self._changed("project_opened")
            return {**self.snapshot(), "recovered": recovered,
                    "recoverable": not recovered and self.recoverable(path)}

    def open_untitled_autosave(self) -> dict | None:
        auto = self.autosave_path(None)
        if not auto.is_file():
            return None
        data = json.loads(auto.read_text(encoding="utf-8"))
        return self.adopt(from_dict(data["project"]), "Recovered")

    def save(self, path: str | Path | None = None) -> dict:
        with self._lock:
            project = self.require()
            target = Path(path) if path else self.path
            if target is None:
                raise ProjectError("choose where to save the project")
            old_auto = self.autosave_path()
            target = save_project(project, target)
            _save_results(data_dir_for(target), self.results)
            _save_sites(data_dir_for(target), self.sites)
            self._cancel_autosave()
            old_auto.unlink(missing_ok=True)
            self.path = target
            self.autosave_path().unlink(missing_ok=True)
            self.saved_rev = self.rev
            self._remember(target)
            self._changed("project_saved")
            return self.status()

    def close(self, discard: bool = False) -> dict:
        with self._lock:
            if self.dirty and not discard:
                raise ProjectError("the project has unsaved changes")
            self._cancel_autosave()
            if self.project is not None and discard:
                self.autosave_path().unlink(missing_ok=True)
            self._reset(None, None)
            self._changed("project_closed")
            return self.status()

    # ---- edits ------------------------------------------------------------------------------

    def apply(self, base_rev: int, ops: list[dict], label: str | None = None) -> dict:
        with self._lock:
            project = self.require()
            if base_rev != self.rev:
                raise RevisionConflict(self.rev)
            inverse = apply_ops(project, ops)
            self.undo_stack.append({"label": label or _label(ops), "ops": ops, "inverse": inverse})
            del self.undo_stack[:-MAX_UNDO]
            self.redo_stack.clear()
            return self._bump(ops)

    def undo(self) -> dict:
        return self._step(self.undo_stack, self.redo_stack)

    def redo(self) -> dict:
        return self._step(self.redo_stack, self.undo_stack, forward=True)

    def _step(self, source: list, target: list, forward: bool = False) -> dict:
        with self._lock:
            project = self.require()
            if not source:
                raise OpError("nothing to " + ("redo" if forward else "undo"))
            step = source.pop()
            ops = step["ops"] if forward else step["inverse"]
            try:
                inverse = apply_ops(project, ops)
            except ProjectError:
                source.append(step)
                raise
            if forward:
                step = {**step, "inverse": inverse}
            else:
                step = {**step, "ops": inverse}
            target.append(step)
            return self._bump(ops)

    def _bump(self, ops: list[dict]) -> dict:
        self.rev += 1
        self._schedule_autosave()
        out = {**self.status(), "ops": ops}
        self._changed("project", {"rev": self.rev})
        return out

    # ---- results ------------------------------------------------------------------------------

    def entry_key(self, replicate_id: str) -> str | None:
        rep = next((r for r in self.require().replicates if r.id == replicate_id), None)
        entry = self.entry_for(rep.dataset_id) if rep else None
        return getattr(entry, "key", None)

    def fresh_results(self) -> dict[str, dict]:
        """The results whose fingerprint still matches the document."""
        from ..quant.integrate import peakset_hash
        from ..quant.stats import replicate_of

        with self._lock:
            project = self.require()
            out = {}
            keys_now = set(project.peaksets)
            entry_keys = _Memo(self.entry_key)       # one cache lookup per replicate
            for key, res in self.results.items():
                if key not in keys_now:
                    continue
                ek = entry_keys(replicate_of(key))
                try:
                    if ek is not None and res["hash"] == peakset_hash(project, key, ek):
                        out[key] = res
                except ProjectError:
                    continue
            return out

    def stale_keys(self, keys: list[str]) -> list[str]:
        """Those of ``keys`` that have peaks but no up-to-date results."""
        fresh = self.fresh_results()
        with self._lock:
            project = self.require()
            return [k for k in keys if project.peaksets.get(k) and k not in fresh]

    def merge_results(self, results: list[dict]) -> int:
        """Keep the results that still match the document; returns how many."""
        from ..quant.integrate import peakset_hash
        from ..quant.stats import replicate_of

        with self._lock:
            project = self.require()
            kept = 0
            entry_keys = _Memo(self.entry_key)
            for res in results:
                key = res["key"]
                if key not in project.peaksets:
                    continue
                ek = entry_keys(replicate_of(key))
                if ek is not None and res["hash"] == peakset_hash(project, key, ek):
                    self.results[key] = res
                    kept += 1
            if kept:
                self._changed("project_results", {"rev": self.rev, "n": kept})
            return kept

    # ---- site analyses (core.quant.sites) ---------------------------------------------------

    def _site_hash(self, project: Project, group_id: str, settings: dict) -> str | None:
        from ..quant.sites import SiteConfig, group_hash

        group = next((g for g in project.groups if g.id == group_id), None)
        if group is None:
            return None
        keys = {r.id: self.entry_key(r.id) for r in project.replicates}
        cid = {r.id: getattr(self.entry_for(r.cid_dataset_id), "key", None)
               for r in project.replicates if r.cid_dataset_id}
        return group_hash(project, group, keys, SiteConfig().with_overrides(settings), cid)

    def merge_sites(self, results: list[dict]) -> int:
        """Keep the site results whose inputs still match the document; returns how many."""
        with self._lock:
            project = self.require()
            kept = 0
            for res in results:
                if res.get("hash") and res["hash"] == self._site_hash(project, res["group_id"],
                                                                      res.get("settings") or {}):
                    self.sites[res["group_id"]] = res
                    kept += 1
            if kept:
                self._changed("project_sites", {"rev": self.rev, "n": kept})
            return kept

    def site_result(self, group_id: str) -> dict | None:
        """The stored result with ``stale`` (an input changed since it was computed)."""
        with self._lock:
            res = self.sites.get(group_id)
            if res is None:
                return None
            now = self._site_hash(self.require(), group_id, res.get("settings") or {})
            return {**res, "stale": now != res.get("hash"), "missing": now is None}

    def working_copy(self) -> tuple[Project, int]:
        """A private copy of the document (for long computations) and its revision."""
        with self._lock:
            return from_dict(to_dict(self.require())), self.rev

    def apply_picked(self, picked: dict[str, list[dict]], base: dict[str, list[dict] | None]
                     ) -> dict | None:
        """Replace auto-picked peak sets as one undo step -- only those not edited
        since the pick started (their peaks still equal ``base``)."""
        with self._lock:
            project = self.require()
            from dataclasses import asdict

            ops = []
            for key, peaks in picked.items():
                now = project.peaksets.get(key)
                now_json = None if now is None else [asdict(k) for k in now]
                if now_json == base.get(key) and now_json != peaks:
                    ops.append({"op": "set_peaks", "key": key, "peaks": peaks})
            if not ops:
                return None
            return self.apply(self.rev, ops, f"Auto-pick peaks ({len(ops)})")

    def quantify(self, keys: list[str] | None = None, pick: bool = False) -> dict:
        """Auto-pick and/or integrate in this process (for small scopes; a worker
        job does the whole project)."""
        from dataclasses import asdict

        from ..quant.run import quantify
        from ..quant.stats import keys_for

        copy, _ = self.working_copy()
        keys = keys if keys is not None else keys_for(copy)
        base = {k: (None if copy.peaksets.get(k) is None else [asdict(p) for p in copy.peaksets[k]])
                for k in keys}
        run = quantify(copy, keys, self.cache, self.entry_for, pick=pick)
        applied = self.apply_picked(run.picked, base) if pick else None
        kept = self.merge_results(run.results)
        return {"rev": self.rev, "picked": len(run.picked), "integrated": kept,
                "skipped": run.skipped, "ops": applied["ops"] if applied else []}

    # ---- autosave and recent files -----------------------------------------------------------

    def _schedule_autosave(self) -> None:
        self._cancel_autosave()
        self._timer = threading.Timer(AUTOSAVE_DELAY_S, self.flush_autosave)
        self._timer.daemon = True
        self._timer.start()

    def _cancel_autosave(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def flush_autosave(self) -> Path | None:
        with self._lock:
            self._timer = None
            if self.project is None or not self.dirty:
                return None
            target = self.autosave_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".tmp")
            tmp.write_text(json.dumps({"saved": time.time(), "rev": self.rev,
                                       "path": str(self.path) if self.path else None,
                                       "project": to_dict(self.project)}), encoding="utf-8")
            os.replace(tmp, target)
            return target

    def _recent_file(self) -> Path:
        return self.state_dir / "recent_projects.json"

    def recent(self) -> list[dict]:
        try:
            paths = json.loads(self._recent_file().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [{"path": p, "name": Path(p).stem, "exists": Path(p).is_file()} for p in paths]

    def _remember(self, path: Path) -> None:
        paths = [p["path"] for p in self.recent() if p["path"] != str(path)]
        f = self._recent_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps([str(path), *paths][:MAX_RECENT]), encoding="utf-8")

    def _changed(self, kind: str, data: dict | None = None) -> None:
        try:
            self.on_change(kind, data or {"rev": self.rev})
        except Exception:  # noqa: BLE001 - a listener must not break an edit
            pass


class _Memo:
    def __init__(self, fn):
        self.fn, self.seen = fn, {}

    def __call__(self, arg):
        if arg not in self.seen:
            self.seen[arg] = self.fn(arg)
        return self.seen[arg]


def _label(ops: list[dict]) -> str:
    first = ops[0]
    kind = first.get("op")
    if kind == "set":
        text = f"Set {first.get('field')}"
    elif kind == "insert":
        text = f"Add {first.get('kind')}"
    elif kind == "remove":
        text = "Delete"
    elif kind == "set_peaks":
        text = "Change peaks"
    elif kind == "settings":
        text = "Change settings"
    else:
        text = kind.capitalize()
    return text + (f" (+{len(ops) - 1})" if len(ops) > 1 else "")


# ---- results on disk ------------------------------------------------------------------------

def _save_results(folder: Path, results: dict[str, dict]) -> None:
    import pandas as pd

    folder.mkdir(parents=True, exist_ok=True)
    for part in ("precursors", "transitions"):
        rows = [{**r, "peakset_key": key, "peakset_hash": res["hash"]}
                for key, res in results.items() for r in res[part]]
        target = folder / f"results_{part}.parquet"
        if not rows:
            target.unlink(missing_ok=True)
            continue
        tmp = target.with_name(target.name + ".tmp")
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        os.replace(tmp, target)


def _save_sites(folder: Path, sites: dict[str, dict]) -> None:
    target = folder / "sites.json"
    if not sites:
        target.unlink(missing_ok=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(sites), encoding="utf-8")
    os.replace(tmp, target)


def _load_sites(folder: Path) -> dict[str, dict]:
    try:
        data = json.loads((folder / "sites.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_results(folder: Path) -> dict[str, dict]:
    import pandas as pd

    out: dict[str, dict] = {}
    for part in ("precursors", "transitions"):
        f = folder / f"results_{part}.parquet"
        if not f.is_file():
            continue
        try:
            df = pd.read_parquet(f)
        except (OSError, ValueError):
            continue
        for (key, h), sub in df.groupby(["peakset_key", "peakset_hash"], sort=False):
            res = out.setdefault(key, {"key": key, "hash": h, "precursors": [], "transitions": []})
            res[part] = sub.drop(columns=["peakset_key", "peakset_hash"]).to_dict("records")
    return out
