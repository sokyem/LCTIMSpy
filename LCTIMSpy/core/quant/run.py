"""Auto-pick and integrate many peak sets: used by the worker, the CLI and the server."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from ..project.model import Project, ProjectError, split_peakset_key
from .integrate import autopick, integrate_peakset, load_peaksets


@dataclass
class QuantRun:
    picked: dict[str, list[dict]] = field(default_factory=dict)   # key -> new peaks (auto-pick)
    results: list[dict] = field(default_factory=list)              # PeaksetResult.to_dict()
    skipped: list[dict] = field(default_factory=list)              # {key, reason}

    def to_dict(self) -> dict:
        return {"picked": self.picked, "results": self.results, "skipped": self.skipped}


def quantify(project: Project, keys: list[str], cache, entry_for: Callable[[str], object | None],
             pick: bool = False, cancel=None, progress: Callable[[int, int, str], None] | None = None
             ) -> QuantRun:
    """Auto-pick (if ``pick``) and integrate each peak set of ``keys``.

    ``entry_for(dataset_id)`` gives a replicate's cache entry. Auto-picked
    peaks are written into ``project`` (pass a copy if it is shared) and
    returned in ``picked``; peak sets with no peaks are skipped.
    """
    reps = {r.id: r for r in project.replicates}
    out = QuantRun()
    by_rep: dict[str, list[str]] = {}
    for key in keys:
        by_rep.setdefault(split_peakset_key(key)[2], []).append(key)
    done = 0
    for rid, rkeys in by_rep.items():
        rep = reps.get(rid)
        entry = entry_for(rep.dataset_id) if rep else None
        if entry is None:
            out.skipped += [{"key": k, "reason": "replicate not extracted"} for k in rkeys]
            done += len(rkeys)
            continue
        try:
            data = load_peaksets(cache, entry, project, rkeys)     # one read per replicate
        except ProjectError as exc:
            out.skipped += [{"key": k, "reason": str(exc)} for k in rkeys]
            done += len(rkeys)
            continue
        for key in rkeys:
            if cancel is not None:
                cancel.raise_if_cancelled()
            if progress is not None:
                progress(done, len(keys), key)
            done += 1
            _one(project, key, data, entry, pick, out)
    if progress is not None:
        progress(len(keys), len(keys), "")
    return out


def _one(project, key, data, entry, pick, out: QuantRun) -> None:
    try:
        if pick:
            peaks = autopick(project, key, data)
            project.peaksets[key] = peaks
            out.picked[key] = [asdict(k) for k in peaks]
        if not project.peaksets.get(key):
            out.skipped.append({"key": key, "reason": "no peaks"})
            return
        out.results.append(integrate_peakset(project, key, data, entry.key).to_dict())
    except ProjectError as exc:
        out.skipped.append({"key": key, "reason": str(exc)})
