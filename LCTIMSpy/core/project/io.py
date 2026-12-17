"""Reading and writing ``*.lctims`` project files (JSON, written atomically)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .model import Project, ProjectError, from_dict, to_dict, validate

SUFFIX = ".lctims"


def save_project(project: Project, path: str | Path) -> Path:
    """Write ``project`` to ``path`` (a temporary file, then a rename: never half-written)."""
    errors = validate(project)
    if errors:
        raise ProjectError("not saved: " + "; ".join(errors[:5]))
    path = Path(path)
    if path.suffix != SUFFIX:
        path = path.with_name(path.name + SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_dict(project), indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_project(path: str | Path) -> Project:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectError(f"cannot read {path.name}: {exc}") from exc
    return from_dict(data)
