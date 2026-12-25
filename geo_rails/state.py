"""Atomic state and stream writes shared by the CLI, loop and downloaders."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def default_work_dir(*parts: str) -> Path:
    """Return configurable scratch output directory (env GEO_RAILS_WORK_DIR or tempdir)."""
    override = os.environ.get("GEO_RAILS_WORK_DIR", "").strip()
    base = Path(override).expanduser() if override else Path(tempfile.gettempdir()) / "geo-rails"
    return base.joinpath(*parts)


def default_models_dir() -> Path:
    """Return configurable local model cache directory with legacy fallback."""
    override = os.environ.get("GEO_RAILS_MODELS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    cache_dir = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser() / "geo-rails" / "models"
    legacy_dir = Path.home() / "tmp" / "geo" / "models"
    if not cache_dir.exists() and legacy_dir.is_dir():
        return legacy_dir
    return cache_dir


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_stream(
    dest: Path,
    chunks: Iterable[bytes],
    *,
    error: type[Exception],
    label: str,
) -> None:
    """Write a downloaded stream atomically; an empty payload is a hard error."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.stem}.", suffix=".part", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in chunks:
                handle.write(chunk)
        if os.path.getsize(tmp) == 0:
            raise error(f"{label} was empty")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
