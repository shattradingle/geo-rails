"""Boundary parsing for the offline G3 eval manifest.

One JSON object per line, parsed into a frozen row so downstream code never
touches a raw dict.  A malformed row is a loud error: silently skipping it
would quietly shrink the eval set.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ManifestRow:
    id: str
    image: Path
    gt_lat: float
    gt_lon: float


def _number(raw: dict[str, object], key: str, where: str) -> float:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{where}: {key} must be numeric")
    if not math.isfinite(value):
        raise ValueError(f"{where}: {key} must be finite")
    return float(value)


def _coord(value: float, low: float, high: float, key: str, where: str) -> float:
    if not low <= value <= high:
        raise ValueError(f"{where}: {key} out of range: {value}")
    return value


def load_manifest(path: Path) -> list[ManifestRow]:
    """Parse the manifest at the boundary; a broken row is a loud error."""
    if not path.is_file():
        raise FileNotFoundError(f"manifest missing: {path}")
    rows: list[ManifestRow] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: {exc}") from exc
        if not isinstance(raw, dict):
            raise TypeError(f"{where}: row is not an object")
        image, row_id = raw.get("image"), raw.get("id")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"{where}: image must be non-blank text")
        if not isinstance(row_id, str) or not row_id.strip():
            raise ValueError(f"{where}: id must be non-blank text")
        lat = _coord(_number(raw, "gt_lat", where), -90.0, 90.0, "gt_lat", where)
        lon = _coord(_number(raw, "gt_lon", where), -180.0, 180.0, "gt_lon", where)
        rows.append(ManifestRow(row_id.strip(), path.parent / image.strip(), lat, lon))
    if not rows:
        raise ValueError(f"{path}: manifest has no rows")
    return rows
