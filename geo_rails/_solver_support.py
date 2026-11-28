"""Solver-side helpers: warning plumbing and widened street-view retries."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from . import street_api

logger = logging.getLogger(__name__)


def _warn(warnings: list[dict[str, str]], stage: str, exc: BaseException) -> None:
    message = f"{type(exc).__name__}: {exc}"
    logger.warning("%s stage degraded: %s", stage, message)
    warnings.append({"stage": stage, "error": message})


def _candidate_views(row: dict[str, Any], root: Path, headings: tuple[int, ...],
                     warnings: list[dict[str, str]]) -> list[dict[str, Any]]:
    stage = f"sweep:{row['id']}"
    args = (row["lat"], row["lon"], root / "street" / row["id"])
    try:
        views = street_api.fetch_street_views(*args, headings=headings, radius_m=60.0)
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, stage, exc)
        return []
    if views:
        return views
    wide = max(60.0 * 2.5, 400.0)
    try:
        views = street_api.fetch_street_views(
            *args, headings=headings, radius_m=wide,
            sources=("gsv", "panoramax", "kartaview"))
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, stage, exc)
        return []
    if not views:
        warnings.append({"stage": stage, "error": (
            f"zero street views for candidate {row['id']} "
            f"({row['lat']}, {row['lon']}) even after widened sweep")})
    return views


def ocr_hints(ocr: dict[str, Any]) -> tuple[str | None, str | None]:
    """Top textual city/country hint from the first OCR pass, if any."""
    clues = ocr.get("clues") or []
    city = next((str(c["value"]) for c in clues if c.get("kind") == "city"), None)
    priors = ocr.get("country_priors") or {}
    country = next((str(key) for key in priors if len(str(key)) == 2), None)
    return city, country
