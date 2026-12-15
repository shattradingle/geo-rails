"""Solver-side helpers: warning plumbing, multi-pitch street fetch, and cue/--near filters."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from . import geoclip, street_api
from ._country_geo import eliminated_country_at

logger = logging.getLogger(__name__)
DEFAULT_PITCHES = (0.0, -15.0)
NEAR_RADIUS_KM = 50.0


def _warn(warnings: list[dict[str, str]], stage: str, exc: BaseException) -> None:
    message = f"{type(exc).__name__}: {exc}"
    logger.warning("%s stage degraded: %s", stage, message)
    warnings.append({"stage": stage, "error": message})


def _tilted_views(
    args: tuple[float, float, Path], headings: tuple[int, ...],
    pitches: tuple[float, ...], views: list[dict[str, Any]], stage: str,
) -> list[dict[str, Any]]:
    """Add lower-pitch frames without re-saving a pano already captured."""
    seen_paths = {str(v.get("path") or "") for v in views}
    for pitch in pitches[1:]:
        try:
            tilted = street_api.fetch_street_views(
                *args, headings=headings, radius_m=60.0, pitch=pitch,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            logger.debug("%s pitch=%s skipped: %s", stage, pitch, exc)
            continue
        for view in tilted:
            path = str(view.get("path") or "")
            if path and path not in seen_paths:
                seen_paths.add(path)
                views.append(view)
    return views


def _candidate_views(
    row: dict[str, Any], root: Path, headings: tuple[int, ...],
    warnings: list[dict[str, str]], *, pitches: tuple[float, ...] = DEFAULT_PITCHES,
    warn_empty: bool = True,
) -> list[dict[str, Any]]:
    stage = f"sweep:{row['id']}"
    out_dir = root / "street" / row["id"]
    args = (row["lat"], row["lon"], out_dir)
    lead_pitch = pitches[0] if pitches else 0.0
    lens = {} if lead_pitch == 0.0 else {"pitch": lead_pitch}
    try:
        views = street_api.fetch_street_views(
            *args, headings=headings, radius_m=60.0, **lens,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        _warn(warnings, stage, exc)
        return []
    widened = False
    if not views:
        widened = True
        wide = max(60.0 * 2.5, 400.0)
        from . import global_street
        try:
            views = street_api.fetch_street_views(
                *args, headings=headings, radius_m=wide,
                sources=global_street.regional_sources(float(row["lat"]), float(row["lon"])), **lens,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            _warn(warnings, stage, exc)
            return []
        if not views:
            if warn_empty:
                warnings.append({"stage": stage, "error": (
                    f"zero street views for candidate {row['id']} "
                    f"({row['lat']}, {row['lon']}) even after widened sweep"
                )})
            return []
    if not widened and len(pitches) > 1:
        views = _tilted_views(args, headings, pitches, views, stage)
    return views


def ocr_hints(ocr: dict[str, Any]) -> tuple[str | None, str | None]:
    """Top textual city/country hint from the first OCR pass, if any."""
    clues = ocr.get("clues") or []
    city = next((str(c["value"]) for c in clues if c.get("kind") == "city"), None)
    priors = ocr.get("country_priors") or {}
    country = next((str(key) for key in priors if len(str(key)) == 2), None)
    return city, country


def near_distance_km(row: dict[str, Any], near: Any) -> float:
    return geoclip.haversine_km(float(row["lat"]), float(row["lon"]),
                                float(near[0]), float(near[1]))


def prioritize_near_rows(rows: list[dict[str, Any]], near: Any) -> list[dict[str, Any]]:
    """Keep explicit --near pins above out-of-region hotspots and guarantee a local anchor."""
    if near is None:
        return sorted(rows, key=lambda r: -r["probability"])
    if not any(near_distance_km(row, near) <= 25.0 for row in rows):
        rows = [*rows, {"id": "n01", "label": "near focal point",
                        "lat": float(near[0]), "lon": float(near[1]),
                        "probability": 0.75}]
    return sorted(
        rows,
        key=lambda r: (near_distance_km(r, near) <= NEAR_RADIUS_KM, r["probability"]),
        reverse=True,
    )


def reject_eliminated_and_far(
    rows: list[dict[str, Any]],
    eliminated: list[dict[str, Any]] | None,
    near: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reject candidates contradicted by hard visual cues or outside --near when local pins exist."""
    elim_map = {
        str(item["country"]): "; ".join(str(r) for r in (item.get("reasons") or ()))
        for item in (eliminated or ()) if isinstance(item, dict) and item.get("country")
    }
    has_near_local = near is not None and any(
        near_distance_km(row, near) <= NEAR_RADIUS_KM for row in rows
    )
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for row in rows:
        country = eliminated_country_at(float(row["lat"]), float(row["lon"]), set(elim_map))
        if country is not None:
            why = elim_map.get(country.split(", ")[0], "incompatible cues")
            rejected.append({**row, "reason": f"country {country} eliminated by cues ({why})"})
            continue
        if (has_near_local and str(row["id"]).startswith("h")
                and near_distance_km(row, near) > NEAR_RADIUS_KM):
            rejected.append({**row, "reason": f"outside --near radius (>{NEAR_RADIUS_KM:.0f} km)"})
            continue
        kept.append(row)
    return kept, rejected
