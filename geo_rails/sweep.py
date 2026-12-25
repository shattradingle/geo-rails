"""Multi-heading Street View sweep over direct HTTP, with browser fallback."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

import requests

from . import street_api
from .state import default_work_dir
from .streetview import PageFactory, UIError, _page, capture_on_page, image_stats

DEFAULT_HEADINGS = (0, 90, 180, 270)
DEFAULT_RADIUS_M = 50.0
_LABEL_RE = re.compile(r"[^A-Za-z0-9_.-]+")


@dataclass(frozen=True)
class SweepShot:
    heading: int
    status: str
    path: str
    stddev: float | None = None
    source: str | None = None
    detail: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class SweepPin:
    label: str
    lat: float
    lon: float
    shots: tuple[SweepShot, ...]

    @property
    def best(self) -> SweepShot | None:
        usable = [s for s in self.shots if s.status == "ok" and s.stddev is not None]
        return max(usable, key=lambda s: s.stddev or 0.0, default=None)


def _checked_headings(headings: tuple[int, ...]) -> tuple[int, ...]:
    if not headings:
        raise ValueError("headings must not be empty")
    checked: list[int] = []
    for heading in headings:
        if isinstance(heading, bool) or not isinstance(heading, int):
            raise TypeError(f"heading must be an int: {heading!r}")
        checked.append(heading % 360)
    return tuple(checked)


def _safe_label(label: str) -> str:
    cleaned = _LABEL_RE.sub("_", label.strip()).strip("_")
    return cleaned or "pin"


def _target(out_dir: Path, label: str, lat: float, lon: float, heading: int) -> Path:
    return out_dir / f"{_safe_label(label)}_{lat:.6f}_{lon:.6f}_h{heading:03d}.png"


def _coords(lat: float, lon: float, label: str) -> None:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"lat/lon out of range: {label} {lat},{lon}")


def _http_shot(view: dict[str, object]) -> SweepShot:
    path = str(view["path"])
    try:
        stddev = image_stats(path).stddev
        status = "ok"
    except (FileNotFoundError, OSError):
        stddev, status = None, "error"
    return SweepShot(int(round(float(view["heading"]))), status, path, stddev,
                     str(view.get("source") or "gsv_http"), f"panoid={view.get('panoid')}")


def _http_pins(points: list[tuple[str, float, float]], headings: tuple[int, ...],
               root: Path, radius_m: float) -> tuple[list[SweepPin], list[tuple[str, float, float]]]:
    """Resolve panoids first, so adjacent pins on one pano cost one capture set."""
    pins: list[SweepPin] = []
    missing: list[tuple[str, float, float]] = []
    seen: set[str] = set()
    with requests.Session() as session:
        for label, lat, lon in points:
            _coords(lat, lon, label)
            try:
                meta = street_api.resolve_gsv(session, lat, lon, radius_m)
            except (requests.RequestException, street_api.StreetApiError, ValueError):
                meta = None
            if meta is None:
                missing.append((label, lat, lon))
                continue
            if meta.panoid in seen:  # snapped to the pano already swept
                pins.append(SweepPin(label, lat, lon, ()))
                continue
            seen.add(meta.panoid)
            views = street_api.fetch_gsv_pano_views(session, meta, root, list(headings), origin=(lat, lon))
            pins.append(SweepPin(label, lat, lon, tuple(_http_shot(v) for v in views)))
            if not views:
                missing.append((label, lat, lon))
    return pins, missing


def _browser_pin(page: object, label: str, lat: float, lon: float, checked: tuple[int, ...],
                 root: Path, timeout_ms: int, fallback: bool) -> SweepPin:
    shots: list[SweepShot] = []
    for heading in checked:
        target = _target(root, label, lat, lon, heading)
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            shot = capture_on_page(page, lat, lon, heading, target, timeout_ms=timeout_ms, fallback=fallback)
        except UIError as exc:
            shots.append(SweepShot(heading, "error", str(target), error=f"{type(exc).__name__}: {exc}"))
            continue
        shots.append(SweepShot(heading, shot.status, shot.path or str(target), shot.stddev, shot.source, shot.detail))
    return SweepPin(label, lat, lon, tuple(shots))


def capture_pins_sweep(
    points: list[tuple[str, float, float]],
    headings: tuple[int, ...] = DEFAULT_HEADINGS,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    page_factory: PageFactory | None = None,
    timeout_ms: int = 45000,
    fallback: bool = True,
    backend: str = "auto",
) -> tuple[SweepPin, ...]:
    """HTTP is primary; Playwright covers only pins whose coverage lookup failed."""
    if not points:
        raise ValueError("no pins to sweep")
    if backend not in {"auto", "http", "browser"}:
        raise ValueError(f"unknown backend: {backend}")
    checked = _checked_headings(headings)
    root = Path(out_dir or default_work_dir("sweep"))
    factory = page_factory or _page
    if backend != "browser" and (page_factory is None or backend == "http"):
        results, missing = _http_pins(points, checked, root, DEFAULT_RADIUS_M)
        if not missing:
            return tuple(results)
        index = {label: i for i, (label, _, _) in enumerate(results)}
        with factory() as page:
            for label, lat, lon in missing:
                swept = _browser_pin(page, label, lat, lon, checked, root, timeout_ms, fallback)
                if label in index:
                    results[index[label]] = swept
                else:
                    results.append(swept)
        return tuple(results)
    with factory() as page:
        return tuple(
            _browser_pin(page, label, lat, lon, checked, root, timeout_ms, fallback)
            for label, lat, lon in points
        )


def capture_sweep(
    lat: float,
    lon: float,
    headings: tuple[int, ...] = DEFAULT_HEADINGS,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    page_factory: PageFactory | None = None,
    timeout_ms: int = 45000,
    fallback: bool = True,
    backend: str = "auto",
) -> tuple[SweepShot, ...]:
    pin = capture_pins_sweep(
        [("pin", lat, lon)], headings, out_dir, page_factory=page_factory,
        timeout_ms=timeout_ms, fallback=fallback, backend=backend,
    )[0]
    return pin.shots
