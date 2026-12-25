"""Invisible Street View / Mapillary / Lens capture.

All browsers are headless; a headed launch is refused unless an Xvfb wrapper owns
the display, so an agent run can never map a visible window or steal focus.
CAPTCHA policy is detect-only: return ``blocked_captcha``, never click or solve it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .geo_math import step_along_bearing as step_along_bearing
from .state import default_work_dir
from .visual import (
    CaptureResult,
    ImageStats,
    LensResult,
    atomic_screenshot,
    classify_mapillary,
    coverage_fraction,
    image_stats,
    is_captcha,
    no_pano,
    parse_lens_labels,
)

try:
    from playwright.sync_api import Error as PlaywrightError
except ImportError:  # fake pages in tests still need a concrete exception type

    class PlaywrightError(Exception):
        """Stand-in when Playwright is unavailable."""


STREETVIEW_URL = (
    "https://www.google.com/maps/@?api=1&map_action=pano"
    "&viewpoint={lat},{lon}&heading={heading}"
)
MAPILLARY_URL = "https://www.mapillary.com/app/?lat={lat}&lng={lon}&z=17"
LENS_URL = "https://lens.google.com/upload"
# Legacy pano thumbnail. Same imagery when the Maps widget tile host 403s (Nov 2026).
THUMB_URL = (
    "https://geo0.ggpht.com/cbk?cb_client=maps_sv.tactile&output=thumbnail"
    "&ll={lat},{lon}&w={w}&h={h}&yaw={heading}&pitch=0"
)
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)
CONSENT_LABELS = (
    "Accept all",
    "Reject all",
    "Allow all cookies",
    "Decline optional cookies",
    "Accept all cookies",
)

PageFactory = Callable[[], Iterator[Any]]
UIError = (PlaywrightError, TimeoutError)


@contextmanager
def _page(headless: bool = True, viewport: tuple[int, int] = (1280, 900)) -> Iterator[Any]:
    from playwright.sync_api import sync_playwright

    if not headless and os.environ.get("GEO_RAILS_ALLOW_VISIBLE") != "1":
        raise RuntimeError("headed capture refused; run it under xvfb-run-safe")
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=headless,
            channel="chromium",
            args=[
                "--use-gl=angle",
                "--use-angle=swiftshader",
                "--enable-unsafe-swiftshader",
                "--disable-blink-features=AutomationControlled",
            ],
        )
        ctx = browser.new_context(
            viewport={"width": viewport[0], "height": viewport[1]},
            locale="en-GB",
            timezone_id="Europe/London",
            user_agent=UA,
        )
        page = ctx.new_page()
        page.set_default_timeout(15000)
        try:
            yield page
        finally:
            browser.close()


def _dismiss_consent(page: Any) -> bool:
    for label in CONSENT_LABELS:
        loc = page.get_by_role("button", name=label)
        if loc.count() and loc.first.is_visible():
            loc.first.click(timeout=4000)
            page.wait_for_timeout(1500)
            return True
    return False


def _body_text(page: Any) -> str:
    return page.locator("body").inner_text(timeout=3000)


def _has_viewer(page: Any) -> bool:
    selectors = (
        ".mapillary-viewer",
        "[data-testid*='image']",
        "img[src*='images.mapillary.com']",
        "img[src*='mapillary']",
    )
    return any(page.locator(s).count() > 0 for s in selectors)


def _capture_thumb(page: Any, lat: float, lon: float, heading: int, target: Path) -> ImageStats:
    url = THUMB_URL.format(lat=lat, lon=lon, heading=heading, w=900, h=600)
    page.goto(url, wait_until="load", timeout=30000)
    page.wait_for_timeout(800)
    atomic_screenshot(page, target)
    return image_stats(target)


def _canvas_stats(page: Any, target: Path) -> tuple[ImageStats | None, str | None, str]:
    try:
        page.wait_for_selector("canvas", timeout=20000)
        page.wait_for_timeout(3000)  # tiles land after the canvas element
        atomic_screenshot(page, target)
        return image_stats(target), None, _body_text(page)
    except UIError as exc:
        return None, f"{type(exc).__name__}: {exc}", ""


def _fallback_result(page: Any, lat: float, lon: float, heading: int, target: Path, detail: str) -> CaptureResult:
    try:
        thumb = _capture_thumb(page, lat, lon, heading, target)
    except UIError as exc:
        return CaptureResult(
            "failed",
            str(target),
            None,
            None,
            None,
            "ggpht_thumbnail",
            f"{detail}; fallback {type(exc).__name__}: {exc}",
            page.url,
        )
    return CaptureResult(
        "ok" if thumb.ok else "blank",
        str(target),
        thumb.width,
        thumb.height,
        thumb.stddev,
        "ggpht_thumbnail",
        f"{detail}; fallback used",
        page.url,
    )


def capture_on_page(page: Any, lat: float, lon: float, heading: int, target: Path, *, timeout_ms: int = 45000, fallback: bool = True) -> CaptureResult:
    """One heading on an already-open page; the sweep reuses this per pano."""
    url = STREETVIEW_URL.format(lat=lat, lon=lon, heading=heading)
    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    consented = _dismiss_consent(page)
    text = _body_text(page)
    if is_captcha(page.url, text):
        atomic_screenshot(page, target)
        return CaptureResult(
            "blocked_captcha",
            str(target),
            None,
            None,
            None,
            "google_maps",
            "captcha detected; not bypassed",
            page.url,
        )
    stats, canvas_error, text = _canvas_stats(page, target)
    if stats and stats.ok and not no_pano(text):
        return CaptureResult(
            "ok",
            str(target),
            stats.width,
            stats.height,
            stats.stddev,
            "google_maps_canvas",
            f"consent={consented}",
            page.url,
        )
    detail = canvas_error or (
        "no pano at viewpoint" if no_pano(text) else "blank canvas"
    )
    if fallback:
        return _fallback_result(page, lat, lon, heading, target, detail)
    return CaptureResult(
        "blank" if stats else "failed",
        str(target),
        stats.width if stats else None,
        stats.height if stats else None,
        stats.stddev if stats else None,
        "google_maps_canvas",
        detail,
        page.url,
    )


def _http_capture(lat: float, lon: float, heading: int, target: Path) -> CaptureResult | None:
    """Primary path: one direct gRPC/thumbnail request, no browser process."""
    from . import street_api

    try:
        views = street_api.fetch_street_views(
            lat, lon, target.parent, headings=(heading,), sources=("gsv",), radius_m=50
        )
        if not views:
            return None
        view = views[0]
        stats = image_stats(view["path"])
    except (street_api.StreetApiError, FileNotFoundError, OSError, ValueError):
        return None
    if not stats.ok:
        return None
    return CaptureResult("ok", view["path"], stats.width, stats.height, stats.stddev,
                         "gsv_http", f"panoid={view.get('panoid')}", None, True)


def capture_streetview(lat: float, lon: float, heading: int = 0, out_path: str | os.PathLike[str] | None = None,
                       *, page_factory: PageFactory | None = None, timeout_ms: int = 45000,
                       fallback: bool = True, backend: str = "auto") -> CaptureResult:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"lat/lon out of range: {lat},{lon}")
    if backend not in {"auto", "http", "browser"}:
        raise ValueError(f"unknown backend: {backend}")
    target = Path(out_path or default_work_dir(f"streetview_{lat}_{lon}_{heading}.png"))
    if backend != "browser" and (page_factory is None or backend == "http"):
        primary = _http_capture(lat, lon, heading, target)
        if primary is not None:
            return primary
    factory = page_factory or _page
    with factory() as page:
        return capture_on_page(page, lat, lon, heading, target, timeout_ms=timeout_ms, fallback=fallback)


def capture_mapillary(lat: float, lon: float, out_path: str | os.PathLike[str] | None = None, *, page_factory: PageFactory | None = None, timeout_ms: int = 45000) -> CaptureResult:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"lat/lon out of range: {lat},{lon}")
    target = Path(out_path or default_work_dir(f"mapillary_{lat}_{lon}.png"))
    factory = page_factory or _page
    url = MAPILLARY_URL.format(lat=lat, lon=lon)

    with factory() as page:
        page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
        _dismiss_consent(page)
        page.wait_for_timeout(8000)
        text = _body_text(page)
        if is_captcha(page.url, text):
            atomic_screenshot(page, target)
            return CaptureResult(
                "blocked_captcha",
                str(target),
                None,
                None,
                None,
                "mapillary",
                "captcha detected; not bypassed",
                page.url,
            )
        atomic_screenshot(page, target)
        stats = image_stats(target)
        coverage = coverage_fraction(target)
        present, reason = classify_mapillary(
            text, page.locator("canvas").count(), _has_viewer(page), coverage
        )
        return CaptureResult(
            "ok" if present and stats.ok else "no_imagery",
            str(target),
            stats.width,
            stats.height,
            stats.stddev,
            "mapillary_app",
            reason,
            page.url,
            present,
            coverage,
        )


def upload_lens(image_path: str | os.PathLike[str], out_dir: str | os.PathLike[str] | None = None, *, page_factory: PageFactory | None = None, timeout_ms: int = 60000) -> LensResult:
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"lens input missing: {src}")
    target = Path(out_dir or default_work_dir()) / f"lens_{src.stem}.png"
    factory = page_factory or _page

    with factory() as page:
        page.goto(LENS_URL, wait_until="domcontentloaded", timeout=timeout_ms)
        _dismiss_consent(page)
        text = _body_text(page)
        if is_captcha(page.url, text):
            atomic_screenshot(page, target)
            return LensResult(
                "blocked_captcha", str(target), (), "captcha on lens entry", page.url
            )
        try:
            page.set_input_files("input[type=file]", str(src), timeout=15000)
        except UIError as exc:
            atomic_screenshot(page, target)
            return LensResult(
                "blocked_captcha",
                str(target),
                (),
                f"upload input unavailable: {type(exc).__name__}",
                page.url,
            )
        page.wait_for_timeout(6000)
        text = _body_text(page)
        if is_captcha(page.url, text):
            atomic_screenshot(page, target)
            return LensResult(
                "blocked_captcha", str(target), (), "captcha after upload", page.url
            )
        atomic_screenshot(page, target)
        stats = image_stats(target)
        labels = parse_lens_labels(text)
        if stats.ok and labels:
            return LensResult("ok", str(target), labels, None, page.url)
        return LensResult(
            "no_result", str(target), labels, "no readable result", page.url
        )
