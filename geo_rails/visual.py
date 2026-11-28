"""Pure image/status logic shared by the capture rails.

Kept separate from Playwright so every classification and failure mode is unit
testable without a browser.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MIN_STD = 10.0
CAPTCHA_MARKERS = (
    "recaptcha",
    "unusual traffic",
    "not a robot",
    "verify you are human",
    "captcha",
)
NO_PANO_MARKERS = ("no street view imagery available here", "imagery is not available")


@dataclass(frozen=True)
class ImageStats:
    width: int
    height: int
    stddev: float

    @property
    def ok(self) -> bool:
        return self.stddev > MIN_STD


@dataclass(frozen=True)
class CaptureResult:
    status: str
    path: str | None
    width: int | None
    height: int | None
    stddev: float | None
    source: str | None = None
    detail: str | None = None
    page_url: str | None = None
    imagery_present: bool | None = None
    coverage_fraction: float | None = None


@dataclass(frozen=True)
class LensResult:
    status: str
    path: str | None
    labels: tuple[str, ...] = ()
    detail: str | None = None
    page_url: str | None = None


def image_stats(path: str | os.PathLike[str]) -> ImageStats:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    h, w = img.shape[:2]
    return ImageStats(w, h, round(float(img.std()), 2))


def coverage_fraction(path: str | os.PathLike[str]) -> float:
    """Mapillary-green pixel share; the coverage layer is the presence signal."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot decode image: {path}")
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([35, 70, 70]), np.array([95, 255, 255]))
    return round(float(green.sum() / 255) / float(img.shape[0] * img.shape[1]), 5)


def is_captcha(url: str, text: str) -> bool:
    haystack = f"{url}\n{text}".lower()
    return "google.com/sorry" in url.lower() or any(
        marker in haystack for marker in CAPTCHA_MARKERS
    )


def no_pano(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in NO_PANO_MARKERS)


def classify_mapillary(
    text: str, canvases: int, viewer: bool, coverage: float = 0.0
) -> tuple[bool, str]:
    """Only claim imagery when a viewer, coverage pixels, or a map canvas exists."""
    lowered = text.lower()
    if "sorry, something went wrong" in lowered:
        return False, "mapillary app error page"
    if "no imagery" in lowered or "no street view" in lowered:
        return False, "mapillary reports no imagery"
    if viewer:
        return True, "viewer element"
    if coverage >= 0.0005:
        return True, f"coverage layer {coverage:.4%}"
    return (True, "map canvas rendered") if canvases else (False, "no map evidence")


def parse_lens_labels(text: str) -> tuple[str, ...]:
    """Lens pages are mostly chrome; keep only short, distinct visible strings."""
    seen: list[str] = []
    lowered: set[str] = set()
    for line in text.splitlines():
        item = " ".join(line.split()).strip(" ·|")
        if 2 <= len(item) <= 60 and item.lower() not in lowered:
            seen.append(item)
            lowered.add(item.lower())
    return tuple(seen[:8])


def atomic_screenshot(page: Any, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        prefix=f".{target.stem}.", suffix=".png", dir=target.parent
    )
    os.close(fd)
    try:
        page.screenshot(path=tmp)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
