"""SerpAPI Google Lens reverse-image client with ephemeral JPEG hosting."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

from ._reverse_engines import EngineResult, Hit

SERPAPI_URL = "https://serpapi.com/search.json"
KEY_FILE = Path.home() / ".config/geo_rails/serpapi.key"
LITTERBOX_UPLOAD_URL = "https://litterbox.catbox.moe/resources/internals/api.php"
X0_UPLOAD_URL = "https://x0.at/"
FREEIMAGE_UPLOAD_URL = "https://freeimage.host/api/1/upload"
FREEIMAGE_PUBLIC_KEY = "6d207e02198a847aa98d0a2a901485a5"
UPLOAD_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/125.0"
MAX_HITS = 10


def load_api_key() -> str | None:
    """Read SerpAPI key from env or ~/.config/geo_rails/serpapi.key; never raises on missing."""
    env = os.environ.get("SERPAPI_API_KEY", "").strip()
    if env:
        return env
    try:
        if KEY_FILE.is_file():
            val = KEY_FILE.read_text(encoding="utf-8").strip()
            return val or None
    except OSError:
        return None
    return None


def _encode_jpeg(image_path: str | Path) -> bytes:
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    buf = io.BytesIO()
    with Image.open(source) as opened:
        img = ImageOps.exif_transpose(opened).convert("RGB")
        img.thumbnail((1200, 1200))
        img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _upload_temp_image(jpeg: bytes, timeout: float) -> str:
    """Upload EXIF-stripped JPEG to an ephemeral public host for Google Lens."""
    errors: list[str] = []
    try:
        resp = requests.post(
            LITTERBOX_UPLOAD_URL,
            data={"reqtype": "fileupload", "time": "1h"},
            files={"fileToUpload": ("query.jpg", jpeg, "image/jpeg")},
            headers={"User-Agent": UPLOAD_UA}, timeout=min(timeout, 10.0),
        )
        url = resp.text.strip()
        if resp.status_code == 200 and url.startswith(("http://", "https://")):
            return url
        errors.append(f"litterbox HTTP {resp.status_code}")
    except requests.RequestException as exc:
        errors.append(f"litterbox {type(exc).__name__}")
    try:
        resp = requests.post(
            X0_UPLOAD_URL, files={"file": ("query.jpg", jpeg, "image/jpeg")},
            headers={"User-Agent": "curl/8.7.1"}, timeout=min(timeout, 4.0),
        )
        url = resp.text.strip()
        if resp.status_code == 200 and url.startswith(("http://", "https://")):
            return url
        errors.append(f"x0.at HTTP {resp.status_code}")
    except requests.RequestException as exc:
        errors.append(f"x0.at {type(exc).__name__}")
    try:
        resp = requests.post(
            FREEIMAGE_UPLOAD_URL,
            data={"key": FREEIMAGE_PUBLIC_KEY, "action": "upload", "format": "json"},
            files={"source": ("query.jpg", jpeg, "image/jpeg")},
            timeout=min(timeout, 6.0),
        )
        if resp.status_code == 200:
            payload = resp.json()
            image_obj = payload.get("image") if isinstance(payload, dict) else None
            url = str(image_obj.get("url") if isinstance(image_obj, dict) else "").strip()
            if url.startswith(("http://", "https://")):
                return url
        errors.append(f"freeimage HTTP {resp.status_code}")
    except (requests.RequestException, ValueError) as exc:
        errors.append(f"freeimage {type(exc).__name__}")
    raise RuntimeError("image upload failed: " + "; ".join(errors))


def parse_serpapi_lens(
    payload: dict[str, Any], limit: int = MAX_HITS,
) -> tuple[tuple[Hit, ...], tuple[str, ...]]:
    """Extract deduplicated Google Lens hits and knowledge-graph tags."""
    tags: list[str] = []
    for kg in payload.get("knowledge_graph") or ():
        if isinstance(kg, dict):
            label = " ".join(str(kg.get("title") or "").split())
            sub = " ".join(str(kg.get("subtitle") or "").split())
            if label:
                tags.append(f"{label} ({sub})" if sub else label)
    hits: list[Hit] = []
    seen: set[str] = set()
    for bucket in ("exact_matches", "visual_matches", "organic_results"):
        for row in payload.get(bucket) or ():
            if not isinstance(row, dict):
                continue
            url = str(row.get("link") or "").strip()
            title = " ".join(str(row.get("title") or "").split())
            if not title or not url.startswith(("http://", "https://")) or url in seen:
                continue
            seen.add(url)
            snip = " ".join(str(row.get("snippet") or row.get("source") or "").split())
            if bucket == "exact_matches":
                snip = f"[exact] {snip}".strip()
            hits.append(Hit(title[:300], url, snip[:300]))
            if len(hits) >= limit:
                return tuple(hits), tuple(tags[:5])
    return tuple(hits), tuple(tags[:5])


def serpapi_lens_reverse(
    image_path: str | Path, timeout: float = 25.0,
) -> EngineResult | None:
    """Run SerpAPI Google Lens if configured; returns None when no key exists."""
    api_key = load_api_key()
    if not api_key:
        return None
    started = time.monotonic()
    try:
        jpeg = _encode_jpeg(image_path)
        image_url = _upload_temp_image(jpeg, timeout)
        resp = requests.get(
            SERPAPI_URL,
            params={"engine": "google_lens", "url": image_url, "api_key": api_key},
            timeout=timeout,
        )
        if resp.status_code >= 400:
            return EngineResult("serpapi_lens", "error",
                                detail=f"HTTP {resp.status_code}",
                                latency_s=round(time.monotonic() - started, 3))
        data = resp.json()
    except (OSError, RuntimeError, ValueError, requests.RequestException) as exc:
        # Never leak api_key in exception text.
        safe_msg = str(exc).replace(api_key, "***")
        return EngineResult("serpapi_lens", "error", detail=safe_msg[:200],
                            latency_s=round(time.monotonic() - started, 3))
    if not isinstance(data, dict):
        return EngineResult("serpapi_lens", "error", detail="non-dict JSON",
                            latency_s=round(time.monotonic() - started, 3))
    if data.get("error"):
        return EngineResult("serpapi_lens", "empty",
                            detail=str(data["error"])[:200],
                            latency_s=round(time.monotonic() - started, 3))
    hits, tags = parse_serpapi_lens(data)
    return EngineResult(
        "serpapi_lens", "ok" if hits else "empty", hits, tags,
        latency_s=round(time.monotonic() - started, 3),
    )
