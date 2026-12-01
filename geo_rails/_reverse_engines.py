"""Direct-HTTP reverse-image engines (Yandex Images, Google Lens).

Playwright is reserved for the legacy Bing rail.  These two engines use a plain
multipart upload, which is both faster and resilient on headless hosts.  A
captcha/bot page is reported as a clean terminal status; it is never bypassed.
Parsing is pure so unit tests can exercise real HTML/JSON shapes offline.
"""

from __future__ import annotations

import io
import json
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageOps

try:  # curl_cffi gives a browser TLS fingerprint when the venv provides it.
    from curl_cffi import CurlMime
    from curl_cffi import requests as cffi_requests
except ImportError:  # pragma: no cover - exercised only on slim installs
    CurlMime = None
    cffi_requests = None

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    ),
    "Accept-Language": "en-GB,en;q=0.9",
}
YANDEX_UPLOAD_URL = "https://yandex.com/images/search?source=collections&rpt=imageview"
LENS_UPLOAD_URL = "https://lens.google.com/v3/upload"
CAPTCHA_MARKERS = (
    "recaptcha",
    "captcha",
    "unusual traffic",
    "not a robot",
    "verify you are human",
    "are you a robot",
    "press & hold",
)
BLOCK_MARKERS = ("request blocked", "bot detection", "access denied", "sorry/")
CHALLENGE_URL_MARKERS = ("/challenge", "captcha", "sorry/", "/showcaptcha")
MAX_HITS = 10
_REQUEST_ERRORS = (requests.RequestException, OSError)


class EngineError(RuntimeError):
    """An engine could not reach a trustworthy response."""


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    snippet: str = ""


@dataclass(frozen=True)
class ParsedPage:
    hits: tuple[Hit, ...] = ()
    tags: tuple[str, ...] = ()
    cbir_id: str | None = None


@dataclass(frozen=True)
class EngineResult:
    engine: str
    status: str
    hits: tuple[Hit, ...] = ()
    tags: tuple[str, ...] = ()
    cbir_id: str | None = None
    detail: str | None = None
    page_url: str | None = None
    latency_s: float = 0.0


def detect_block(text: str, page_url: str) -> str | None:
    """Return ``blocked_captcha``/``blocked`` for a challenge page, else None."""
    lowered = text.lower()
    if any(marker in lowered for marker in CAPTCHA_MARKERS):
        return "blocked_captcha"
    if any(marker in page_url.lower() for marker in CHALLENGE_URL_MARKERS):
        return "blocked_captcha"
    if any(marker in lowered for marker in BLOCK_MARKERS):
        return "blocked"
    return None


class _AnchorParser(HTMLParser):
    """Collect anchors whose class hints at a result title."""

    def __init__(self, class_tokens: tuple[str, ...]) -> None:
        super().__init__(convert_charrefs=True)
        self._tokens = class_tokens
        self._href: str | None = None
        self._parts: list[str] = []
        self.anchors: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        data = dict(attrs)
        classes = (data.get("class") or "").lower()
        if data.get("href") and any(token in classes for token in self._tokens):
            self._href = data["href"]
            self._parts = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            title = " ".join("".join(self._parts).split())
            if title:
                self.anchors.append((title, self._href))
            self._href = None
            self._parts = []


def _clean_url(url: str) -> str | None:
    url = url.strip()
    if url.startswith("//"):
        url = "https:" + url
    if url.startswith(("http://", "https://")):
        return url
    return None


def _hits_from_anchors(anchors: list[tuple[str, str]]) -> tuple[Hit, ...]:
    return _dedupe_hits(Hit(title, url) for title, url in anchors)


def _dedupe_hits(candidates: Iterable[Hit]) -> tuple[Hit, ...]:
    hits: list[Hit] = []
    seen: set[str] = set()
    for candidate in candidates:
        url = _clean_url(candidate.url)
        if url is None or url in seen:
            continue
        seen.add(url)
        hits.append(Hit(candidate.title[:300], url, candidate.snippet[:400]))
        if len(hits) >= MAX_HITS:
            break
    return tuple(hits)


def _as_dict(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def _walk_yandex(value: Any, hits: list[Hit], tags: list[str], ids: list[str]) -> None:
    """Walk nested Yandex JSON collecting site rows, tags and the cbir id."""
    if isinstance(value, list):
        for item in value:
            _walk_yandex(item, hits, tags, ids)
        return
    row = _as_dict(value)
    if row is None:
        return
    title = row.get("title")
    url = row.get("url")
    snippet = row.get("snippet")
    if isinstance(title, str) and isinstance(url, str):
        clean = _clean_url(url)
        if clean:
            hits.append(Hit(title[:300], clean,
                            snippet[:400] if isinstance(snippet, str) else ""))
    raw_tags = row.get("tags")
    if isinstance(raw_tags, list):
        tags.extend(t for t in raw_tags if isinstance(t, str))
    raw_id = row.get("cbirId") or row.get("cbir_id")
    if isinstance(raw_id, str):
        ids.append(raw_id)
    for child in row.values():
        if isinstance(child, (dict, list)):
            _walk_yandex(child, hits, tags, ids)


def parse_yandex_json(text: str) -> ParsedPage:
    """Parse the JSON body used by Yandex's cbir endpoint."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"yandex payload is not JSON: {exc}") from exc
    hits: list[Hit] = []
    tags: list[str] = []
    ids: list[str] = []
    _walk_yandex(data, hits, tags, ids)
    deduped = _dedupe_hits(hits)
    return ParsedPage(deduped, tuple(dict.fromkeys(tags)), ids[0] if ids else None)


def parse_yandex_html(text: str) -> ParsedPage:
    """Parse Yandex's rendered cbir page when JSON is not returned."""
    parser = _AnchorParser(("cbirsites-itemtitle", "serp-item__link",
                            "cbir-sites-item"))
    parser.feed(text)
    tags: list[str] = []
    match = re.search(
        r"image appears to contain(.+?)(?:similar images|sites|$)",
        text, flags=re.IGNORECASE | re.DOTALL,
    )
    if match:
        words = [word for word in match.group(1).split() if word.isalpha()]
        if words:
            tags.append(" ".join(words[:5]))
    cbir = re.search(r'cbirId["\']?\s*[:=]\s*["\']([\w-]+)', text)
    return ParsedPage(_hits_from_anchors(parser.anchors), tuple(tags),
                      cbir.group(1) if cbir else None)


def parse_lens_html(text: str) -> ParsedPage:
    """Extract lens anchors, then fall back to title/url pairs in script data."""
    parser = _AnchorParser(("lens-result", "result", "card"))
    parser.feed(text)
    hits = list(_hits_from_anchors(parser.anchors))
    if hits:
        return ParsedPage(tuple(hits))
    pairs = re.findall(
        r'"title"\s*:\s*"([^"]{2,200})".{0,200}?"url"\s*:\s*"(https?://[^"]+)"',
        text, flags=re.DOTALL,
    )
    pairs += re.findall(
        r'"url"\s*:\s*"(https?://[^"]+)".{0,200}?"title"\s*:\s*"([^"]{2,200})"',
        text, flags=re.DOTALL,
    )
    normalised = [(title, url) if url.startswith("http") else (url, title)
                  for title, url in pairs]
    return ParsedPage(_hits_from_anchors(normalised))


def _post(url: str, *, files: dict[str, Any], timeout: float) -> Any:
    """One HTTP boundary so tests can substitute a fake response only here."""
    if cffi_requests is not None and CurlMime is not None:
        mime = CurlMime()
        for field, (filename, payload, content_type) in files.items():
            mime.addpart(name=field, data=payload, filename=filename,
                         content_type=content_type)
        return cffi_requests.post(
            url, multipart=mime, headers=BROWSER_HEADERS, timeout=timeout,
            impersonate="chrome", allow_redirects=True,
        )
    return requests.post(url, files=files, headers=BROWSER_HEADERS,
                         timeout=timeout, allow_redirects=True)


def _read_image(image_path: str | Path) -> bytes:
    source = Path(image_path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    return source.read_bytes()


def _lens_jpeg(raw: bytes) -> bytes:
    buffer = io.BytesIO()
    with Image.open(io.BytesIO(raw)) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((1000, 1000))
        image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def _response_text(response: Any) -> tuple[int, str, str]:
    status = int(getattr(response, "status_code", 0))
    text = getattr(response, "text", "") or ""
    page_url = str(getattr(response, "url", "") or "")
    return status, text, page_url


def _run_engine(engine: str, url: str, filename: str, payload: bytes,
                mime: str, timeout: float, parser: Any) -> EngineResult:
    started = time.monotonic()
    field = "upfile" if engine == "yandex" else "encoded_image"
    try:
        response = _post(url, files={field: (filename, payload, mime)},
                         timeout=timeout)
        status, text, page_url = _response_text(response)
    except _REQUEST_ERRORS as exc:
        return EngineResult(engine, "error",
                            detail=f"{type(exc).__name__}: {exc}",
                            latency_s=round(time.monotonic() - started, 3))
    latency = round(time.monotonic() - started, 3)
    blocked = detect_block(text, page_url)
    if blocked:
        return EngineResult(engine, blocked, detail="challenge page served",
                            page_url=page_url, latency_s=latency)
    if status >= 400:
        return EngineResult(engine, "error", detail=f"HTTP {status}",
                            page_url=page_url, latency_s=latency)
    try:
        parsed = parser(text)
    except ValueError as exc:
        return EngineResult(engine, "error", detail=str(exc),
                            page_url=page_url, latency_s=latency)
    return EngineResult(engine, "ok" if parsed.hits else "empty", parsed.hits,
                        parsed.tags, parsed.cbir_id, page_url=page_url,
                        latency_s=latency)


def yandex_reverse(image_path: str | Path, timeout: float = 15.0) -> EngineResult:
    raw = _read_image(image_path)
    return _run_engine("yandex", YANDEX_UPLOAD_URL, Path(image_path).name, raw,
                       "image/jpeg", timeout, parse_yandex_text)


def lens_reverse(image_path: str | Path, timeout: float = 15.0) -> EngineResult:
    raw = _read_image(image_path)
    return _run_engine("lens", LENS_UPLOAD_URL, "image.jpg", _lens_jpeg(raw),
                       "image/jpeg", timeout, parse_lens_html)


def parse_yandex_text(text: str) -> ParsedPage:
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return parse_yandex_json(text)
    return parse_yandex_html(text)


def reverse_engines(image_path: str | Path,
                    timeout: float = 15.0) -> list[EngineResult]:
    """Run both direct engines; one failure never hides the other's hits."""
    results: list[EngineResult] = []
    for engine in (yandex_reverse, lens_reverse):
        try:
            results.append(engine(image_path, timeout=timeout))
        except (EngineError, ValueError, OSError) as exc:
            results.append(EngineResult(engine.__name__, "error",
                                        detail=str(exc)))
    return results
