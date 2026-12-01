"""Small, dependency-light web text search over DuckDuckGo's HTML endpoints.

Nominatim only indexes places; shop names, graffiti tags, bus routes and event
posters need a real text engine.  This module parses the two static DDG pages,
preferring the HTML endpoint and falling back to Lite when it is empty/blocked.
"""

from __future__ import annotations

import base64
import html
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import requests

try:  # Browser-like TLS helps against DDG's light anti-bot page.
    from curl_cffi import requests as cffi_requests
except ImportError:  # pragma: no cover - slim installs only
    cffi_requests = None

HTML_URL = "https://html.duckduckgo.com/html/"
LITE_URL = "https://lite.duckduckgo.com/lite/"
BING_URL = "https://www.bing.com/search"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    ),
    "Accept-Language": "en-GB,en;q=0.9",
    "Referer": "https://duckduckgo.com/",
}
BLOCK_MARKERS = ("captcha", "unusual traffic", "not a robot",
                 "verify you are human", "anomaly detected")
MAX_RESULTS_CAP = 20
_REQUEST_ERRORS = (requests.RequestException, OSError)


class WebSearchError(RuntimeError):
    """Both DDG endpoints failed before any result could be parsed."""


@dataclass(frozen=True)
class SearchHit:
    title: str
    url: str
    snippet: str = ""


class _ResultParser(HTMLParser):
    """Track title links and snippets on either DDG HTML or Lite layout."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[dict[str, str]] = []
        self._capture: str | None = None
        self._href: str = ""
        self._parts: list[str] = []
        self._last_row: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        data = dict(attrs)
        classes = (data.get("class") or "").lower()
        if tag == "a" and ("result__a" in classes or "result-link" in classes):
            self._capture, self._href, self._parts = "title", \
                data.get("href") or "", []
            self._last_row = {"title": "", "url": self._href, "snippet": ""}
            self.rows.append(self._last_row)
        elif tag in {"a", "td", "div"} and (
            "result__snippet" in classes or "result-snippet" in classes
        ):
            self._capture, self._parts = "snippet", []
            if self._last_row is not None:
                self._last_row["_pending_snippet"] = ""

    def handle_data(self, data: str) -> None:
        if self._capture is not None:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if self._capture is None or tag not in {"a", "td", "div"}:
            return
        text = " ".join("".join(self._parts).split())
        if self._capture == "title" and self._last_row is not None and text:
            self._last_row["title"] = text
        elif self._capture == "snippet" and self._last_row is not None and text:
            self._last_row["snippet"] = text
        self._capture, self._parts = None, []


def unwrap_url(raw: str) -> str | None:
    """DDG wraps outbound links as /l/?uddg=<encoded>; recover the target."""
    raw = raw.strip()
    if raw.startswith("//"):
        raw = "https:" + raw
    parsed = urlparse(raw)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg")
        if target:
            raw = unquote(target[0])
    if raw.startswith(("http://", "https://")):
        return raw
    return None


def parse_results(text: str, limit: int = 8) -> list[SearchHit]:
    """Boundary parser: HTML -> typed hits, deduped by URL."""
    parser = _ResultParser()
    parser.feed(text)
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for row in parser.rows:
        url = unwrap_url(row.get("url", ""))
        title = row.get("title", "").strip()
        if url is None or not title or url in seen:
            continue
        seen.add(url)
        hits.append(SearchHit(title[:300], url,
                              row.get("snippet", "")[:500]))
        if len(hits) >= limit:
            break
    return hits


def is_blocked(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in BLOCK_MARKERS)


def _hit_dict(hit: SearchHit) -> dict[str, str]:
    return {"title": hit.title, "url": hit.url, "snippet": hit.snippet}


def _post(url: str, query: str, timeout: float) -> Any:
    if cffi_requests is not None:
        return cffi_requests.post(
            url, data={"q": query}, headers=HEADERS, timeout=timeout,
            impersonate="chrome", allow_redirects=True,
        )
    return requests.post(url, data={"q": query}, headers=HEADERS,
                         timeout=timeout, allow_redirects=True)


def _unwrap_bing_url(raw: str) -> str | None:
    cleaned = html.unescape(raw).strip()
    parsed = urlparse(cleaned)
    if "bing.com" in parsed.netloc and parsed.path.startswith("/ck/a"):
        encoded = parse_qs(parsed.query).get("u", [""])[0]
        if encoded.startswith("a1"):
            body = encoded[2:] + "=" * (-len(encoded[2:]) % 4)
            try:
                decoded = base64.urlsafe_b64decode(body).decode("utf-8", "replace")
            except (ValueError, UnicodeDecodeError):
                decoded = ""
            if decoded.startswith(("http://", "https://")):
                return decoded
    return cleaned if cleaned.startswith(("http://", "https://")) else None


def parse_bing_results(text: str, limit: int = 8) -> list[SearchHit]:
    """Extract Bing SERP organic blocks (`li.b_algo`), rejecting no-results fallback spam."""
    if 'class="b_no"' in text or "there are no results for" in text.lower():
        return []
    blocks = re.findall(r'<li class="b_algo"[^>]*>(.*?)</li>', text, re.S)
    hits: list[SearchHit] = []
    seen: set[str] = set()
    for block in blocks:
        match = re.search(
            r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', block, re.S,
        )
        if not match:
            continue
        url = _unwrap_bing_url(match.group(1))
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", match.group(2))).split())
        if url is None or not title or url in seen:
            continue
        seen.add(url)
        snip_m = re.search(r'<p[^>]*>(.*?)</p>', block, re.S)
        snip = " ".join(
            html.unescape(re.sub(r"<[^>]+>", " ", snip_m.group(1))).split()
        ) if snip_m else ""
        hits.append(SearchHit(title[:300], url, snip[:500]))
        if len(hits) >= limit:
            break
    return hits


def _bing_get(query: str, timeout: float) -> Any:
    params = {"q": query, "setlang": "en"}
    if cffi_requests is not None:
        return cffi_requests.get(
            BING_URL, params=params, headers=HEADERS, timeout=timeout,
            impersonate="chrome", allow_redirects=True,
        )
    return requests.get(BING_URL, params=params, headers=HEADERS,
                        timeout=timeout, allow_redirects=True)


def _fetch_bing(query: str, limit: int, timeout: float) -> list[SearchHit]:
    response = _bing_get(query, timeout=timeout)
    status = int(getattr(response, "status_code", 0))
    text = getattr(response, "text", "") or ""
    if status >= 400 or is_blocked(text):
        return []
    hits = parse_bing_results(text, limit)
    if hits or '"' not in query:
        return hits
    # Bing rejects near-miss OCR when wrapped in quotes; retry unquoted once.
    relaxed = " ".join(query.replace('"', "").split())
    if not relaxed or relaxed == query:
        return []
    retry = _bing_get(relaxed, timeout=timeout)
    r_status = int(getattr(retry, "status_code", 0))
    r_text = getattr(retry, "text", "") or ""
    if r_status >= 400 or is_blocked(r_text):
        return []
    return parse_bing_results(r_text, limit)


def _fetch(url: str, query: str, limit: int, timeout: float) -> list[SearchHit]:
    response = _post(url, query, timeout=timeout)
    status = int(getattr(response, "status_code", 0))
    text = getattr(response, "text", "") or ""
    if status >= 400 or is_blocked(text):
        return []
    return parse_results(text, limit)


def search_web_text(query: str, max_results: int = 8,
                    timeout: float = 12.0) -> dict[str, Any]:
    """Search DDG HTML, then Lite, then Bing; always returns a typed envelope."""
    clean = query.strip()
    if not clean:
        return {"ok": False, "query": query, "count": 0, "results": [],
                "error": "query is blank"}
    limit = max(1, min(int(max_results), MAX_RESULTS_CAP))
    errors: list[str] = []
    for url in (HTML_URL, LITE_URL):
        try:
            hits = _fetch(url, clean, limit, timeout)
        except _REQUEST_ERRORS as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
            continue
        if hits:
            return {"ok": True, "query": clean, "count": len(hits),
                    "results": [_hit_dict(hit) for hit in hits]}
        errors.append(f"{url} returned no parsable results")
    try:
        bing_hits = _fetch_bing(clean, limit, timeout)
    except _REQUEST_ERRORS as exc:
        errors.append(f"bing {type(exc).__name__}: {exc}")
    else:
        if bing_hits:
            return {"ok": True, "query": clean, "count": len(bing_hits),
                    "results": [_hit_dict(hit) for hit in bing_hits]}
        errors.append(f"{BING_URL} returned no parsable results")
    return {"ok": False, "query": clean, "count": 0, "results": [],
            "error": "; ".join(errors)}
