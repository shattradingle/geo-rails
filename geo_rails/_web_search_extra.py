"""Honeypot filter and MediaWiki/Wikimedia Commons helpers for web_search."""

from __future__ import annotations

import html
import re
import time
import unicodedata
from typing import Any
from urllib.parse import urlparse

import requests

try:
    from curl_cffi import requests as cffi_requests
except ImportError:  # pragma: no cover - slim installs only
    cffi_requests = None

COMMONS_URL = "https://commons.wikimedia.org/w/api.php"
WIKI_URL = "https://en.wikipedia.org/w/api.php"
ECOSIA_URL = "https://www.ecosia.org/search"
WIKI_HEADERS = {"User-Agent": "geo-rails/1.0"}
_STOP_TERMS = frozenset({
    "and", "the", "for", "with", "site", "inurl", "intitle", "or",
    "file", "files", "commons", "wikimedia", "wikipedia",
})
_PORTAL_SPAM = frozenset({
    "bbc.com", "bbc.co.uk", "arsenal.com", "tescobank.com", "morrisons.com",
    "moneysavingexpert.com", "rightmove.co.uk", "sparxmaths.com", "mintvelvet.com",
    "cainer.com", "chards.co.uk", "britishairways.com", "gov.uk",
})
_REQUEST_ERRORS = (requests.RequestException, OSError)


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _has_non_ascii_word(text: str) -> bool:
    return any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" or "\u0400" <= ch <= "\u04ff" for ch in text)


def query_terms(query: str) -> list[str]:
    stripped = re.sub(r"\bsite:\S+", " ", query, flags=re.IGNORECASE)
    raw = re.findall(r"[\w\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]{2,}", stripped)
    terms: list[str] = []
    for tok in raw:
        folded = _fold(tok)
        if folded in _STOP_TERMS:
            continue
        if _has_non_ascii_word(tok) or (folded.isdigit() and len(folded) >= 4) or (not folded.isdigit() and len(folded) >= 3):
            terms.append(folded)
    return list(dict.fromkeys(terms))


def filter_bing_honeypot(hits: list[Any], query: str) -> list[Any]:
    """Reject generic UK/portal SERP spam that Bing returns when bot-blocked."""
    if not hits:
        return []
    terms = query_terms(query)
    if not terms:
        return hits
    non_ascii = [t for t in terms if _has_non_ascii_word(t)]
    matched = [
        h for h in hits
        if any(t in _fold(f"{h.title} {h.url} {h.snippet}") for t in terms)
    ]
    if non_ascii:
        matched_script = [
            h for h in matched
            if any(t in _fold(f"{h.title} {h.snippet}") for t in non_ascii)
        ]
        if not matched_script and len(hits) >= 2:
            return []
    if matched:
        return hits
    hosts = {urlparse(h.url).netloc.removeprefix("www.") for h in hits}
    if len(hits) >= 2 or (hosts & _PORTAL_SPAM):
        return []
    return hits


def wiki_host_for(query: str) -> str:
    if re.search(r"[\u3040-\u30ff]", query):
        return "ja.wikipedia.org"
    if re.search(r"[\uac00-\ud7af]", query):
        return "ko.wikipedia.org"
    if re.search(r"[\u4e00-\u9fff]", query):
        return "zh.wikipedia.org"
    return "en.wikipedia.org"


def _page_relevant(title: str, extract: str, query: str, namespace: int) -> bool:
    blob = _fold(f"{title} {extract}")
    terms = query_terms(query)
    if namespace == 6:
        if title.startswith("File:ISS0"):
            return False
        non_num = [t for t in terms if not t.isdigit()]
        # Reject camera-number/digit-only matches (e.g. phone "9333" hitting "IMG 9333.jpg").
        if non_num and not any(t in blob for t in non_num):
            return False
        return True
    quoted = [
        q.strip() for q in re.findall(r'"([^"]{4,60})"', query)
        if sum(ch.isalpha() for ch in q) >= 4
    ]
    if quoted:
        non_generic = [q for q in quoted if _fold(q) not in {"comune di", "city of"}]
        if non_generic and not any(_fold(q) in blob for q in non_generic):
            return False
    if len(terms) >= 2 and not any(t in blob for t in terms):
        return False
    return True


def query_mediawiki(
    api_url: str, query: str, limit: int, timeout: float,
    hit_cls: Any, namespace: int = 0,
) -> list[Any]:
    cleaned = " ".join(re.sub(r"\bsite:\S+|\b(?:OR|AND)\b", " ", query).replace('"', "").split())
    if not cleaned:
        return []
    params = {
        "action": "query", "generator": "search", "gsrsearch": cleaned,
        "gsrnamespace": str(namespace), "gsrlimit": str(limit),
        "prop": "coordinates|info|extracts", "inprop": "url",
        "exintro": "1", "explaintext": "1", "exchars": "240", "format": "json",
    }
    resp = requests.get(api_url, params=params, headers=WIKI_HEADERS, timeout=min(timeout, 6.0))
    if resp.status_code >= 400:
        return []
    pages = (resp.json().get("query") or {}).get("pages") or {}
    ordered = sorted(pages.values(), key=lambda p: int(p.get("index") or 999))
    hits: list[Any] = []
    for page in ordered[:limit]:
        title = str(page.get("title") or "").strip()
        url = str(page.get("fullurl") or page.get("canonicalurl") or "").strip()
        extract = " ".join(str(page.get("extract") or "").split())
        if not title or not url or not _page_relevant(title, extract, query, namespace):
            continue
        coords = page.get("coordinates") or []
        snip = extract[:220]
        if isinstance(coords, list) and coords and isinstance(coords[0], dict):
            lat, lon = coords[0].get("lat"), coords[0].get("lon")
            if isinstance(lat, int | float) and isinstance(lon, int | float):
                snip = f"[coords: {float(lat):.6f},{float(lon):.6f}] {snip}".strip()
        hits.append(hit_cls(title[:300], url, snip[:500]))
    return hits


def _ecosia_get(query: str, timeout: float) -> Any:
    if cffi_requests is not None:
        return cffi_requests.get(
            ECOSIA_URL, params={"q": query}, impersonate="chrome",
            timeout=min(timeout, 6.0), allow_redirects=True,
        )
    return requests.get(
        ECOSIA_URL, params={"q": query}, headers={"User-Agent": "Mozilla/5.0 Chrome/125.0"},
        timeout=min(timeout, 6.0), allow_redirects=True,
    )


def parse_ecosia_results(text: str, limit: int, hit_cls: Any) -> list[Any]:
    """Parse Ecosia organic web cards (Google-backed), skipping Ecosia chrome."""
    blocks = re.findall(
        r'<div[^>]*data-test-id="mainline-result-web"[^>]*>(.*?)'
        r'(?=<div[^>]*data-test-id="mainline-result-web"|$)',
        text, re.S,
    )
    hits: list[Any] = []
    seen: set[str] = set()
    for block in blocks:
        link_m = re.search(
            r'data-test-id="result-link"[^>]+href="([^"]+)"'
            r'|href="([^"]+)"[^>]+data-test-id="result-link"',
            block,
        )
        if not link_m:
            continue
        url = html.unescape((link_m.group(1) or link_m.group(2)).strip())
        host = urlparse(url).netloc.lower()
        if not url.startswith(("http://", "https://")) or "ecosia.org" in host or url in seen:
            continue
        t_m = re.search(
            r'<a[^>]+data-test-id="result-title"[^>]*>(.*?)</a>|<h2[^>]*>(.*?)</h2>',
            block, re.S,
        )
        s_m = re.search(
            r'data-test-id="web-result-description"[^>]*>(.*?)</div>'
            r'|<p[^>]*class="[^"]*description[^"]*"[^>]*>(.*?)</p>',
            block, re.S,
        )
        raw_title = (t_m.group(1) or t_m.group(2)) if t_m else ""
        raw_snip = (s_m.group(1) or s_m.group(2)) if s_m else ""
        title = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw_title)).split())
        snip = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw_snip)).split())
        if not title:
            continue
        seen.add(url)
        hits.append(hit_cls(title[:300], url, snip[:500]))
        if len(hits) >= limit:
            break
    return hits


def fetch_ecosia(query: str, limit: int, timeout: float, hit_cls: Any) -> list[Any]:
    """Fetch Ecosia organic hits; if a quoted query returns empty, retry unquoted once."""
    for candidate in (query, " ".join(query.replace('"', "").split())):
        if not candidate:
            continue
        try:
            resp = _ecosia_get(candidate, timeout)
        except (*_REQUEST_ERRORS, ValueError):
            return []
        if int(getattr(resp, "status_code", 0)) >= 400:
            continue
        hits = filter_bing_honeypot(
            parse_ecosia_results(getattr(resp, "text", "") or "", limit, hit_cls),
            candidate,
        )
        if hits:
            return hits
        if '"' not in query:
            break
    return []


def _collect_mediawiki_hits(
    query: str, limit: int, timeout: float, hit_cls: Any, wiki_url: str,
) -> tuple[list[Any], list[Any], set[str]]:
    geotagged: list[Any] = []
    wiki_only: list[Any] = []
    seen: set[str] = set()
    urls = [COMMONS_URL]
    host = wiki_host_for(query)
    if host != "en.wikipedia.org":
        urls.append(f"https://{host}/w/api.php")
    urls.append(wiki_url)
    quoted = [
        q.strip() for q in re.findall(r'"([^"]{4,60})"', query)
        if sum(ch.isalpha() for ch in q) >= 4
    ]
    for api_url in urls:
        ns = 6 if api_url == COMMONS_URL else 0
        try:
            batch = query_mediawiki(api_url, query, limit, timeout, hit_cls, namespace=ns)
            if ns == 6 and not batch and quoted:
                # Commons gsrsearch AND-joins all query words; retry the core quoted phrase.
                batch = query_mediawiki(api_url, quoted[0], limit, timeout, hit_cls, namespace=ns)
        except (*_REQUEST_ERRORS, ValueError):
            continue
        for hit in batch:
            if hit.url in seen:
                continue
            seen.add(hit.url)
            target = geotagged if "[coords:" in (hit.snippet or "") else wiki_only
            target.append(hit)
            if len(geotagged) >= limit:
                return geotagged, wiki_only, seen
    return geotagged, wiki_only, seen


def fetch_wiki_and_commons(
    query: str, limit: int, timeout: float, hit_cls: Any,
    wiki_url: str = WIKI_URL,
) -> list[Any]:
    """Combine Wikimedia Commons geotags, localized Wikipedia, and Ecosia Google web hits."""
    hits, wiki_only, seen = _collect_mediawiki_hits(query, limit, timeout, hit_cls, wiki_url)
    if len(hits) < limit:
        for hit in fetch_ecosia(query, limit - len(hits), timeout, hit_cls):
            if hit.url not in seen:
                seen.add(hit.url)
                hits.append(hit)
    hits.extend(wiki_only[: max(0, limit - len(hits))])
    return hits[:limit]


_BING_HONEYPOT_UNTIL = 0.0
_BING_HONEYPOT_STREAK = 0
BING_HONEYPOT_COOLDOWN_S = 180.0


def bing_cooled_down() -> bool:
    return time.monotonic() < _BING_HONEYPOT_UNTIL


def note_bing_result(*, clean: bool) -> None:
    global _BING_HONEYPOT_UNTIL, _BING_HONEYPOT_STREAK
    if clean:
        _BING_HONEYPOT_STREAK = 0
        _BING_HONEYPOT_UNTIL = 0.0
        return
    _BING_HONEYPOT_STREAK += 1
    if _BING_HONEYPOT_STREAK >= 2:
        _BING_HONEYPOT_UNTIL = time.monotonic() + BING_HONEYPOT_COOLDOWN_S


def enrich_wiki_commons_files(
    query: str, hits: list[Any], limit: int, timeout: float, hit_cls: Any,
) -> list[Any]:
    """Attach geotagged Commons files when a matching multi-word Wikipedia entity has no coords."""
    if "site:commons.wikimedia.org" in query.lower() or any("[coords:" in (h.snippet or "") for h in hits):
        return hits
    q_terms = {tok for tok in query_terms(query) if len(tok) >= 4}
    wiki_title = ""
    for hit in hits:
        if "wikipedia.org/wiki/" not in (hit.url or "").lower():
            continue
        cleaned = hit.title.split(" – ")[0].split(" - ")[0].strip()
        words = cleaned.split()
        t_terms = {tok for tok in query_terms(cleaned) if len(tok) >= 4}
        if 2 <= len(words) <= 5 and (not q_terms or (q_terms & t_terms)):
            wiki_title = cleaned
            break
    if not wiki_title:
        return hits
    try:
        commons_hits = query_mediawiki(
            COMMONS_URL, f'"{wiki_title}"', min(2, limit), min(timeout, 4.0), hit_cls, namespace=6,
        )
    except (*_REQUEST_ERRORS, ValueError):
        return hits
    seen = {h.url for h in hits}
    merged = list(hits)
    for hit in commons_hits:
        if hit.url not in seen and hit.title.startswith("File:") and "[coords:" in (hit.snippet or ""):
            seen.add(hit.url)
            merged.append(hit)
    return merged
