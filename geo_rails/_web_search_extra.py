"""Honeypot filter and MediaWiki/Wikimedia Commons helpers for web_search."""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from urllib.parse import urlparse

import requests

COMMONS_URL = "https://commons.wikimedia.org/w/api.php"
WIKI_URL = "https://en.wikipedia.org/w/api.php"
WIKI_HEADERS = {"User-Agent": "geo-rails/1.0"}
_STOP_TERMS = frozenset({"and", "the", "for", "with", "site", "inurl", "intitle", "or"})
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
    if namespace == 6:
        return True
    quoted = [q.strip() for q in re.findall(r'"([^"]{4,60})"', query) if len(q.strip()) >= 4]
    blob = _fold(f"{title} {extract}")
    if quoted:
        non_generic = [q for q in quoted if _fold(q) not in {"comune di", "city of"}]
        if non_generic and not any(_fold(q) in blob for q in non_generic):
            return False
    terms = query_terms(query)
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


def fetch_wiki_and_commons(
    query: str, limit: int, timeout: float, hit_cls: Any,
    wiki_url: str = WIKI_URL,
) -> list[Any]:
    hits: list[Any] = []
    seen: set[str] = set()
    urls = [COMMONS_URL]
    host = wiki_host_for(query)
    if host != "en.wikipedia.org":
        urls.append(f"https://{host}/w/api.php")
    urls.append(wiki_url)
    quoted = [q.strip() for q in re.findall(r'"([^"]{4,60})"', query) if len(q.strip()) >= 4]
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
            hits.append(hit)
            if len(hits) >= limit:
                return hits
    return hits
