"""Headless reverse-image search through Bing and Yandex.

Policy: a CAPTCHA or bot-check ends the run immediately with status
``blocked_captcha`` and a screenshot. Nothing is solved, clicked through or
retried around a challenge. Browser work is isolated from pure parsing helpers.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .visual import CAPTCHA_MARKERS

BLOCK_MARKERS = CAPTCHA_MARKERS + (
    "verify you are human",
    "press & hold",
    "are you a robot",
    "bot detection",
    "request blocked",
)
CHALLENGE_URL_MARKERS = ("/challenge", "captcha", "sorry/", "/showcaptcha")
MAX_HITS = 10
NAV_TIMEOUT_MS = 45_000


class ReverseError(RuntimeError):
    """A reverse-search engine could not be driven to a trustworthy result."""


@dataclass(frozen=True)
class Engine:
    name: str
    url: str
    result_selector: str
    open_selectors: tuple[str, ...] = ()
    expected_hosts: tuple[str, ...] = ()
    result_url_markers: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReverseHit:
    title: str
    url: str
    label: str | None = None


@dataclass(frozen=True)
class ReverseResult:
    engine: str
    status: str
    image: str
    results: tuple[ReverseHit, ...] = ()
    markers: tuple[str, ...] = ()
    screenshot: str | None = None
    detail: str | None = None
    page_url: str | None = None
    latency_s: float = 0.0


ENGINES = {
    "bing": Engine(
        "bing",
        "https://www.bing.com/visualsearch",
        "#b_results li h2 a, .b_ans .b_title a",
        ("button[aria-label*='image' i]", "a[aria-label*='image' i]"),
        expected_hosts=("bing.com",),
    ),
    "yandex": Engine(
        "yandex",
        "https://yandex.com/images/",
        ".CbirSites-ItemTitle a, .CbirSites-Item a[href^='http'], "
        ".serp-item__link, .cbir-sites-item a, a[href*='yandexsmartcamera']",
        (
            "button[aria-label*='camera' i]",
            "[data-testid='cbir-camera']",
            ".HeaderDesktopActions-Cbir",
        ),
        expected_hosts=("yandex.com", "yandex.ru", "ya.ru"),
        result_url_markers=("rpt=imageview", "cbir_id="),
    ),
    "lens": Engine(
        "lens",
        "https://www.google.com/imghp?hl=en",
        "a[href^='http']",
        ("[aria-label*='Search by image' i]", "[data-base-lens-url]"),
        expected_hosts=("google.com", "lens.google.com"),
        result_url_markers=("vsrid=", "udm=26", "lens.google.com/search"),
    ),
}

_CHROME_HOST_SUFFIXES: dict[str, tuple[str, ...]] = {
    "yandex": ("yandex.com", "yandex.ru", "yandex.net", "ya.ru", "yastatic.net"),
    "bing": ("bing.com", "microsoft.com", "msn.com", "live.com"),
    "lens": ("google.com", "gstatic.com", "googleusercontent.com", "googleapis.com"),
}


def off_domain_redirect(config: Engine, page_url: str) -> str | None:
    """Return a reason string when navigation left the engine's expected hosts."""
    if not config.expected_hosts:
        return None
    host = (urlparse(page_url).hostname or "").lower()
    if not host:
        return None
    if any(host == h or host.endswith("." + h) for h in config.expected_hosts):
        return None
    return f"redirected off engine host to {host} ({page_url})"


_DIM_PILL_RE = re.compile(r"^\d+\s*[×xX]\s*\d+$")


def filter_engine_anchors(
    engine_name: str, pairs: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Drop engine navigation/chrome links and dimension-only image thumbnails."""
    chrome = _CHROME_HOST_SUFFIXES.get(engine_name, ())
    kept: list[tuple[str, str]] = []
    for title, url in pairs:
        clean_title = " ".join((title or "").split())
        if not clean_title or _DIM_PILL_RE.match(clean_title):
            continue
        if not url.startswith(("http://", "https://")):
            continue
        host = (urlparse(url).hostname or "").lower()
        if any(host == bad or host.endswith("." + bad) for bad in chrome):
            continue
        kept.append((clean_title, url))
    return kept


def blocked_markers(text: str, page_url: str) -> tuple[str, ...]:
    """Pure CAPTCHA classifier; returns the exact markers that fired."""
    lowered = text.lower()
    hits = tuple(marker for marker in BLOCK_MARKERS if marker in lowered)
    url_hits = tuple(
        marker for marker in CHALLENGE_URL_MARKERS if marker in page_url.lower()
    )
    return hits + url_hits


def visual_labels(text: str, limit: int = 5) -> tuple[str, ...]:
    """Yandex states its detected labels inline; keep them ahead of img alts."""
    match = re.search(
        r"image appears to contain(.+?)(?:similar images|sites|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return ()
    words = [word for word in match.group(1).split() if word.isalpha()]
    return (" ".join(words[:limit]),) if words else ()


def parse_hits(
    anchor_pairs: list[tuple[str, str]], labels: list[str] | None = None
) -> list[ReverseHit]:
    """Deduplicate visible result anchors; labels are optional visual tags."""
    clean_labels = [label.strip() for label in labels or [] if label.strip()][:5]
    hits: list[ReverseHit] = []
    seen: set[str] = set()
    for title, url in anchor_pairs:
        title = " ".join(title.split())
        if not title or not url.startswith(("http://", "https://")):
            continue
        if url in seen:
            continue
        seen.add(url)
        label = clean_labels[len(hits) % len(clean_labels)] if clean_labels else None
        hits.append(ReverseHit(title[:300], url, label))
        if len(hits) >= MAX_HITS:
            break
    return hits


def _screenshot(page: Any, root: Path, engine: str, suffix: str) -> str:
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{engine}_{suffix}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.png"
    page.screenshot(path=str(path), full_page=False)
    return str(path)


def _body_text(page: Any) -> str:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    try:
        return page.inner_text("body", timeout=5_000)
    except PlaywrightTimeoutError:
        return ""


def _check_block(page: Any, root: Path, engine: str) -> tuple[str, str] | None:
    markers = blocked_markers(_body_text(page), page.url)
    if not markers:
        return None
    shot = _screenshot(page, root, engine, "blocked")
    return shot, "forwarded to challenge: " + ", ".join(markers[:4])


def _try_open_upload(page: Any, config: Engine) -> bool:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    for selector in config.open_selectors:
        opener = page.locator(selector).first
        if opener.count():
            try:
                opener.click(timeout=5_000)
                page.wait_for_timeout(1_200)
            except PlaywrightTimeoutError:
                continue
            else:
                return True
    return False


def _wait_for_result_url(page: Any, markers: tuple[str, ...], max_ms: int = 12_000) -> str:
    if not markers:
        page.wait_for_timeout(4_000)
        return "ok"
    deadline = time.monotonic() + max_ms / 1000.0
    while time.monotonic() < deadline:
        cur = page.url.lower()
        if any(m in cur for m in markers):
            return "ok"
        if any(m in cur for m in CHALLENGE_URL_MARKERS):
            return "blocked"
        page.wait_for_timeout(500)
    return "timeout"


def _upload(page: Any, config: Engine, image: Path) -> None:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    # Allow SSR-rendered file inputs (e.g. Yandex Smart Camera) to finish JS hydration
    # before dispatching the change event.
    with contextlib.suppress(PlaywrightTimeoutError):
        page.wait_for_load_state("load", timeout=6_000)
    page.wait_for_timeout(1_800)
    files = page.locator("input[type=file]")
    if files.count() == 0:
        with contextlib.suppress(PlaywrightTimeoutError):
            files.first.wait_for(state="attached", timeout=4_000)
    if files.count() == 0:
        _try_open_upload(page, config)
    files = page.locator("input[type=file]")
    if files.count() == 0:
        raise ReverseError("page exposes no file input for image upload")
    files.first.set_input_files(str(image), timeout=15_000)
    wait_status = _wait_for_result_url(page, config.result_url_markers, max_ms=8_000)
    if wait_status == "blocked":
        return
    if wait_status == "timeout":
        # Reset file input value so a retry actually fires the DOM change event.
        with contextlib.suppress(PlaywrightError, PlaywrightTimeoutError):
            files.first.set_input_files([], timeout=5_000)
        _try_open_upload(page, config)
        files = page.locator("input[type=file]")
        if files.count() > 0:
            files.first.set_input_files(str(image), timeout=15_000)
            _wait_for_result_url(page, config.result_url_markers, max_ms=10_000)
    page.wait_for_timeout(2_500)


def _blocked_result(
    page: Any,
    config: Engine,
    source: Path,
    started: float,
    blocked: tuple[str, str],
) -> ReverseResult:
    shot, detail = blocked
    return ReverseResult(
        config.name,
        "blocked_captcha",
        str(source),
        markers=blocked_markers(_body_text(page), page.url),
        screenshot=shot,
        detail=detail,
        page_url=page.url,
        latency_s=round(time.monotonic() - started, 3),
    )


def _wait_results(page: Any, config: Engine) -> None:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    try:
        page.wait_for_selector(config.result_selector, timeout=15_000)
    except PlaywrightTimeoutError:
        page.wait_for_timeout(2_000)


def _collect(page: Any, config: Engine) -> tuple[list[tuple[str, str]], list[str]]:
    from playwright.sync_api import Error as PlaywrightError

    links: list[tuple[str, str]] = []
    for node in page.locator(config.result_selector).all()[:40]:
        try:
            href = node.get_attribute("href")
            title = node.inner_text()
        except PlaywrightError as exc:
            if "detached" not in str(exc).lower():
                raise
            continue
        if href:
            links.append((title, href))
    if not filter_engine_anchors(config.name, links):
        # Fallback: extract external http(s) links from the rendered results page.
        try:
            raw_pairs = page.evaluate(
                """() => Array.from(document.querySelectorAll('a[href^="http"]'))
                   .map(a => [(a.innerText || a.getAttribute('title') || '').trim().slice(0, 200), a.href])
                   .filter(x => x[0] && x[1])
                   .slice(0, 80)"""
            )
        except PlaywrightError:
            raw_pairs = []
        if isinstance(raw_pairs, list):
            links.extend((str(t), str(u)) for t, u in raw_pairs if isinstance(t, str) and isinstance(u, str))
    filtered = filter_engine_anchors(config.name, links)
    labels = [
        alt
        for alt in page.locator("img[alt]").evaluate_all(
            "els => els.slice(0, 30).map(e => e.alt)"
        )
        if isinstance(alt, str)
    ]
    return filtered, labels


def search(
    engine_name: str,
    image: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    timeout: float = 90.0,
    profile_dir: str | os.PathLike[str] | None = None,
) -> ReverseResult:
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    from playwright.sync_api import sync_playwright

    config = ENGINES.get(engine_name)
    if config is None:
        raise ValueError(f"unknown reverse engine: {engine_name}")
    source = Path(image)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    root, started = Path(out_dir), time.monotonic()
    nav_ms = max(5_000, min(int(timeout * 1000), NAV_TIMEOUT_MS * 2))
    exe = (os.environ.get("GEO_RAILS_CHROMIUM") or shutil.which("chromium")
           or shutil.which("chromium-browser") or shutil.which("google-chrome"))
    launch_kw: dict[str, Any] = {
        "headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage"],
        **({"executable_path": exe} if exe else {}),
    }
    ua = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
    try:
        with sync_playwright() as playwright:
            browser = None
            ctx = None
            if profile_dir:
                ctx = playwright.chromium.launch_persistent_context(
                    str(Path(profile_dir).expanduser()),
                    user_agent=ua,
                    viewport={"width": 1280, "height": 900},
                    locale="en-GB",
                    **launch_kw,
                )
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
            else:
                browser = playwright.chromium.launch(**launch_kw)
                page = browser.new_page(
                    user_agent=ua,
                    viewport={"width": 1280, "height": 900},
                    locale="en-GB",
                )
            page.set_default_timeout(nav_ms)
            try:
                page.goto(config.url, wait_until="domcontentloaded", timeout=nav_ms)
                if blocked := _check_block(page, root, config.name):
                    return _blocked_result(page, config, source, started, blocked)
                if redir := off_domain_redirect(config, page.url):
                    shot = _screenshot(page, root, config.name, "unavailable")
                    return ReverseResult(
                        config.name,
                        "unavailable",
                        str(source),
                        screenshot=shot,
                        detail=redir,
                        page_url=page.url,
                        latency_s=round(time.monotonic() - started, 3),
                    )
                _upload(page, config, source)
                _wait_results(page, config)
                if blocked := _check_block(page, root, config.name):
                    return _blocked_result(page, config, source, started, blocked)
                pairs, labels = _collect(page, config)
                hits = parse_hits(pairs, list(visual_labels(_body_text(page))) + labels)
                shot = None if hits else _screenshot(page, root, config.name, "empty")
                return ReverseResult(
                    config.name,
                    "ok" if hits else "empty",
                    str(source),
                    tuple(hits),
                    screenshot=shot,
                    detail=None if hits else "no result anchors matched",
                    page_url=page.url,
                    latency_s=round(time.monotonic() - started, 3),
                )
            finally:
                with contextlib.suppress(PlaywrightError, OSError):
                    page.close()
                if ctx is not None:
                    with contextlib.suppress(PlaywrightError, OSError):
                        ctx.close()
                if browser is not None:
                    with contextlib.suppress(PlaywrightError, OSError):
                        browser.close()
    except (PlaywrightError, PlaywrightTimeoutError, OSError) as exc:
        raise ReverseError(f"{config.name} reverse search failed: {exc}") from exc


def aggregate_hits(
    items: Iterable[dict[str, Any]], limit: int = MAX_HITS
) -> list[dict[str, str]]:
    """Merge engine rows into one URL-deduped list for the detective."""
    merged: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        url = item.get("url")
        title = item.get("title")
        if not isinstance(url, str) or not isinstance(title, str):
            continue
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        snippet = item.get("snippet")
        engine = item.get("engine")
        merged.append({
            "title": title[:300],
            "url": url,
            "snippet": snippet[:500] if isinstance(snippet, str) else "",
            "engine": engine if isinstance(engine, str) else "unknown",
        })
        if len(merged) >= limit:
            break
    return merged


def yandex_reverse(image_path: str | os.PathLike[str], timeout: float = 15.0) -> Any:
    """Public direct-HTTP Yandex entry (delegates to the pure parser module)."""
    from ._reverse_engines import yandex_reverse as _yandex
    return _yandex(image_path, timeout=timeout)


def lens_reverse(image_path: str | os.PathLike[str], timeout: float = 15.0) -> Any:
    """Public direct-HTTP Google Lens entry."""
    from ._reverse_engines import lens_reverse as _lens
    return _lens(image_path, timeout=timeout)


def search_all(
    image: str | os.PathLike[str],
    out_dir: str | os.PathLike[str],
    *,
    engines: tuple[str, ...] = ("bing", "yandex"),
    timeout: float = 90.0,
) -> list[dict[str, object]]:
    payload: list[dict[str, object]] = []
    for name in engines:
        try:
            result = search(name, image, out_dir, timeout=timeout)
        except ReverseError as exc:
            payload.append(
                asdict(ReverseResult(name, "error", str(image), detail=str(exc)))
            )
            continue
        payload.append(asdict(result))
    return payload
