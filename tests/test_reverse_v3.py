"""Offline tests for direct-HTTP Yandex/Lens reverse search."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests
from PIL import Image

from geo_rails import _reverse_engines as engines


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200,
                 url: str = "https://yandex.com/images/search") -> None:
        self.text = text
        self.status_code = status_code
        self.url = url


YANDEX_JSON = """
{"cbirId": "abc123", "tags": ["tower", "skyline"],
 "sites": [{"title": "London skyline", "url": "https://example.com/london",
            "snippet": "A tower by the river"},
           {"title": "Duplicate", "url": "https://example.com/london",
            "snippet": "dup"}]}
"""

YANDEX_HTML = """
<div class="CbirSites-Item">
  <a class="CbirSites-ItemTitle" href="https://example.org/site">Yandex site hit</a>
</div>
<p>Image appears to contain Baltic bollard white band Similar images Sites</p>
<script>var cbirId = "xyz789";</script>
"""

LENS_HTML = """
<div class="lens-result"><a class="lens-result" href="https://lens.example/a">
  Lens landmark hit</a></div>
<script>{"title":"Script title","url":"https://lens.example/b"}</script>
"""


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "query.png"
    Image.new("RGB", (120, 90), (40, 60, 80)).save(path)
    return path


def test_parse_yandex_json_typed_and_deduped():
    page = engines.parse_yandex_json(YANDEX_JSON)
    assert page.cbir_id == "abc123"
    assert page.tags == ("tower", "skyline")
    assert [hit.url for hit in page.hits] == ["https://example.com/london"]
    assert page.hits[0].snippet == "A tower by the river"


def test_parse_yandex_html_and_dispatcher():
    page = engines.parse_yandex_html(YANDEX_HTML)
    assert page.hits[0].url == "https://example.org/site"
    assert page.tags == ("Baltic bollard white band",)
    assert page.cbir_id == "xyz789"
    assert engines.parse_yandex_text(YANDEX_JSON).cbir_id == "abc123"
    assert engines.parse_yandex_text(YANDEX_HTML).hits[0].url.endswith("/site")


def test_parse_yandex_json_malformed_raises():
    with pytest.raises(ValueError, match="not JSON"):
        engines.parse_yandex_json("not json")


def test_parse_lens_html_anchors_and_script_fallback():
    page = engines.parse_lens_html(LENS_HTML)
    assert page.hits[0].url == "https://lens.example/a"
    assert page.hits[0].title == "Lens landmark hit"
    script_only = engines.parse_lens_html(
        '<script>{"title":"Script title","url":"https://lens.example/b"}</script>'
    )
    assert script_only.hits[0].url == "https://lens.example/b"


def test_detect_block_is_clean_and_never_bypasses():
    assert engines.detect_block("Please solve this CAPTCHA", "x") == "blocked_captcha"
    assert engines.detect_block("normal", "https://x/sorry/") == "blocked_captcha"
    assert engines.detect_block("request blocked", "https://x/") == "blocked"
    assert engines.detect_block("normal results", "https://x/") is None


def test_yandex_reverse_reports_captcha(tmp_path, monkeypatch):
    source = _image(tmp_path)
    monkeypatch.setattr(
        engines, "_post",
        lambda *_a, **_k: FakeResponse("<html>Please solve this CAPTCHA</html>"),
    )
    result = engines.yandex_reverse(source, timeout=2.0)
    assert result.status == "blocked_captcha"
    assert result.hits == ()


def test_lens_reverse_parses_hits(tmp_path, monkeypatch):
    source = _image(tmp_path)
    monkeypatch.setattr(engines, "_post",
                        lambda *_a, **_k: FakeResponse(LENS_HTML))
    result = engines.lens_reverse(source, timeout=2.0)
    assert result.status == "ok"
    assert result.hits[0].url == "https://lens.example/a"


def test_engine_http_error_is_structured(tmp_path, monkeypatch):
    source = _image(tmp_path)
    monkeypatch.setattr(engines, "_post",
                        lambda *_a, **_k: FakeResponse("down", status_code=503))
    result = engines.yandex_reverse(source, timeout=2.0)
    assert result.status == "error"
    assert "HTTP 503" in result.detail


def test_engine_network_error_is_structured(tmp_path, monkeypatch):
    source = _image(tmp_path)

    def boom(*_a, **_k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(engines, "_post", boom)
    result = engines.lens_reverse(source, timeout=2.0)
    assert result.status == "error"
    assert "ConnectionError" in result.detail


def test_missing_image_and_engine_isolation(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        engines.yandex_reverse(tmp_path / "missing.png", timeout=1.0)

    def left(_path, timeout=15.0):
        return engines.EngineResult("yandex", "ok", (engines.Hit("a", "https://a"),))

    def right(_path, timeout=15.0):
        raise engines.EngineError("lens down")

    monkeypatch.setattr(engines, "yandex_reverse", left)
    monkeypatch.setattr(engines, "lens_reverse", right)
    results = engines.reverse_engines(tmp_path / "anything", timeout=1.0)
    assert [item.status for item in results] == ["ok", "error"]


def test_post_uses_curl_mime_when_cffi_available(monkeypatch):
    calls: list[dict] = []

    class FakeMime:
        def __init__(self) -> None:
            self.parts: list[tuple] = []

        def addpart(self, **kwargs) -> None:
            self.parts.append(kwargs)

    class FakeCffi:
        @staticmethod
        def post(url, **kwargs):
            calls.append({"url": url, **kwargs})
            return FakeResponse("ok", url=url)

    monkeypatch.setattr(engines, "CurlMime", FakeMime)
    monkeypatch.setattr(engines, "cffi_requests", FakeCffi)
    resp = engines._post("https://example.test/up",
                         files={"upfile": ("q.jpg", b"jpg", "image/jpeg")}, timeout=4.0)
    assert resp.text == "ok"
    assert len(calls) == 1 and "files" not in calls[0]
    assert calls[0]["multipart"].parts[0]["name"] == "upfile"


def test_aggregate_hits_dedupes_caps_and_keeps_snippet():
    from geo_rails import reverse

    rows = [
        {"title": "A", "url": "https://a.test/1", "snippet": "s1", "engine": "yandex"},
        {"title": "A2", "url": "https://a.test/1", "snippet": "s2", "engine": "lens"},
        {"title": "B", "url": "javascript:void(0)", "snippet": "", "engine": "bing"},
        {"title": "C", "url": "https://c.test/2", "snippet": "", "engine": "bing"},
    ]
    rows += [{"title": f"T{i}", "url": f"https://x.test/{i}",
              "snippet": "", "engine": "lens"} for i in range(15)]
    merged = reverse.aggregate_hits(rows)
    assert len(merged) == reverse.MAX_HITS
    assert merged[0]["engine"] == "yandex"
    assert merged[0]["snippet"] == "s1"
    assert all(row["url"].startswith("http") for row in merged)
