"""Offline tests for the DuckDuckGo text-search boundary."""

from __future__ import annotations

import requests

from geo_rails import web_search

DDG_HTML = """
<div class="result results_links">
  <a rel="nofollow" class="result__a"
     href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fcold&amp;rut=x">
     COLD &amp; Coldlux studio
  </a>
  <a class="result__snippet" href="https://example.com/cold">
     Shopfront on Princelet Street, London.
  </a>
</div>
<div class="result">
  <a class="result__a" href="https://example.org/two">Second result</a>
  <a class="result__snippet" href="https://example.org/two">Another snippet</a>
</div>
"""

DDG_LITE = """
<table>
  <tr><td><a rel="nofollow" class="result-link"
      href="//duckduckgo.com/l/?uddg=https%3A%2F%2Flite.example%2Fone">Lite hit</a></td></tr>
  <tr><td class="result-snippet">A lite snippet</td></tr>
</table>
"""


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200) -> None:
        self.text = text
        self.status_code = status_code
        self.url = "https://html.duckduckgo.com/html/"


def test_parse_html_results_and_unwrap_urls():
    hits = web_search.parse_results(DDG_HTML, limit=8)
    assert [hit.url for hit in hits] == ["https://example.com/cold",
                                         "https://example.org/two"]
    assert hits[0].title == "COLD & Coldlux studio"
    assert "Princelet" in hits[0].snippet


def test_parse_lite_results():
    hits = web_search.parse_results(DDG_LITE, limit=8)
    assert len(hits) == 1
    assert hits[0].url == "https://lite.example/one"
    assert hits[0].snippet == "A lite snippet"


def test_parse_empty_and_malformed_returns_nothing():
    assert web_search.parse_results("", limit=5) == []
    assert web_search.parse_results("<html><a class='result__a'>no href</a>",
                                    limit=5) == []


def test_unwrap_url_rejects_relative_and_decodes_ddg():
    assert web_search.unwrap_url("/relative") is None
    assert web_search.unwrap_url(
        "//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.test%2Fx"
    ) == "https://a.test/x"


def test_search_web_text_blank_query():
    payload = web_search.search_web_text("   ")
    assert payload["ok"] is False
    assert payload["count"] == 0
    assert "blank" in payload["error"]


def test_search_web_text_falls_back_to_lite(monkeypatch):
    calls: list[str] = []

    def fake_post(url: str, _query: str, *, timeout: float) -> FakeResponse:
        calls.append(url)
        assert timeout == 3.0
        if url == web_search.HTML_URL:
            return FakeResponse("unusual traffic captcha")
        return FakeResponse(DDG_LITE)

    monkeypatch.setattr(web_search, "_post", fake_post)
    payload = web_search.search_web_text("COLD studio", max_results=6, timeout=3.0)
    assert payload["ok"] is True
    assert payload["count"] == 1
    assert payload["results"][0]["url"] == "https://lite.example/one"
    assert calls == [web_search.HTML_URL, web_search.LITE_URL]


def test_search_web_text_reports_network_failure(monkeypatch):
    def boom(*_a, **_k) -> FakeResponse:
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(web_search, "_post", boom)
    monkeypatch.setattr(web_search, "_bing_get", boom)
    monkeypatch.setattr(web_search, "_fetch_wiki", boom)
    payload = web_search.search_web_text("anything")
    assert payload["ok"] is False
    assert payload["results"] == []
    assert "ConnectionError" in payload["error"]


def test_search_web_text_empty_endpoints(monkeypatch):
    monkeypatch.setattr(web_search, "_post",
                        lambda *_a, **_k: FakeResponse("<html>nothing</html>"))
    monkeypatch.setattr(web_search, "_bing_get",
                        lambda *_a, **_k: FakeResponse("<html>nothing</html>"))
    monkeypatch.setattr(web_search, "_fetch_wiki", lambda *_a, **_k: [])
    payload = web_search.search_web_text("x")
    assert payload["ok"] is False
    assert payload["count"] == 0
    assert "no parsable results" in payload["error"]


def test_parse_bing_results_and_fallback(monkeypatch):
    import base64
    b64 = base64.urlsafe_b64encode(b"https://london.example/miriam-moses").decode().rstrip("=")
    bing_html = (
        '<li class="b_algo"><h2>'
        f'<a href="https://www.bing.com/ck/a?!&amp;u=a1{b64}&amp;ntb=1">'
        "Miriam Moses &amp; plaque</a></h2>"
        "<p>Blue plaque in Whitechapel, London.</p></li>"
    )
    hits = web_search.parse_bing_results(bing_html, limit=5)
    assert len(hits) == 1
    assert hits[0].url == "https://london.example/miriam-moses"
    assert hits[0].title == "Miriam Moses & plaque"
    assert "Whitechapel" in hits[0].snippet

    monkeypatch.setattr(web_search, "_post",
                        lambda *_a, **_k: FakeResponse("<html>empty</html>"))
    monkeypatch.setattr(web_search, "_bing_get",
                        lambda *_a, **_k: FakeResponse(bing_html))
    payload = web_search.search_web_text("Meriam Moys plaque")
    assert payload["ok"] is True
    assert payload["results"][0]["url"] == "https://london.example/miriam-moses"


def test_parse_bing_rejects_no_results_and_retries_unquoted(monkeypatch):
    no_res = (
        '<li class="b_no">There are no results for <b>"bad" quote</b></li>'
        '<li class="b_algo"><h2><a href="https://spam.example/x">Amazon</a></h2></li>'
    )
    assert web_search.parse_bing_results(no_res) == []
    seen: list[str] = []

    def fake_bing(q: str, *, timeout: float) -> FakeResponse:
        seen.append(q)
        if '"' in q:
            return FakeResponse(no_res)
        return FakeResponse(
            '<li class="b_algo"><h2><a href="https://real.example/hit">Real</a></h2></li>'
        )

    monkeypatch.setattr(web_search, "_post", lambda *_a, **_k: FakeResponse("<html></html>"))
    monkeypatch.setattr(web_search, "_bing_get", fake_bing)
    payload = web_search.search_web_text('"Kiemelis" tavern Lithuania')
    assert payload["ok"] is True
    assert seen == ['"Kiemelis" tavern Lithuania', "Kiemelis tavern Lithuania"]
    assert payload["results"][0]["url"] == "https://real.example/hit"
