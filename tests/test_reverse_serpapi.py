"""Offline unit tests for SerpAPI Google Lens reverse-image client."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from geo_rails import _reverse_serpapi as mod


def _make_img(path: Path) -> Path:
    Image.new("RGB", (64, 64), (10, 20, 30)).save(path, format="JPEG")
    return path


def test_parse_serpapi_lens_dedups_and_extracts_kg():
    payload = {
        "knowledge_graph": [{"title": "CN Tower", "subtitle": "Toronto, Canada"}],
        "exact_matches": [
            {"title": "CN Tower Wiki", "link": "https://en.wikipedia.org/wiki/CN_Tower", "source": "Wikipedia"},
        ],
        "visual_matches": [
            {"title": "CN Tower Dup", "link": "https://en.wikipedia.org/wiki/CN_Tower", "source": "Wikipedia"},
            {"title": "Toronto Skyline", "link": "https://example.com/toronto", "source": "Blog"},
        ],
    }
    hits, tags = mod.parse_serpapi_lens(payload, limit=5)
    assert tags == ("CN Tower (Toronto, Canada)",)
    assert len(hits) == 2
    assert hits[0].title == "CN Tower Wiki"
    assert hits[1].url == "https://example.com/toronto"


def test_serpapi_lens_returns_none_without_key(tmp_path, monkeypatch):
    img = _make_img(tmp_path / "q.jpg")
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    monkeypatch.setattr(mod, "KEY_FILE", tmp_path / "missing.key")
    assert mod.serpapi_lens_reverse(img) is None


def test_serpapi_lens_masks_key_on_error(tmp_path, monkeypatch):
    img = _make_img(tmp_path / "q.jpg")
    secret = "super_secret_key_12345"
    monkeypatch.setenv("SERPAPI_API_KEY", secret)
    monkeypatch.setattr(mod, "_upload_temp_image", lambda _b, _t: "https://x0.at/ok.jpg")

    def boom(*_args, **_kwargs):
        raise mod.requests.ConnectionError(f"failed with api_key={secret}")

    monkeypatch.setattr(mod.requests, "get", boom)
    res = mod.serpapi_lens_reverse(img)
    assert res is not None
    assert res.status == "error"
    assert secret not in (res.detail or "")


def test_serpapi_lens_ok_flow(tmp_path, monkeypatch):
    img = _make_img(tmp_path / "q.jpg")
    monkeypatch.setenv("SERPAPI_API_KEY", "test_key")
    monkeypatch.setattr(mod, "_upload_temp_image", lambda _b, _t: "https://x0.at/ok.jpg")
    resp = MagicMock(status_code=200)
    resp.json.return_value = {
        "visual_matches": [
            {"title": "Zocalo Mexico City", "link": "https://example.org/zocalo", "source": "Travel"},
        ],
    }
    monkeypatch.setattr(mod.requests, "get", lambda *_a, **_k: resp)
    res = mod.serpapi_lens_reverse(img)
    assert res is not None
    assert res.status == "ok"
    assert len(res.hits) == 1
    assert res.hits[0].title == "Zocalo Mexico City"
