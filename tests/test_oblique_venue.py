"""TDD tests for geo_rails.oblique_venue (Wikidata P18 exteriors + 45-deg / z19 aerial)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from geo_rails import oblique_venue


def _jpeg_bytes(width: int = 256, height: int = 256, seed: int = 13) -> bytes:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@dataclass
class _FakeResponse:
    status_code: int = 200
    content: bytes = b""
    _json: Any = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _FakeSession:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[str] = []

    def get(self, url: str, params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None, timeout: float | None = None,
            allow_redirects: bool = True):
        self.calls.append(url)
        return self._handler(url, params, headers)


def test_fetch_wikidata_geo_photos_resolves_p18_and_skips_svg(tmp_path: Path) -> None:
    jpg = _jpeg_bytes(400, 300, seed=4)

    def handler(url: str, params, headers):
        if params and params.get("list") == "geosearch":
            return _FakeResponse(200, _json={
                "query": {"geosearch": [
                    {"title": "Q101", "lat": 51.5130, "lon": -0.1279, "dist": 18.5},
                    {"title": "Q102", "lat": 51.5132, "lon": -0.1281, "dist": 35.0},
                ]}
            })
        if params and params.get("action") == "wbgetentities":
            return _FakeResponse(200, _json={
                "entities": {
                    "Q101": {
                        "labels": {"en": {"value": "Historic Brick Theatre"}},
                        "claims": {
                            "P18": [{"mainsnak": {"datavalue": {"value": "Historic_Brick_Theatre.jpg"}}}],
                        },
                    },
                    "Q102": {
                        "labels": {"en": {"value": "Vector Logo"}},
                        "claims": {
                            "P18": [{"mainsnak": {"datavalue": {"value": "Logo.svg"}}}],
                        },
                    },
                }
            })
        if "Special:FilePath/Historic_Brick_Theatre.jpg" in url:
            return _FakeResponse(200, content=jpg)
        return _FakeResponse(404)

    views = oblique_venue.fetch_wikidata_geo_photos(
        51.5129, -0.1280, tmp_path, radius_m=200.0, max_views=5, session=_FakeSession(handler),
    )
    assert len(views) == 1
    assert views[0]["source"] == "wikidata"
    assert views[0]["panoid"] == "Q101"
    assert views[0]["title"] == "Historic Brick Theatre"
    assert Path(views[0]["path"]).is_file()


def test_fetch_oblique_aerial_uses_bing_birdseye_when_keyed(tmp_path: Path) -> None:
    jpg = _jpeg_bytes(512, 384, seed=21)

    def handler(url: str, params, headers):
        assert "Birdseye" in url
        return _FakeResponse(200, content=jpg)

    res = oblique_venue.fetch_oblique_aerial(
        51.5129, -0.1280, tmp_path, bearings=(0, 90, 180, 270),
        bing_key="fake-key", session=_FakeSession(handler),
    )
    assert res["mode"] == "bing_birdseye"
    assert res["count"] == 4
    assert all(Path(v["path"]).is_file() for v in res["views"])


def test_fetch_oblique_aerial_falls_back_to_esri_z19_courtyard_mosaic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("BING_MAPS_KEY", raising=False)
    tile_jpg = _jpeg_bytes(256, 256, seed=31)

    def handler(url: str, params, headers):
        assert "World_Imagery/MapServer/tile/19/" in url
        return _FakeResponse(200, content=tile_jpg)

    res = oblique_venue.fetch_oblique_aerial(
        51.5129, -0.1280, tmp_path, zoom=19, bearings=(0, 90), session=_FakeSession(handler),
    )
    assert res["mode"] == "esri_z19_courtyard"
    assert res["count"] == 2
    assert "earth.google.com/web/@51.512900,-0.128000" in res["earth_3d_url"]
    assert all(Path(v["path"]).is_file() for v in res["views"])


def test_oblique_venue_rejects_invalid_coords(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        oblique_venue.fetch_oblique_aerial(float("nan"), -0.12, tmp_path)
    with pytest.raises(ValueError):
        oblique_venue.fetch_wikidata_geo_photos(51.5, -0.12, tmp_path, radius_m=-5.0)
