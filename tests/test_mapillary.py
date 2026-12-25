"""Offline tests for Mapillary Graph API v4 tiling, parsing and street_api wiring."""

from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from geo_rails import mapillary, street_api


def _jpeg_bytes(w: int = 320, h: int = 160) -> bytes:
    buf = BytesIO()
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = ((x * 5) % 256, (y * 7) % 256, ((x + y) * 3) % 256)
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _FakeReply:
    def __init__(self, payload=None, content=b"", status=200):
        self._payload = payload
        self.content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _FakeSession:
    def __init__(self, json_payload, img_bytes):
        self.json_payload = json_payload
        self.img_bytes = img_bytes
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if "graph.mapillary.com" in url:
            return _FakeReply(payload=self.json_payload)
        return _FakeReply(content=self.img_bytes)


def test_tile_bbox_respects_jan2026_cap():
    bbox = mapillary.bbox_from_radius(52.373, 4.893, 1200.0)
    tiles = mapillary.tile_bbox(bbox, max_deg=0.009)
    assert len(tiles) >= 4
    for w, s, e, n in tiles:
        assert e - w <= 0.009 + 1e-9
        assert n - s <= 0.009 + 1e-9


def test_parse_prefers_computed_geometry_and_compass():
    payload = {
        "data": [
            {
                "id": "m123",
                "geometry": {"coordinates": [4.890, 52.370]},
                "computed_geometry": {"coordinates": [4.893, 52.373]},
                "compass_angle": 10.0,
                "computed_compass_angle": 145.5,
                "is_pano": True,
                "thumb_1024_url": "https://img.example/m123.jpg",
                "captured_at": 1700000000000,
            }
        ]
    }
    photos = mapillary.parse_mapillary_images(payload)
    assert len(photos) == 1
    assert photos[0].lat == pytest.approx(52.373)
    assert photos[0].lon == pytest.approx(4.893)
    assert photos[0].heading == pytest.approx(145.5)
    assert photos[0].is_pano is True
    assert photos[0].date is not None


def test_fetch_mapillary_views_and_street_api_integration(tmp_path, monkeypatch):
    monkeypatch.delenv("MAPILLARY_TOKEN", raising=False)
    missing_file = tmp_path / "no_token"
    monkeypatch.setattr(mapillary, "TOKEN_FILE", missing_file)
    sess = _FakeSession({"data": []}, _jpeg_bytes())
    assert mapillary.fetch_mapillary_views(sess, 52.373, 4.893, tmp_path, (0, 90), 80.0) == []

    token_file = tmp_path / "mapillary.token"
    token_file.write_text("MLY|file-token\n", encoding="utf-8")
    monkeypatch.setattr(mapillary, "TOKEN_FILE", token_file)
    assert mapillary.resolve_token() == "MLY|file-token"
    assert mapillary.resolve_token("MLY|explicit") == "MLY|explicit"

    monkeypatch.setenv("MAPILLARY_TOKEN", "MLY|test-token")
    payload = {
        "data": [
            {
                "id": "pano42",
                "computed_geometry": {"coordinates": [4.8931, 52.3731]},
                "computed_compass_angle": 90.0,
                "is_pano": True,
                "thumb_1024_url": "https://img.example/pano42.jpg",
            }
        ]
    }
    sess2 = _FakeSession(payload, _jpeg_bytes(400, 200))
    views = street_api.fetch_street_views(
        52.373, 4.893, tmp_path, headings=(0, 180),
        sources=("mapillary",), radius_m=80.0, session=sess2,
    )
    assert len(views) == 2
    assert all(v["source"] == "mapillary" and v["status"] == "ok" for v in views)
    assert any("OAuth MLY|test-token" in str(c[1].get("headers")) for c in sess2.calls)


def test_fetch_mapillary_features(monkeypatch):
    monkeypatch.setenv("MAPILLARY_TOKEN", "MLY|test-token")
    payload = {
        "data": [
            {
                "id": "f1",
                "object_value": "regulatory--stop--g1",
                "geometry": {"coordinates": [4.8932, 52.3732]},
            }
        ]
    }
    sess = _FakeSession(payload, b"")
    feats = mapillary.fetch_mapillary_features(
        sess, 52.373, 4.893, 100.0, object_values=("regulatory--stop--g1",)
    )
    assert len(feats) == 1
    assert feats[0]["object_value"] == "regulatory--stop--g1"


def test_partial_tile_failure_preserves_other_tiles_and_401_fails_fast(tmp_path, monkeypatch):
    import requests

    from geo_rails._street_errors import StreetApiError

    monkeypatch.setenv("MAPILLARY_TOKEN", "MLY|test-token")

    class _PartialSession:
        def __init__(self):
            self.n = 0

        def get(self, url, **kwargs):
            if "graph.mapillary.com" in url:
                self.n += 1
                if self.n == 1:
                    raise requests.Timeout("tile 1 timed out")
                return _FakeReply(
                    payload={
                        "data": [
                            {
                                "id": "ok1",
                                "computed_geometry": {"coordinates": [4.893, 52.373]},
                                "computed_compass_angle": 0.0,
                                "is_pano": False,
                                "thumb_1024_url": "https://img.example/ok1.jpg",
                            }
                        ]
                    }
                )
            return _FakeReply(content=_jpeg_bytes())

    views = mapillary.fetch_mapillary_views(_PartialSession(), 52.373, 4.893, tmp_path, (0,), 1000.0)
    assert len(views) == 1 and views[0]["panoid"] == "ok1"

    class _AuthFailSession:
        def get(self, url, **kwargs):
            resp = requests.Response()
            resp.status_code = 401
            raise requests.HTTPError("Unauthorized", response=resp)

    with pytest.raises(StreetApiError, match="401"):
        mapillary.fetch_mapillary_views(_AuthFailSession(), 52.373, 4.893, tmp_path, (0,), 80.0)
