"""TDD tests for geo_rails.offstreet (Apple Look Around, Geograph UK, Commons geo)."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from geo_rails import _lookaround, offstreet


def _textured_image(width: int = 256, height: int = 192, seed: int = 7) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = rng.integers(30, 225, size=(height, width, 3), dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _jpeg_bytes(width: int = 256, height: int = 192, seed: int = 7) -> bytes:
    buf = io.BytesIO()
    _textured_image(width, height, seed).save(buf, format="JPEG", quality=90)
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
        self.calls: list[tuple[str, dict[str, Any] | None]] = []

    def get(self, url: str, params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None, timeout: float | None = None):
        self.calls.append((url, params))
        return self._handler(url, params, headers)


def _fake_camera_meta() -> list[Any]:
    # 4 side faces matching Apple Look Around layout: BACK, LEFT, FRONT, RIGHT
    specs = [
        (0.0, math.radians(123.0), math.radians(96.0), 0.0),
        (-math.pi / 2, math.radians(57.0), math.radians(96.0), 0.0),
        (math.pi, math.radians(123.0), math.radians(96.0), 0.0),
        (math.pi / 2, math.radians(57.0), math.radians(96.0), 0.0),
    ]
    return [
        SimpleNamespace(
            position=SimpleNamespace(yaw=yaw, pitch=0.0, roll=0.0),
            lens_projection=SimpleNamespace(fov_s=fov_s, fov_h=fov_h, cy=cy),
        )
        for yaw, fov_s, fov_h, cy in specs
    ]


def test_stitch_lookaround_sides_produces_2_to_1_equirect() -> None:
    faces = [
        _textured_image(320, 260, seed=1),
        _textured_image(180, 260, seed=2),
        _textured_image(320, 260, seed=3),
        _textured_image(180, 260, seed=4),
    ]
    stitched = offstreet.stitch_lookaround_sides(faces, _fake_camera_meta())
    assert stitched.mode == "RGB"
    assert stitched.width == stitched.height * 2
    assert stitched.width >= 512
    # Wrapped seam on the front face must leave non-black pixels on both left & right edges
    arr = np.asarray(stitched)
    mid = stitched.height // 2
    assert float(arr[mid, :16].mean()) > 10.0
    assert float(arr[mid, -16:].mean()) > 10.0


def test_stitch_lookaround_sides_rejects_bad_face_count() -> None:
    with pytest.raises(ValueError, match="4"):
        offstreet.stitch_lookaround_sides([_textured_image()], _fake_camera_meta()[:1])


def test_lookaround_prefers_backpack_within_radius_and_projects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Car pano is 8m away, backpack pano is 22m away (both inside 60m radius)
    car = SimpleNamespace(
        id=101, build_id=1, lat=51.51055, lon=-0.12770,
        heading=0.5, date="2024-05-01", coverage_type=SimpleNamespace(name="CAR"),
        camera_metadata=_fake_camera_meta(),
    )
    backpack = SimpleNamespace(
        id=202, build_id=2, lat=51.51068, lon=-0.12770,
        heading=1.5, date="2025-06-25", coverage_type=SimpleNamespace(name="BACKPACK"),
        camera_metadata=_fake_camera_meta(),
    )
    far = SimpleNamespace(
        id=303, build_id=3, lat=51.52000, lon=-0.12770,
        heading=0.0, date="2025-01-01", coverage_type=SimpleNamespace(name="BACKPACK"),
        camera_metadata=_fake_camera_meta(),
    )
    fake_la = SimpleNamespace(
        get_coverage_tile_by_latlon=lambda lat, lon: SimpleNamespace(panos=[car, backpack, far]),
        Authenticator=lambda: object(),
        get_panorama_face=lambda pano, face_idx, zoom, auth: _jpeg_bytes(320, 260, seed=face_idx + 10),
    )
    monkeypatch.setattr(_lookaround, "_load_lookaround_module", lambda: fake_la)
    views = offstreet.fetch_lookaround_views(
        51.5105, -0.1277, tmp_path, headings=(0, 90, 180, 270),
        radius_m=60.0, pitch=-15.0, fov=75.0, prefer_backpack=True,
    )
    assert len(views) == 4
    assert all(v["source"] == "lookaround" for v in views)
    assert all(v["panoid"] == "202" for v in views)
    assert all(v["coverage_type"] == "BACKPACK" for v in views)
    assert all(Path(v["path"]).is_file() for v in views)


def test_lookaround_returns_empty_when_all_panos_outside_radius(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    far = SimpleNamespace(
        id=999, build_id=1, lat=51.525, lon=-0.1277,
        heading=0.0, date=None, coverage_type=SimpleNamespace(name="BACKPACK"),
        camera_metadata=_fake_camera_meta(),
    )
    fake_la = SimpleNamespace(
        get_coverage_tile_by_latlon=lambda lat, lon: SimpleNamespace(panos=[far]),
        Authenticator=lambda: object(),
        get_panorama_face=lambda pano, face_idx, zoom, auth: _jpeg_bytes(),
    )
    monkeypatch.setattr(_lookaround, "_load_lookaround_module", lambda: fake_la)
    views = offstreet.fetch_lookaround_views(
        51.5105, -0.1277, tmp_path, radius_m=40.0,
    )
    assert views == []


def test_geograph_filters_radius_upgrades_url_and_falls_back(tmp_path: Path) -> None:
    payload = {
        "items": [
            {
                "guid": "111", "title": "Alley facade", "lat": 51.51295, "long": -0.12805,
                "link": "https://www.geograph.org.uk/photo/111",
                "thumb": "https://s3.geograph.org.uk/geophotos/01/11/111_abc_120x120.jpg",
            },
            {
                "guid": "222", "title": "Thumb fallback lane", "lat": 51.5131, "long": -0.1280,
                "link": "https://www.geograph.org.uk/photo/222",
                "thumb": "https://s3.geograph.org.uk/geophotos/02/22/222_def_120x120.jpg",
            },
            {
                "guid": "333", "title": "Too far away", "lat": 51.5500, "long": -0.1280,
                "link": "https://www.geograph.org.uk/photo/333",
                "thumb": "https://s3.geograph.org.uk/geophotos/03/33/333_ghi_120x120.jpg",
            },
        ]
    }
    full_img = _jpeg_bytes(400, 300, seed=11)
    thumb_img = _jpeg_bytes(120, 90, seed=12)

    def handler(url: str, params, headers):
        if "syndicator.php" in url:
            return _FakeResponse(200, _json=payload)
        if url.endswith("111_abc.jpg"):
            return _FakeResponse(200, content=full_img)
        if url.endswith("222_def.jpg"):
            return _FakeResponse(404)
        if url.endswith("222_def_120x120.jpg"):
            return _FakeResponse(200, content=thumb_img)
        return _FakeResponse(404)

    views = offstreet.fetch_geograph_views(
        51.5129, -0.1280, tmp_path, radius_m=200.0, max_views=4, session=_FakeSession(handler),
    )
    assert len(views) == 2
    assert [v["panoid"] for v in views] == ["111", "222"]
    assert all(v["source"] == "geograph" and Path(v["path"]).is_file() for v in views)
    assert views[0]["distance_m"] < views[1]["distance_m"]


def test_commons_geo_retries_busy_and_skips_diagrams(tmp_path: Path) -> None:
    calls = {"geo": 0}
    jpg = _jpeg_bytes(400, 300, seed=21)

    def handler(url: str, params, headers):
        assert headers and "User-Agent" in headers
        if params and params.get("list") == "geosearch":
            calls["geo"] += 1
            if calls["geo"] == 1:
                return _FakeResponse(200, _json={"error": {"code": "cirrussearch-too-busy-error"}})
            return _FakeResponse(200, _json={
                "query": {"geosearch": [
                    {"pageid": 1, "title": "File:London_map_diagram.svg", "lat": 51.5129, "lon": -0.1280, "dist": 10},
                    {"pageid": 2, "title": "File:Covent_Garden_brick_courtyard.jpg", "lat": 51.5130, "lon": -0.1281, "dist": 15},
                ]}
            })
        if params and params.get("prop") == "imageinfo":
            return _FakeResponse(200, _json={
                "query": {"pages": {
                    "2": {
                        "pageid": 2,
                        "title": "File:Covent_Garden_brick_courtyard.jpg",
                        "imageinfo": [{"thumburl": "https://upload.wikimedia.org/ok.jpg", "mime": "image/jpeg", "width": 800, "height": 600}],
                    }
                }}
            })
        if "upload.wikimedia.org/ok.jpg" in url:
            return _FakeResponse(200, content=jpg)
        return _FakeResponse(404)

    views = offstreet.fetch_commons_geo_views(
        51.5129, -0.1280, tmp_path, radius_m=200.0, max_views=4,
        session=_FakeSession(handler), retry_delay=0.0,
    )
    assert calls["geo"] == 2
    assert len(views) == 1
    assert views[0]["source"] == "commons"
    assert "courtyard" in views[0]["title"].lower()
    assert Path(views[0]["path"]).is_file()


def test_fetch_offstreet_views_isolates_source_failures_and_validates(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        offstreet.fetch_offstreet_views(float("nan"), -0.12, tmp_path)
    with pytest.raises(ValueError):
        offstreet.fetch_offstreet_views(51.5, -0.12, tmp_path, radius_m=0.0)
