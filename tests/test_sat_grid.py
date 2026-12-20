import cv2
import numpy as np
import pytest

from geo_rails import sat_grid, satellite
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board


def _tile(z: int, x: int, y: int) -> np.ndarray:
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:, :, 0] = ((np.arange(256) + x % 251) % 256).astype(np.uint8)[None, :]
    img[:, :, 1] = ((np.arange(256) + y % 251) % 256).astype(np.uint8)[:, None]
    img[:, :, 2] = (z * 37 + x * 11 + y * 7) % 255
    return img


def _encode(img: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".png", img)
    assert ok
    return data.tobytes()


def _fetch_calls(calls: list[tuple[int, int, int]]):
    def fetch(url: str, _timeout: float) -> bytes:
        fields = dict(part.split("=", 1) for part in url.split("&") if "=" in part)
        z, x, y = int(fields["z"]), int(fields["x"]), int(fields["y"])
        calls.append((z, x, y))
        return _encode(_tile(z, x, y))

    return fetch


def test_build_4x4_mosaic_and_cell_ordering(tmp_path):
    calls: list[tuple[int, int, int]] = []
    result = sat_grid.build_sat_grid(
        51.5, -0.1, 800.0, tmp_path, grid_size=4, zoom=17,
        fetch=_fetch_calls(calls),
    )
    assert result["ok"] is True
    assert result["zoom"] == 17
    assert result["grid_size"] == 4
    cells = result["cells"]
    assert set(cells) == {
        f"{row}{col}" for row in "ABCD" for col in range(1, 5)
    }
    image = cv2.imread(str(result["image_path"]))
    assert image.shape == (1024, 1024, 3)
    assert calls and all(z == 17 for z, _x, _y in calls)
    # Rows run north-to-south, columns west-to-east.
    assert cells["A1"]["lat"] > cells["B1"]["lat"] > cells["C1"]["lat"]
    assert cells["C1"]["lat"] > cells["D1"]["lat"]
    assert cells["A1"]["lon"] < cells["A2"]["lon"] < cells["A3"]["lon"]
    assert cells["A3"]["lon"] < cells["A4"]["lon"]
    assert cells["A1"]["radius_m"] > 0.0


def test_auto_zoom_keeps_tile_count_bounded(tmp_path):
    calls: list[tuple[int, int, int]] = []
    result = sat_grid.build_sat_grid(
        54.6, 25.2, 2500.0, tmp_path, fetch=_fetch_calls(calls)
    )
    assert sat_grid.MIN_ZOOM <= result["zoom"] <= sat_grid.MAX_ZOOM
    assert len(calls) <= sat_grid.MAX_TILES
    assert len(set(calls)) == len(calls)


def test_grid_size_clamps_labels(tmp_path):
    result = sat_grid.build_sat_grid(
        51.5, -0.1, 500.0, tmp_path, grid_size=2, zoom=18,
        fetch=_fetch_calls([]),
    )
    assert set(result["cells"]) == {"A1", "A2", "B1", "B2"}


def test_tile_failure_is_raised(tmp_path):
    def fetch(_url: str, _timeout: float) -> bytes:
        raise satellite.SatelliteError("upstream down")

    with pytest.raises(sat_grid.SatGridError, match="upstream down"):
        sat_grid.build_sat_grid(
            51.5, -0.1, 500.0, tmp_path, zoom=17, fetch=fetch
        )


def test_google_404_falls_back_to_esri_without_poisoning_cache(tmp_path):
    seen: list[str] = []

    def fetch(url: str, _timeout: float) -> bytes:
        seen.append(url)
        if "mt1.google.com" in url:
            raise satellite.SatelliteError("404 Client Error: Not Found")
        return _encode(_tile(15, 18266, 10238))

    result = sat_grid.build_sat_grid(
        55.771855, 20.711201, 500.0, tmp_path, grid_size=2, zoom=15, fetch=fetch
    )
    assert result["ok"] is True
    assert any("mt1.google.com" in u for u in seen)
    assert any("arcgisonline.com" in u for u in seen)
    cached = list((tmp_path / "sat_tiles").glob("*.jpg"))
    assert cached and all(cv2.imread(str(p)) is not None for p in cached)


def test_corrupt_google_tile_falls_back_to_esri(tmp_path):
    def fetch(url: str, _timeout: float) -> bytes:
        if "mt1.google.com" in url:
            return b"<html>not an image</html>"
        return _encode(_tile(15, 18266, 10238))

    result = sat_grid.build_sat_grid(
        55.771855, 20.711201, 500.0, tmp_path, grid_size=2, zoom=15, fetch=fetch
    )
    assert result["ok"] is True
    cached = list((tmp_path / "sat_tiles").glob("*.jpg"))
    assert cached and all(b"<html>" not in p.read_bytes() for p in cached)


@pytest.mark.parametrize(
    "radius,grid_size",
    [(5.0, 4), (800.0, 1), (800.0, 6)],
)
def test_invalid_grid_args(tmp_path, radius, grid_size):
    with pytest.raises(ValueError):
        sat_grid.build_sat_grid(
            51.5, -0.1, radius, tmp_path, grid_size=grid_size, zoom=17,
            fetch=_fetch_calls([]),
        )


def test_sat_grid_dispatch_returns_artifact(tmp_path, monkeypatch):
    png = tmp_path / "grid.png"
    png.write_bytes(b"png")
    monkeypatch.setattr(
        sat_grid, "build_sat_grid",
        lambda *_a, **_k: {"ok": True, "image_path": str(png), "zoom": 16,
                            "radius_m": 2500.0, "cells": {"A1": {}}},
    )
    ctx = ToolContext(
        tmp_path / "q.jpg", tmp_path, Board(tmp_path / "board.json"), timeout=5.0
    )
    result = dispatch("sat_grid", {"lat": 54.6, "lon": 25.2}, ctx)
    assert result.ok
    assert result.artifacts == (str(png),)
    assert result.payload["artifact_image"] == str(png)
    assert result.payload["cells"] == {"A1": {}}
