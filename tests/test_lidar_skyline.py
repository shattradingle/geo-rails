"""TDD tests for geo_rails.lidar_skyline (EA 1m DSM urban courtyard skyline + SVF)."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pytest
from PIL import Image

from geo_rails import lidar_skyline


@dataclass
class _Resp:
    status_code: int = 200
    content: bytes = b""
    headers: dict[str, str] | None = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class _Sess:
    def __init__(self, raw: bytes) -> None:
        self._raw = raw
        self.urls: list[str] = []

    def get(self, url: str, headers=None, timeout=None, **kw):
        self.urls.append(url)
        return _Resp(200, content=self._raw)


def test_raycast_urban_skyline_distinguishes_enclosed_court_from_open_street() -> None:
    # Enclosed courtyard: 12m walls surrounding a 10m x 10m open centre at ground=20m
    court = np.full((61, 61), 32.0, dtype=np.float32)
    court[25:36, 25:36] = 20.0
    res_court = lidar_skyline.raycast_urban_skyline(court, eye_height_m=1.6, max_range_m=28.0)
    assert len(res_court["horizon_deg"]) == 360
    assert res_court["sky_view_factor"] < 0.45
    assert res_court["canyon_class"] == "enclosed_court"

    # Flat open plaza: ground=20m everywhere
    plaza = np.full((61, 61), 20.0, dtype=np.float32)
    res_plaza = lidar_skyline.raycast_urban_skyline(plaza, eye_height_m=1.6, max_range_m=28.0)
    assert res_plaza["sky_view_factor"] > 0.90
    assert res_plaza["canyon_class"] == "open_street"


def test_fetch_ea_dsm_patch_masks_nodata_and_rejects_outside_england() -> None:
    arr = np.full((40, 40), 25.0, dtype=np.float32)
    arr[0, 0] = -9999.0
    buf = io.BytesIO()
    Image.fromarray(arr, mode="F").save(buf, format="TIFF")
    dsm, meta = lidar_skyline.fetch_ea_dsm_patch(51.5110, -0.1277, half_size_m=20, session=_Sess(buf.getvalue()))
    assert dsm.shape == (40, 40)
    assert np.isnan(dsm[0, 0])
    assert meta["easting"] > 500_000 and meta["northing"] > 170_000

    with pytest.raises(ValueError, match="England"):
        lidar_skyline.fetch_ea_dsm_patch(48.8566, 2.3522, half_size_m=20)
