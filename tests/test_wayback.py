"""Offline tests for Esri Wayback historical satellite catalog, selection & change detection."""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from geo_rails import wayback


def _sample_catalog_json() -> dict:
    return {
        "10": {
            "itemTitle": "World Imagery (Wayback 2014-02-20)",
            "itemURL": "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/10/{level}/{row}/{col}",
        },
        "20": {
            "itemTitle": "World Imagery (Wayback 2019-06-12)",
            "itemURL": "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/20/{level}/{row}/{col}",
        },
        "30": {
            "itemTitle": "World Imagery (Wayback 2024-08-15)",
            "itemURL": "https://wayback.maptiles.arcgis.com/arcgis/rest/services/World_Imagery/WMTS/1.0.0/default028mm/MapServer/tile/30/{level}/{row}/{col}",
        },
    }


def _tile_bytes(pattern_id: int) -> bytes:
    arr = np.full((256, 256, 3), 80, dtype=np.uint8)
    cv2.rectangle(arr, (30, 30), (120, 120), (180, 180, 180), -1)
    if pattern_id >= 20:
        # Simulate new building constructed in later year.
        cv2.rectangle(arr, (130, 40), (240, 230), (240, 210, 190), -1)
    if pattern_id >= 30:
        cv2.circle(arr, (80, 190), 45, (30, 30, 30), -1)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class _FakeReply:
    def __init__(self, payload=None, content=b""):
        self._payload = payload
        self.content = content

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeWaybackSession:
    def get(self, url, **kwargs):
        if "waybackconfig.json" in url:
            return _FakeReply(payload=_sample_catalog_json())
        for rid in (30, 20, 10):
            if f"/tile/{rid}/" in url:
                return _FakeReply(content=_tile_bytes(rid))
        return _FakeReply(content=_tile_bytes(10))


def test_parse_and_select_wayback_releases():
    rels = wayback.parse_wayback_catalog(_sample_catalog_json())
    assert [r.release_date for r in rels] == ["2014-02-20", "2019-06-12", "2024-08-15"]
    nearest = wayback.select_wayback_releases(rels, target_date="2019-07-01", count=1)
    assert nearest[0].release_id == "20"
    assert "/17/" in nearest[0].url_for(17, 100, 200)


def test_fetch_wayback_timeline_and_change_detection(tmp_path):
    res = wayback.fetch_wayback_timeline(
        51.5074, -0.1278, tmp_path, zoom=17, count=3, session=_FakeWaybackSession()
    )
    assert res["count"] == 3
    assert len(res["changes"]) == 2
    assert res["changes"][0]["significant_change"] is True
    assert res["strip_path"] is not None
    assert (tmp_path / "wayback_timeline_z17.png").is_file()
