"""TDD tests for geo_rails.structural_narrow (NHLE fabric, OSM courtyards, furniture refs)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pytest

from geo_rails import structural_narrow


@dataclass
class _FakeResponse:
    status_code: int = 200
    text: str = ""
    _json: Any = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _FakeSession:
    def __init__(self, handler) -> None:
        self._handler = handler

    def get(self, url: str, params: dict[str, Any] | None = None,
            headers: dict[str, str] | None = None, timeout: float | None = None):
        return self._handler("GET", url, params, None, headers)

    def post(self, url: str, data: Any = None,
             headers: dict[str, str] | None = None, timeout: float | None = None):
        return self._handler("POST", url, None, data, headers)


def test_query_nhle_listed_parses_multipoint_and_scores_descriptions() -> None:
    arcgis = {
        "features": [
            {
                "attributes": {
                    "ListEntry": 1001, "Name": "10, Queen Anne Mews", "Grade": "II*",
                    "hyperlink": "https://historicengland.org.uk/listing/the-list/list-entry/1001",
                },
                "geometry": {"points": [[-0.1281, 51.5130], [-0.1283, 51.5132]]},
            },
            {
                "attributes": {
                    "ListEntry": 1002, "Name": "Modern Glass Block", "Grade": "II",
                    "hyperlink": "https://historicengland.org.uk/listing/the-list/list-entry/1002",
                },
                "geometry": {"x": -0.1280, "y": 51.5129},
            },
        ]
    }
    html_1001 = (
        "<html><body><div class='list-entry'>Red brick facade, 3 storeys, "
        "modillion cornice and gauged flat arches to sash windows.</div></body></html>"
    )
    html_1002 = "<html><body><div>Concrete and curtain walling, 1965.</div></body></html>"

    def handler(method, url, params, data, headers):
        if "FeatureServer" in url:
            return _FakeResponse(200, _json=arcgis)
        if "1001" in url:
            return _FakeResponse(200, text=html_1001)
        if "1002" in url:
            return _FakeResponse(200, text=html_1002)
        return _FakeResponse(404)

    rows = structural_narrow.query_nhle_listed(
        51.5129, -0.1280, radius_m=300.0,
        keywords=("red brick", "modillion cornice", "sash"),
        fetch_descriptions=True, session=_FakeSession(handler),
    )
    assert len(rows) == 2
    assert rows[0]["list_entry"] == 1001
    assert rows[0]["keyword_hits"] == 3
    assert rows[0]["lat"] == pytest.approx(51.5131, abs=1e-4)
    assert rows[0]["lon"] == pytest.approx(-0.1282, abs=1e-4)


def test_query_osm_structure_extracts_courtyards_levels_and_lamp_refs() -> None:
    overpass_json = {
        "elements": [
            {
                "type": "relation", "id": 10,
                "center": {"lat": 51.5131, "lon": -0.1282},
                "tags": {
                    "building": "yes", "type": "multipolygon", "name": "St Martin's Court",
                    "building:levels": "3", "building:material": "brick",
                },
            },
            {
                "type": "way", "id": 20,
                "center": {"lat": 51.5133, "lon": -0.1285},
                "tags": {"building": "office", "building:levels": "12", "building:material": "glass"},
            },
            {
                "type": "node", "id": 30, "lat": 51.5130, "lon": -0.1281,
                "tags": {"highway": "street_lamp", "ref": "WCC 04123"},
            },
            {
                "type": "node", "id": 31, "lat": 51.5135, "lon": -0.1288,
                "tags": {"highway": "street_lamp", "ref": "WCC 99999"},
            },
        ]
    }
    session = _FakeSession(lambda m, u, p, d, h: _FakeResponse(200, _json=overpass_json))
    out = structural_narrow.query_osm_structure(
        51.5129, -0.1280, radius_m=250.0,
        asset_ref="04123", min_levels=2, max_levels=4, material="brick",
        session=session,
    )
    assert len(out["courtyards"]) == 1
    assert out["courtyards"][0]["name"] == "St Martin's Court"
    assert len(out["furniture"]) == 2
    assert out["furniture"][0]["ref"] == "WCC 04123"
    assert out["furniture"][0]["ref_match"] is True


def test_narrow_structural_fuses_sources_and_isolates_failures() -> None:
    overpass_json = {
        "elements": [
            {
                "type": "node", "id": 30, "lat": 51.5130, "lon": -0.1281,
                "tags": {"highway": "street_lamp", "ref": "CAM-77"},
            }
        ]
    }

    def handler(method, url, params, data, headers):
        if "FeatureServer" in url:
            raise RuntimeError("NHLE temporarily down")
        return _FakeResponse(200, _json=overpass_json)

    res = structural_narrow.narrow_structural(
        51.5129, -0.1280, radius_m=200.0, asset_ref="CAM-77", session=_FakeSession(handler),
    )
    assert "nhle" in res["errors"]
    assert res["count"] >= 1
    assert res["candidates"][0]["source"] == "osm_furniture"
    assert "CAM-77" in res["candidates"][0]["label"]


def test_narrow_structural_rejects_bad_coords() -> None:
    with pytest.raises(ValueError):
        structural_narrow.narrow_structural(95.0, -0.12)
