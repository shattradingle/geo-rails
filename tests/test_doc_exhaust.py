"""TDD tests for geo_rails.doc_exhaust (global Wikidata heritage + LBC/appeal PDF sightlines)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from geo_rails import doc_exhaust, structural_narrow


@dataclass
class _Resp:
    status_code: int = 200
    content: bytes = b""
    _json: Any = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _Sess:
    def __init__(self, fn) -> None:
        self._fn = fn

    def get(self, url: str, params=None, headers=None, timeout=None, **kw):
        return self._fn(url, params)

    def post(self, url: str, data=None, headers=None, timeout=None):
        return self._fn(url, data)


def test_parse_sightline_text_extracts_nhle_postcodes_and_orientations() -> None:
    sample = (
        "Heritage Statement for 14 West Street, WC2H 9NE. "
        "The Grade II listed building (List Entry 1379185) shows red brick on the "
        "south elevation facing the rear courtyard, looking north-east from the service alley."
    )
    parsed = doc_exhaust.parse_sightline_text(sample)
    assert "1379185" in parsed["nhle_entries"]
    assert "WC2H 9NE" in parsed["postcodes"]
    assert any("south" in s.lower() for s in parsed["sightlines"])
    assert any("rear courtyard" in s.lower() for s in parsed["sightlines"])


def test_query_global_heritage_uses_wikidata_outside_uk() -> None:
    def fn(url, params):
        if "list=geosearch" in url or (isinstance(params, dict) and params.get("list") == "geosearch"):
            return _Resp(200, _json={"query": {"geosearch": [
                {"title": "Q901", "lat": 48.8566, "lon": 2.3522, "dist": 25.0},
            ]}})
        if "action=wbgetentities" in url or (isinstance(params, dict) and params.get("action") == "wbgetentities"):
            return _Resp(200, _json={"entities": {"Q901": {
                "labels": {"en": {"value": "Hotel de Sens"}},
                "descriptions": {"en": {"value": "medieval limestone mansion with courtyard in Paris"}},
                "claims": {"P1435": [{"mainsnak": {"datavalue": {"value": {"id": "Q916475"}}}}]},
            }}})
        return _Resp(200, _json={"elements": []})

    rows = doc_exhaust.query_global_heritage(
        48.8566, 2.3522, radius_m=300.0, keywords=("limestone", "courtyard"), session=_Sess(fn)
    )
    assert len(rows) == 1
    assert rows[0]["label"] == "Hotel de Sens"
    assert rows[0]["keyword_hits"] == 2
    assert rows[0]["is_heritage"] is True

    # structural_narrow outside England routes automatically to global heritage instead of NHLE
    res = structural_narrow.narrow_structural(
        48.8566, 2.3522, radius_m=300.0, keywords=("limestone", "courtyard"), session=_Sess(fn)
    )
    assert res["count"] >= 1
    assert res["candidates"][0]["source"] == "global_heritage"
    assert "nhle" not in res["errors"]


def test_extract_pdf_sightlines_handles_missing_pdf(tmp_path: Path) -> None:
    res = doc_exhaust.extract_pdf_sightlines(tmp_path / "missing.pdf")
    assert res["nhle_entries"] == [] and res["sightlines"] == []
    with pytest.raises(ValueError):
        doc_exhaust.query_global_heritage(99.0, 2.0)
