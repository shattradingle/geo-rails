"""Offline tests for the Plonkit/Geohints meta pack and filter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from geo_rails import meta_lookup

COUNTRIES = {
    "GB", "IE", "FR", "DE", "ES", "IT", "NL", "BE", "PL", "LT", "LV", "EE",
    "FI", "SE", "NO", "CZ", "HU", "RO", "GR", "TR", "US", "CA", "JP", "AU", "BR",
}


def test_pack_schema_and_category_coverage():
    entries = meta_lookup.load_entries()
    assert entries
    assert {entry.country_code for entry in entries} == COUNTRIES
    assert {entry.category for entry in entries} == set(meta_lookup.CATEGORIES)
    for entry in entries:
        assert len(entry.country_code) == 2
        assert entry.country_name.strip()
        assert entry.visual_cue.strip()
        assert entry.distinguishes_from


def test_baltic_bollard_lookup_returns_three():
    payload = meta_lookup.lookup_meta(
        category="bollards", keywords="baltic bollard",
        countries=["LT", "LV", "EE"], limit=10,
    )
    assert payload["ok"] is True
    assert payload["count"] == 3
    assert {row["country"]["code"] for row in payload["entries"]} == {"LT", "LV", "EE"}


def test_uk_plate_lookup_by_alias():
    payload = meta_lookup.lookup_meta(
        category="license_plates", keywords="UK plate",
        countries=["GB"], limit=5,
    )
    assert payload["count"] == 1
    row = payload["entries"][0]
    assert row["country"] == {"code": "GB", "name": "United Kingdom"}
    assert "yellow rear" in row["visual_cue"]

    full_name = meta_lookup.lookup_meta(
        category="license_plates", countries=["United Kingdom"], limit=5,
    )
    assert full_name["count"] == 1
    assert full_name["entries"][0]["country"]["code"] == "GB"


def test_category_filter_never_mixes_categories():
    payload = meta_lookup.lookup_meta(category="road_lines", limit=50)
    assert payload["count"] == len(COUNTRIES)
    assert {row["category"] for row in payload["entries"]} == {"road_lines"}


def test_keyword_and_limit_filter():
    payload = meta_lookup.lookup_meta(keywords="holey concrete", limit=2)
    assert payload["count"] <= 2
    assert all("holey" in row["keywords"] for row in payload["entries"])


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError, match="unknown category"):
        meta_lookup.lookup_meta(category="traffic_lights")


@pytest.mark.parametrize("limit", [0, 51, True, 2.5])
def test_bad_limit_is_rejected(limit):
    with pytest.raises(ValueError):
        meta_lookup.lookup_meta(limit=limit)


def test_malformed_pack_raises(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"entries": [
        {"country": {"code": "GB", "name": "United Kingdom"},
         "category": "bollards", "visual_cue": "x"}
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="distinguishes_from"):
        meta_lookup.load_entries(bad)

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        meta_lookup.load_entries(broken)


def test_unknown_category_in_pack_raises(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"entries": [
        {"country": {"code": "GB", "name": "United Kingdom"},
         "category": "traffic_lights", "visual_cue": "x",
         "distinguishes_from": ["IE"]}
    ]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown category"):
        meta_lookup.load_entries(bad)
