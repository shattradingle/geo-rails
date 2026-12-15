"""Tests for Nominatim boundingbox parsing, granularity classification, and broad-area guard."""

from __future__ import annotations

import pytest

from geo_rails import ocr_anchor


class _FakeResponse:
    def __init__(self, status: int, payload: object) -> None:
        self.status_code = status
        self.payload = payload

    def json(self) -> object:
        return self.payload


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self.responses = list(responses)

    def get(self, url: str, params: dict, headers: dict, timeout: float) -> _FakeResponse:
        return self.responses.pop(0)

    def close(self) -> None:
        return None


def test_nominatim_boundingbox_parsed_and_london_flagged_broad() -> None:
    item = {
        "lat": "51.5074456",
        "lon": "-0.1277653",
        "display_name": "London, Greater London, England, United Kingdom",
        "boundingbox": ["51.2867601", "51.6918741", "-0.5103751", "0.3340155"],
        "category": "boundary",
        "type": "administrative",
        "addresstype": "city",
        "country_code": "gb",
    }
    pins = ocr_anchor.resolve_pins(["LONDON"], session=_FakeSession([_FakeResponse(200, [item])]))
    assert len(pins) == 1
    pin = pins[0]
    assert pin.bbox == pytest.approx((51.2867601, 51.6918741, -0.5103751, 0.3340155))
    assert pin.bbox_km is not None and 60.0 < pin.bbox_km < 90.0
    assert pin.granularity == "city"
    assert pin.is_broad_area is True
    doc = pin.to_dict()
    assert doc["is_broad_area"] is True
    assert doc["granularity"] == "city"
    assert doc["bbox_km"] == pin.bbox_km


def test_venue_and_street_pins_are_not_broad() -> None:
    venue_item = {
        "lat": "51.5245",
        "lon": "-0.0764",
        "display_name": "Dishoom, 7, Boundary Street, Shoreditch, London",
        "boundingbox": ["51.5244", "51.5246", "-0.0765", "-0.0763"],
        "category": "amenity",
        "type": "restaurant",
        "addresstype": "amenity",
        "country_code": "gb",
    }
    street_item = {
        "lat": "51.523",
        "lon": "-0.158",
        "display_name": "Baker Street, Marylebone, City of Westminster, Greater London",
        "boundingbox": ["51.520", "51.526", "-0.160", "-0.156"],
        "category": "highway",
        "type": "primary",
        "addresstype": "road",
        "country_code": "gb",
    }
    suburb_item = {
        "lat": "51.5136",
        "lon": "-0.1365",
        "display_name": "Soho, City of Westminster, Greater London, England",
        "boundingbox": ["51.509", "51.517", "-0.141", "-0.129"],
        "category": "place",
        "type": "suburb",
        "addresstype": "suburb",
        "country_code": "gb",
    }
    session = _FakeSession([
        _FakeResponse(200, [venue_item]),
        _FakeResponse(200, [street_item]),
        _FakeResponse(200, [suburb_item]),
    ])
    pins = ocr_anchor.resolve_pins(["Dishoom Shoreditch", "Baker Street W1U", "Soho"], session=session)
    by_q = {p.query: p for p in pins}

    assert by_q["Dishoom Shoreditch"].granularity == "venue"
    assert by_q["Dishoom Shoreditch"].is_broad_area is False
    assert by_q["Dishoom Shoreditch"].bbox_km is not None and by_q["Dishoom Shoreditch"].bbox_km < 0.2

    assert by_q["Baker Street W1U"].granularity == "street"
    assert by_q["Baker Street W1U"].is_broad_area is False
    assert by_q["Baker Street W1U"].bbox_km is not None and by_q["Baker Street W1U"].bbox_km < 1.5

    assert by_q["Soho"].granularity == "neighborhood"
    assert by_q["Soho"].is_broad_area is False
    assert by_q["Soho"].bbox_km is not None and by_q["Soho"].bbox_km < 2.5


@pytest.mark.parametrize(
    "name",
    [
        "LONDON",
        "Greater London",
        "AMSTERDAM",
        "Bristol",
        "Manchester",
        "Paris",
        "Rome",
        "Berlin",
        "Copenhagen",
    ],
)
def test_bare_city_names_marked_broad_even_without_bbox(name: str) -> None:
    item = {
        "lat": "51.5074",
        "lon": "-0.1278",
        "display_name": f"{name}, Europe",
        "country_code": "gb",
    }
    pins = ocr_anchor.resolve_pins([name], session=_FakeSession([_FakeResponse(200, [item])]))
    assert len(pins) == 1
    assert pins[0].is_broad_area is True
    assert pins[0].granularity in {"city", "region", "country"}


def test_region_and_country_granularity() -> None:
    region_item = {
        "lat": "51.5074",
        "lon": "-0.1278",
        "display_name": "Greater London, England, United Kingdom",
        "boundingbox": ["51.286", "51.692", "-0.510", "0.334"],
        "class": "boundary",
        "type": "administrative",
        "addresstype": "state",
    }
    country_item = {
        "lat": "54.702",
        "lon": "-3.276",
        "display_name": "United Kingdom",
        "boundingbox": ["49.674", "61.061", "-14.015", "2.091"],
        "class": "boundary",
        "type": "administrative",
        "addresstype": "country",
    }
    pins = ocr_anchor.resolve_pins(
        ["Greater London", "United Kingdom"],
        session=_FakeSession([_FakeResponse(200, [region_item]), _FakeResponse(200, [country_item])]),
    )
    by_q = {p.query: p for p in pins}
    assert by_q["Greater London"].granularity == "region"
    assert by_q["Greater London"].is_broad_area is True
    assert by_q["United Kingdom"].granularity == "country"
    assert by_q["United Kingdom"].is_broad_area is True


def test_bbox_threshold_over_3_5km_marks_broad() -> None:
    wide_item = {
        "lat": "51.51",
        "lon": "-0.12",
        "display_name": "Central Zone, London",
        "boundingbox": ["51.49", "51.53", "-0.15", "-0.09"],
        "type": "suburb",
    }
    pins = ocr_anchor.resolve_pins(["Central Zone"], session=_FakeSession([_FakeResponse(200, [wide_item])]))
    assert pins[0].bbox_km is not None and pins[0].bbox_km > 3.5
    assert pins[0].is_broad_area is True


def test_legacy_bbox_fallback_preserved() -> None:
    legacy = {
        "lat": "51.523",
        "lon": "-0.158",
        "display_name": "Baker Street, London",
        "bbox": ["51.520", "-0.160", "51.526", "-0.156"],
        "country_code": "gb",
    }
    pins = ocr_anchor.resolve_pins(["Baker Street"], session=_FakeSession([_FakeResponse(200, [legacy])]))
    assert pins[0].bbox == (51.520, -0.160, 51.526, -0.156)
    assert pins[0].bbox_km is not None and 0.4 < pins[0].bbox_km < 1.2
    assert pins[0].is_broad_area is False


def test_is_broad_pin_helper_handles_dicts_and_pins() -> None:
    assert ocr_anchor.is_broad_pin({"display_name": "London, Greater London, England", "query": "LONDON"}) is True
    assert ocr_anchor.is_broad_pin({"label": "Greater London", "lat": 51.507, "lon": -0.128}) is True
    assert ocr_anchor.is_broad_pin({"label": "Baker Street, London", "bbox_km": 0.7, "granularity": "street"}) is False
    assert ocr_anchor.is_broad_pin({"label": "Wide Area", "bbox_km": 5.2, "granularity": "neighborhood"}) is True
