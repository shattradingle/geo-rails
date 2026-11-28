"""Real OCR + deterministic clue parsing + mocked Nominatim pins."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from geo_rails import _ocr_clues, ocr_anchor

FONT_PATH = Path("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf")


def _render(path: Path, text: str) -> Path:
    font = ImageFont.truetype(str(FONT_PATH), 40) if FONT_PATH.exists() else ImageFont.load_default(size=40)
    probe = Image.new("RGB", (10, 10), "white")
    left, top, right, bottom = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    image = Image.new("RGB", (max(400, right + 40), max(100, bottom + 40)), "white")
    ImageDraw.Draw(image).text((20, 20), text, font=font, fill="black")
    image.save(path)
    return path


@pytest.fixture(scope="module")
def signs(tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("signs")
    return {
        "baker": _render(root / "baker.png", "BAKER STREET W1U 6TY +44 20 7946"),
        "rivoli": _render(root / "rivoli.png", "RUE DE RIVOLI 75001 PARIS"),
    }


def _clues(doc: dict[str, object]) -> set[tuple[str, str, str | None]]:
    rows = doc["clues"]
    assert isinstance(rows, list)
    return {(row["kind"], row["value"], row["country"]) for row in rows}


def _original_rows(path: Path) -> list:
    return list(ocr_anchor.ocr_image(path))


def test_rapidocr_reads_real_synthetic_sign(signs):
    rows = _original_rows(signs["baker"])
    joined = " ".join(row.text for row in rows).upper()
    assert "BAKER" in joined
    assert "STREET" in joined
    assert any(row.pass_name == "rapid" for row in rows)


def test_extract_and_resolve_offline_uses_real_ocr(signs):
    doc = ocr_anchor.extract_and_resolve(signs["baker"], resolve_nominatim=False)
    assert doc["pins"] == []
    found = _clues(doc)
    assert ("dial", "+44", "GB") in found
    assert any(kind == "postcode" and value.endswith("6TY") and country == "GB" for kind, value, country in found)
    assert any(kind == "street" and country == "GB" for kind, _, country in found)
    assert doc["country_priors"]["GB"] > 0.5
    assert any("BAKER" in query.upper() for query in doc["queries"])


def test_french_sign_prior_and_query(signs):
    doc = ocr_anchor.extract_and_resolve(signs["rivoli"], resolve_nominatim=False)
    found = _clues(doc)
    assert ("postcode", "75001", None) in found
    assert ("street", "Rue", "FR") in found
    assert next(iter(doc["country_priors"])) == "FR"
    assert doc["queries"] == ["RUE DE RIVOLI 75001 PARIS"]


def test_scripts_phones_postcodes_plates_tlds_area_codes():
    lines = [
        "BAKER STREET W1U 6TY +44 20 7946",
        "Rue de Rivoli 75001 Paris cafe.fr",
        "Straße 12, 10115 Berlin berlin.de",
        "ulica Marszałkowska 1, 00-001 Warszawa",
        "Damrak 1, 1012 AB Amsterdam",
        "Ağrı 34 ABC 123",
        "서울 70바 1234",
        "WP CAB-1234",
        "123 ABC 02",
        "京A12345",
        "8 (7172) 12-34-56",
        "0212 444 55 66 +33 1 23 45 67 89",
        "ул. Тверская 1",
        "東京都 渋谷区 1-2-3",
        "とうきょう 通り",
        "Αθήνα Οδός",
        "شارع الملك",
    ]
    bundle = _ocr_clues.extract_clues(lines)
    found = {(clue.kind, clue.value, clue.country) for clue in bundle.clues}
    for expected in (
        ("dial", "+44", "GB"), ("dial", "+33", "FR"),
        ("tld", ".fr", "FR"), ("tld", ".de", "DE"),
        ("postcode", "W1U 6TY", "GB"), ("postcode", "10115", None),
        ("postcode", "00-001", "PL"), ("postcode", "1012 AB", "NL"),
        ("plate", "34", "TR"), ("plate", "서울", "KR"), ("plate", "WP", "LK"),
        ("plate", "02", "KZ"), ("plate", "京A", "CN"),
        ("area_code", "8717", "KZ"), ("area_code", "0212", "TR"),
    ):
        assert expected in found
    scripts = {clue.value for clue in bundle.clues if clue.kind == "script"}
    assert {"Cyrillic", "Hangul", "Kana", "CJK", "Greek", "Arabic"} <= scripts
    diacritics = {clue.country for clue in bundle.clues if clue.kind == "diacritic"}
    assert {"PL", "DE", "TR"} <= diacritics
    assert bundle.country_priors["GB"] > 0.5
    assert any("Warszawa" in query for query in bundle.queries)


def test_malformed_clue_table_rejected():
    with pytest.raises(TypeError):
        _ocr_clues._parse_entries({"entries": {"x": ["ok", 3]}}, "table")
    with pytest.raises(TypeError):
        _ocr_clues._parse_entries({"entries": []}, "table")
    with pytest.raises(ValueError):
        _ocr_clues._load_json(Path("/nonexistent/clues.json"))


class FakeResponse:
    def __init__(self, status: int, payload: object) -> None:
        self.status_code = status
        self.payload = payload

    def json(self) -> object:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, object]] = []
        self.closed = False

    def get(self, url: str, params: dict, headers: dict, timeout: float) -> FakeResponse:
        self.calls.append({"url": url, "params": params, "headers": headers, "timeout": timeout})
        return self.responses.pop(0)

    def close(self) -> None:
        self.closed = True


def _result(lat: str = "51.523", lon: str = "-0.158", country: str = "gb") -> dict:
    return {
        "lat": lat,
        "lon": lon,
        "display_name": "Baker Street, London",
        "bbox": ["51.520", "-0.160", "51.526", "-0.156"],
        "country_code": country,
    }


def test_nominatim_resolves_and_sends_typed_params():
    session = FakeSession([FakeResponse(200, [_result(), _result(lat="51.500", lon="-0.150", country="gb")])])
    pins = ocr_anchor.resolve_pins(["BAKER STREET W1U 6TY"], {"GB": 1.2, "FR": 0.5}, session=session)
    call = session.calls[0]
    assert call["url"] == ocr_anchor.NOMINATIM_URL
    assert call["params"] == {"format": "jsonv2", "q": "BAKER STREET W1U 6TY", "limit": 5, "countrycodes": "gb,fr"}
    assert call["headers"]["User-Agent"] == "geo-rails/1.0"
    assert call["timeout"] == 10
    assert len(pins) == 2
    assert pins[0].score == pytest.approx(1.0)
    assert pins[1].score == pytest.approx(0.5)
    assert pins[0].country_code == "gb"
    assert pins[0].bbox == (51.520, -0.160, 51.526, -0.156)
    assert session.closed is False


def test_nominatim_http_and_json_failures_raise():
    with pytest.raises(ocr_anchor.ResolveError, match="HTTP 500"):
        ocr_anchor.resolve_pins(["q"], session=FakeSession([FakeResponse(500, {})]))
    with pytest.raises(ocr_anchor.ResolveError, match="non-JSON"):
        ocr_anchor.resolve_pins(["q"], session=FakeSession([FakeResponse(200, ValueError("bad json"))]))
    with pytest.raises(ocr_anchor.ResolveError, match="non-list"):
        ocr_anchor.resolve_pins(["q"], session=FakeSession([FakeResponse(200, {"error": "x"})]))


def test_nominatim_partial_failure_keeps_successful_pin():
    session = FakeSession([FakeResponse(500, {}), FakeResponse(200, [_result()])])
    pins = ocr_anchor.resolve_pins(["bad query", "good query"], session=session)
    assert len(pins) == 1
    assert pins[0].query == "good query"
    assert pins[0].score == pytest.approx(0.5)


def test_nominatim_rejects_malformed_coordinates():
    with pytest.raises(ocr_anchor.ResolveError, match="lat"):
        ocr_anchor.resolve_pins(["q"], session=FakeSession([FakeResponse(200, [_result(lat="999")])]))


def test_empty_queries_do_not_touch_network():
    session = FakeSession([])
    assert ocr_anchor.resolve_pins([], session=session) == ()
    assert session.calls == []


def test_tesseract_fallback_when_rapidocr_fails(signs, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("onnx unavailable")

    monkeypatch.setattr(ocr_anchor, "_rapid_multiscale", boom)
    rows = ocr_anchor.ocr_image(signs["baker"])
    assert rows
    assert all(row.pass_name == "tesseract" for row in rows)
    assert any("BAKER" in row.text.upper() for row in rows)


def test_missing_image_is_an_ocr_error(tmp_path):
    with pytest.raises(ocr_anchor.OcrError):
        ocr_anchor.ocr_image(tmp_path / "missing.png")


def test_top_level_resolves_pins_with_mock_session(signs):
    session = FakeSession([FakeResponse(200, [_result()])])
    doc = ocr_anchor.extract_and_resolve(signs["baker"], session=session)
    assert doc["pins"]
    assert doc["pins"][0]["country_code"] == "gb"
    assert doc["pins"][0]["query"] in doc["queries"]


def test_ocr_street_jam_is_repaired_and_falls_back():
    bundle = _ocr_clues.extract_clues(["PRINCELETSTREETEL", "LONDON"])
    assert bundle.queries == ("PRINCELET STREET E1",)
    fallbacks = bundle.fallbacks["PRINCELET STREET E1"]
    assert "PRINCELET STREET" in fallbacks
    assert "PRINCELET STREET, LONDON" in fallbacks
    session = FakeSession([
        FakeResponse(200, []),
        FakeResponse(200, []),
        FakeResponse(200, [_result()]),
    ])
    pins = ocr_anchor.resolve_pins(
        bundle.queries, bundle.country_priors,
        fallbacks=bundle.fallbacks, session=session)
    assert pins
    assert pins[0].query == "PRINCELET STREET, LONDON"
    assert pins[0].score < 1.0


def test_postcode_tail_confusions_are_repaired():
    for tail, expected in (
        ("EL", "PRINCELET STREET E1"),
        ("EIL", "PRINCELET STREET E1"),
        ("N1L", "PRINCELET STREET N1"),
        ("SW1L", "PRINCELET STREET SW1"),
    ):
        bundle = _ocr_clues.extract_clues([f"PRINCELET STREET {tail}"])
        assert bundle.queries[0] == expected


def test_country_and_city_gazetteer_populates_priors_and_query():
    bundle = _ocr_clues.extract_clues(["LONDON", "UNITED KINGDOM"])
    assert bundle.country_priors["GB"] >= 1.0
    assert bundle.queries == ("LONDON",)
    assert any(clue.kind == "city" and clue.value == "LONDON"
               and clue.country == "GB" for clue in bundle.clues)
    assert any(clue.kind == "country" and clue.value == "GB"
               for clue in bundle.clues)


def test_gazetteer_uses_whole_token_boundaries():
    bundle = _ocr_clues.extract_clues(["LONDONDERRY", "CLONDON", "PARISH"])
    assert not any(clue.kind == "city" for clue in bundle.clues)
    assert not any(clue.kind == "country" for clue in bundle.clues)


def test_caller_hints_reach_street_fallbacks():
    bundle = _ocr_clues.extract_clues(
        ["PRINCELETSTREETEL"], city_hint="London", country_hint="GB")
    assert bundle.country_priors["GB"] >= 0.9
    assert "PRINCELET STREET, LONDON" in bundle.fallbacks["PRINCELET STREET E1"]
