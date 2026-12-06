import json

import pytest

from geo_rails import meta


@pytest.fixture(scope="module")
def book():
    return meta.load_meta()


def test_rulebook_has_expanded_countries_and_cities(book):
    assert len(book.countries) == 42
    assert "United Kingdom" in book.countries and "Brazil" in book.countries
    assert "Lithuania" in book.countries and "Chile" in book.countries
    assert "Iceland" in book.countries and "Taiwan" in book.countries
    assert all(5 <= len(cities) <= 8 for cities in book.cities.values())
    assert book.london["driving_side"] == ("left",)
    assert "furniture_meta.json" in str(meta.DATA_PATH)


def test_list_cues_covers_every_trait(book):
    cues = meta.list_cues(book)
    assert {cue.key for cue in cues} == set(meta.TRAIT_KEYS)
    driving = next(cue for cue in cues if cue.key == "driving_side")
    assert driving.values == ("left", "right")
    assert "United Kingdom" in driving.countries


@pytest.mark.parametrize(
    "text,expected",
    [
        ("driving_side:left", ("driving_side", "left")),
        ("Driving Side = Left", ("driving_side", "left")),
        ("road-lines:yellow_kerb", ("road_lines", "yellow_kerb")),
    ],
)
def test_parse_cue_normalises(text, expected):
    assert meta.parse_cue(text) == expected


@pytest.mark.parametrize("text", ["", "left", "driving_side:", ":left", 3])
def test_parse_cue_rejects_malformed(text):
    with pytest.raises(meta.MetaError):
        meta.parse_cue(text)


def test_filter_driving_side_keeps_left_hand_countries(book):
    result = meta.filter_regions(["driving_side:left"], book)
    assert result.surviving == (
        "Australia",
        "Ireland",
        "Japan",
        "New Zealand",
        "South Africa",
        "Thailand",
        "United Kingdom",
    )
    eliminated = {item.country: item.reasons for item in result.eliminated}
    assert eliminated["United States"][0].startswith("driving_side=left")
    assert "France" in eliminated


def test_filter_only_eliminates_when_rule_is_explicit(book):
    result = meta.filter_regions(["road_lines:yellow_kerb"], book)
    assert "United Kingdom" in result.surviving
    assert "Australia" in result.surviving
    assert "Japan" not in result.surviving


def test_uk_plates_are_white_front_yellow_rear_not_irish_french_german(book):
    assert book.countries["United Kingdom"]["plates"] == ("white_front_yellow_rear",)
    result = meta.filter_regions(["plates:white_front_yellow_rear"], book)
    assert "United Kingdom" in result.surviving
    for country in ("Ireland", "France", "Germany", "Canada", "Australia"):
        assert country not in result.surviving
    eliminated = {item.country for item in result.eliminated}
    assert {"Ireland", "France", "Germany"} <= eliminated


def test_filter_contradictory_cues_leave_nothing(book):
    result = meta.filter_regions(["driving_side:left", "driving_side:right"], book)
    assert result.surviving == ()
    assert len(result.eliminated) == len(book.countries)


def test_filter_rejects_a_bare_string(book):
    with pytest.raises(meta.MetaError):
        meta.filter_regions("driving_side:left", book)


def test_load_meta_rejects_malformed_files(tmp_path):
    bad = tmp_path / "bad.json"
    for payload in ("[]", "{", json.dumps({"version": 1})):
        bad.write_text(payload)
        with pytest.raises(meta.MetaError):
            meta.load_meta(bad)
    with pytest.raises(meta.MetaError):
        meta.load_meta(tmp_path / "missing.json")


def test_load_meta_rejects_incomplete_country(tmp_path):
    raw = json.loads(meta.DATA_PATH.read_text())
    raw["countries"]["France"].pop("poles")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(raw))
    with pytest.raises(meta.MetaError):
        meta.load_meta(bad)


def test_hierarchical_predict_applies_filter_then_two_stages(tmp_path, monkeypatch):
    image = tmp_path / "frame.png"
    image.write_bytes(b"not decoded by the mock")
    calls = []

    def fake_predict(_image, labels, top_k, **_kwargs):
        calls.append(tuple(labels))
        preferred = "United Kingdom" if "United Kingdom" in labels else None
        if preferred is None and "London, United Kingdom" in labels:
            preferred = "London, United Kingdom"
        ordered = [preferred, *(label for label in labels if label != preferred)]
        return tuple(
            meta.Score(label, 0.8 / (i + 1)) for i, label in enumerate(ordered[:top_k])
        )

    monkeypatch.setattr(meta, "_predict", fake_predict)
    result = meta.hierarchical_predict(image, ["driving_side:left"], top=2)
    assert result.status == "ok"
    assert result.country_scores[0].label == "United Kingdom"
    assert result.city_scores[0].city == "London"
    assert result.city_scores[0].country == "United Kingdom"
    assert result.exclusions
    assert all(label in meta.load_meta().countries for label in calls[0])
    assert calls[1][0] == "London, United Kingdom"


def test_hierarchical_predict_abstains_when_all_regions_eliminated(
    tmp_path, monkeypatch
):
    image = tmp_path / "frame.png"
    image.write_bytes(b"x")
    monkeypatch.setattr(
        meta, "_predict", lambda *_a, **_k: pytest.fail("model must not run")
    )
    result = meta.hierarchical_predict(
        image, ["driving_side:left", "driving_side:right"]
    )
    assert result.status == "unpinnable"
    assert result.country_scores == () and result.city_scores == ()


def test_hierarchical_predict_rejects_unknown_worker_label(tmp_path, monkeypatch):
    image = tmp_path / "frame.png"
    image.write_bytes(b"x")
    monkeypatch.setattr(meta, "_predict", lambda *_a, **_k: (meta.Score("Mars", 0.99),))
    with pytest.raises(meta.MetaError):
        meta.hierarchical_predict(image, ["driving_side:left"])
