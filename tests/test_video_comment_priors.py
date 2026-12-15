"""Fail-first tests for OCR noise, scene gating and the wall/dish/facade physics."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import requests

from geo_rails import (
    _cli_v2_physics,
    _detective_tools_spatial,
    _facade_osm,
    _ocr_clues,
    _ocr_noise,
    _scene_gate,
    _terminator,
    board,
    cli,
    cli_v2,
    cues_auto,
    dish_physics,
    facade_filter,
    wall_shadow,
)
from geo_rails._detective_guard import LoopGuard, _normalize_args, bare_facade_hint
from geo_rails._detective_tools import dispatch
from geo_rails._detective_tools_base import ToolContext
from geo_rails._facade_geom import METERS_PER_DEG_LAT, METERS_PER_DEG_LON, FacadeQuery

YEKATERINBURG = (56.84, 60.61)
WALL_NORMAL = 188.1


def make_image(path: Path, colour: tuple[int, int, int] = (90, 110, 90)) -> Path:
    frame = np.full((160, 240, 3), colour, dtype=np.uint8)
    assert cv2.imwrite(str(path), frame)
    return path


def _ctx(tmp_path: Path, image: Path) -> ToolContext:
    return ToolContext(
        query_image=image, out_dir=tmp_path / "run",
        board=board.Board(tmp_path / "board.json"), timeout=5.0,
    )


# --- 1. OCR texture noise and livery demotion -------------------------------

NOISE_BURST = [
    "——", "e —", "S 4", "| |", "..", "- -", "·", "‘", "1 .", "=", "~~", "»", "▌", "..」",
]
REAL_LINES = ["BAKER STREET W1U 6TY", "12", "105", "A12", "M25", "US-1", "I-95", "渋谷駅"]


def test_noise_flood_filters_200_plus_tokens_and_keeps_real_text() -> None:
    clean, dropped = _ocr_noise.filter_ocr_lines([*NOISE_BURST * 16, *REAL_LINES])
    assert clean == REAL_LINES
    assert len(dropped) == len(NOISE_BURST) * 16
    assert "——" in dropped and "S 4" in dropped and "e —" in dropped


def test_filter_rejects_malformed_input() -> None:
    with pytest.raises(TypeError):
        _ocr_noise.filter_ocr_lines("BAKER STREET")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _ocr_noise.filter_ocr_lines(["ok", 42])  # type: ignore[list-item]
    assert _ocr_noise.filter_ocr_lines([]) == ([], [])


GARBLED_BURST = ["gy —=8°", "N\\ XS", "fg'fﬂ‘", "74 (;;4", "é_;,", ':"‘3"0"1:']


def test_garbled_texture_glyphs_are_noise_and_emit_no_country_prior() -> None:
    # Unfiltered, one stray accent inside a bracket burst invents a French prior.
    assert _ocr_clues.extract_clues(["é_;,"]).country_priors["FR"] > 0.0

    clean, dropped = _ocr_noise.filter_ocr_lines(GARBLED_BURST)
    assert clean == []
    assert dropped == GARBLED_BURST
    assert _ocr_clues.extract_clues(clean).country_priors == {}


def test_weak_word_shard_is_dropped_only_inside_a_noise_burst() -> None:
    burst, kept = _ocr_noise.filter_ocr_lines([*NOISE_BURST * 4, "Dea"])
    assert burst == [] and "Dea" in kept

    clean, dropped = _ocr_noise.filter_ocr_lines(["CAFE", "Dea", "opens 9-5"])
    assert clean == ["CAFE", "Dea", "opens 9-5"] and dropped == []


def test_lone_water_glare_glyph_emits_no_country_prior() -> None:
    keep, _ = _ocr_noise.filter_ocr_lines(["美"])
    assert keep == ["美"]
    assert not _ocr_noise.script_prior_allowed(1)
    glare = _ocr_clues.extract_clues(["美"])
    assert glare.country_priors.get("CN", 0.0) == 0.0
    assert ("script", "CJK") in {(clue.kind, clue.value) for clue in glare.clues}

    genuine = _ocr_clues.extract_clues(["渋谷駅"])
    assert _ocr_noise.script_prior_allowed(3)
    assert genuine.country_priors["JP"] > 0.0


def test_truck_livery_is_demoted_off_fixed_place_evidence() -> None:
    lines = [
        "Kerkstraat 12, 1012 AB Amsterdam",
        "SPEDITION MÜLLER",
        "www.mueller-transport.de",
        "GROOTHANDEL VAN DER MEER",
        "A12",
    ]
    clean, movable = _ocr_noise.split_movable_livery(lines)
    assert movable == [
        "SPEDITION MÜLLER", "www.mueller-transport.de", "GROOTHANDEL VAN DER MEER",
    ]
    assert clean == ["Kerkstraat 12, 1012 AB Amsterdam", "A12"]

    bundle = _ocr_clues.extract_clues(lines)
    assert bundle.movable_lines == tuple(movable)
    assert bundle.country_priors["NL"] > 0.0
    assert "DE" not in bundle.country_priors
    assert all("MÜLLER" not in query.upper() for query in bundle.queries)


# --- 2. Scene-context gate and rare typology --------------------------------


def _water_scorer(_path: Path, prompts) -> list[float]:
    return [0.9 if "open water" in prompt else 0.1 for prompt in prompts]


def _road_scorer(_path: Path, prompts) -> list[float]:
    return [0.9 if "public road or street" in prompt else 0.1 for prompt in prompts]


def test_scene_gate_blocks_road_traits_on_open_water() -> None:
    scene = _scene_gate.classify_scene_context(Path("probe.png"), _water_scorer)
    assert scene["context"] == "open_water"
    assert scene["gate_road"] is True
    allowed, gated = _scene_gate.gate_road_traits(
        ["driving_side", "guardrails", "camera_era"], scene)
    assert "driving_side" in gated and "guardrails" in gated
    assert allowed == ("camera_era",)


def test_scene_gate_keeps_road_traits_on_a_street() -> None:
    scene = _scene_gate.classify_scene_context(Path("probe.png"), _road_scorer)
    assert scene["context"] == "road_street"
    assert scene["gate_road"] is False
    allowed, gated = _scene_gate.gate_road_traits(["driving_side", "bollards"], scene)
    assert gated == () and allowed == ("driving_side", "bollards")


def test_scene_gate_degrades_on_short_mock_scores() -> None:
    scene = _scene_gate.classify_scene_context(Path("probe.png"), lambda _p, _t: [0.5])
    assert scene == _scene_gate._unknown_scene()
    assert _scene_gate.classify_typology(Path("probe.png"), lambda _p, _t: [0.5]) == []
    degraded = _scene_gate.classify_scene_context(
        Path("probe.png"),
        lambda _p, _t: (_ for _ in ()).throw(OSError("backend down")),
    )
    assert degraded["context"] == "unknown" and degraded["gate_road"] is False


def test_typology_probes_reach_rare_morphologies() -> None:
    def scorer(_path: Path, prompts) -> list[float]:
        return [0.9 if "guided busway" in prompt else 0.05 for prompt in prompts]

    rows = _scene_gate.classify_typology(Path("probe.png"), scorer)
    assert [row["label"] for row in rows] == ["uk_guided_busway"]
    assert rows[0]["score"] >= _scene_gate.TYPOLOGY_MIN_SCORE


def test_cues_end_to_end_gates_driving_side_on_water(tmp_path: Path) -> None:
    image = make_image(tmp_path / "water.png")

    def scorer(_path: Path, prompts) -> list[float]:
        out = []
        for prompt in prompts:
            if "open water" in prompt or "on the left side" in prompt:
                out.append(0.9)
            else:
                out.append(0.1)
        return out

    result = cues_auto.extract_visual_cues(image, scorer=scorer)
    assert result.scene_context["context"] == "open_water"
    assert all(detection.trait != "driving_side" for detection in result.hard_cues)
    assert result.recommended_meta_args["scene_context"]["gate_road"] is True


def test_cues_end_to_end_keeps_driving_side_on_a_road(tmp_path: Path) -> None:
    image = make_image(tmp_path / "road.png")

    def scorer(_path: Path, prompts) -> list[float]:
        out = []
        for prompt in prompts:
            if prompt.startswith("a photo taken from a public road") or (
                "on the left side" in prompt
            ):
                out.append(0.9)
            else:
                out.append(0.1)
        return out

    result = cues_auto.extract_visual_cues(image, scorer=scorer)
    assert result.scene_context["context"] == "road_street"
    assert [detection.value for detection in result.hard_cues] == ["left"]


# --- 3. Geostationary dish physics ------------------------------------------


def test_sat_az_el_due_south_and_equatorial_skew() -> None:
    az, elevation, skew = dish_physics.sat_az_el(56.84, 60.61, 60.61)
    assert az == pytest.approx(180.0, abs=0.01)
    assert elevation > 20.0
    assert skew == pytest.approx(0.0, abs=0.01)

    eq_az, eq_el, eq_skew = dish_physics.sat_az_el(0.0, 0.0, 10.0)
    assert eq_az == pytest.approx(90.0, abs=0.01)
    assert eq_el > 60.0
    assert abs(eq_skew) == pytest.approx(90.0, abs=0.01)


def test_dish_wall_side_rules_out_the_west_slot() -> None:
    result = dish_physics.analyze_dish_on_wall(
        *YEKATERINBURG, dish_side="right", wall_normal_deg=WALL_NORMAL)
    compatible = [row["sat_lon"] for row in result["compatible_slots"]]
    ruled_out = {row["sat_lon"]: row["reason"] for row in result["ruled_out_slots"]}
    assert 36.0 in ruled_out
    assert "right side" in ruled_out[36.0]
    assert {75.0, 80.0, 85.2, 90.0} <= set(compatible)
    assert result["best_slot"]["sat_lon"] in compatible


def test_dish_side_flip_accepts_the_west_slot() -> None:
    result = dish_physics.analyze_dish_on_wall(
        *YEKATERINBURG, dish_side="left", wall_normal_deg=WALL_NORMAL)
    assert 36.0 in [row["sat_lon"] for row in result["compatible_slots"]]
    assert 75.0 not in [row["sat_lon"] for row in result["compatible_slots"]]


def test_dish_latitude_band_and_feasible_normals() -> None:
    band = dish_physics.latitude_band_from_dish_el(24.05)
    assert band["lat_abs_min_deg"] <= YEKATERINBURG[0] <= band["lat_abs_max_deg"]
    feasible = dish_physics.feasible_wall_normals_for_dish(
        *YEKATERINBURG, dish_side="right", step_deg=5.0)
    assert any(low <= WALL_NORMAL <= high for low, high in feasible["intervals"])
    assert feasible["coverage_deg"] > 0.0


def test_dish_input_validation_is_loud() -> None:
    with pytest.raises(ValueError):
        dish_physics.sat_az_el(95.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        dish_physics.analyze_dish_on_wall(*YEKATERINBURG, dish_side="up")
    with pytest.raises(ValueError):
        dish_physics.feasible_wall_normals_for_dish(*YEKATERINBURG, sat_lons=())
    with pytest.raises(ValueError):
        dish_physics.latitude_band_from_dish_el(120.0)


# --- 4. Vertical wall shadow and terminator ---------------------------------


def test_wall_shadow_morning_slope_inverts_to_afternoon() -> None:
    morning = wall_shadow.solve_wall_shadow(
        *YEKATERINBURG, "2025-04-23", WALL_NORMAL, -0.18, 1.0, 6.0)
    assert morning["matches"]
    assert all(row["predicted_angle_deg"] < 0.0 for row in morning["matches"])
    assert all(int(row["local"][11:13]) <= 12 for row in morning["matches"])

    afternoon = wall_shadow.solve_wall_shadow(
        *YEKATERINBURG, "2025-04-23", WALL_NORMAL, 0.18, 1.0, 6.0)
    assert afternoon["matches"]
    assert all(row["predicted_angle_deg"] > 0.0 for row in afternoon["matches"])
    assert all(int(row["local"][11:13]) >= 12 for row in afternoon["matches"])


def test_wall_shadow_unknown_normal_intervals() -> None:
    solved = wall_shadow.feasible_wall_normals_from_shadow_slope(
        *YEKATERINBURG, "2025-04-23", -0.18, 1.0, step_deg=5.0)
    assert any(low <= WALL_NORMAL <= high for low, high in solved["intervals"])
    assert solved["times"]


def test_wall_shadow_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        wall_shadow.solve_wall_shadow(*YEKATERINBURG, "2025-04-23", WALL_NORMAL, 0.2, 0.0)
    with pytest.raises(ValueError):
        wall_shadow.solve_wall_shadow(*YEKATERINBURG, "not-a-date", WALL_NORMAL, 0.2, 1.0)
    with pytest.raises(TypeError):
        wall_shadow.filter_by_terminator([{"lat": "x", "lon": 1.0}], "2025-04-23T02:00:00Z")


def test_terminator_splits_day_from_night() -> None:
    day = wall_shadow.is_sunlit_at(*YEKATERINBURG, "2025-04-23T02:00:00Z")
    night = wall_shadow.is_sunlit_at(*YEKATERINBURG, "2025-04-23T20:00:00Z")
    assert day["sunlit"] is True and day["daylight"] is True
    assert night["sunlit"] is False and night["daylight"] is False

    rows = [{"lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1]},
            {"lat": -33.92, "lon": 18.42}]
    kept = wall_shadow.filter_by_terminator(rows, "2025-04-23T02:00:00Z")
    assert [row["lat"] for row in kept] == [YEKATERINBURG[0]]
    assert kept[0]["sun_el_deg"] > 0.0


# --- 5. 3D facade filter ----------------------------------------------------


def _way(nodes: list[tuple[float, float]], osm_id: int, levels: str = "3") -> dict:
    return {
        "type": "way", "id": osm_id,
        "tags": {"building": "yes", "building:levels": levels},
        "geometry": [{"lat": lat, "lon": lon} for lat, lon in nodes],
    }


CCW_SQUARE = [(0.0, 0.0), (0.0, 0.0001), (0.0001, 0.0001), (0.0001, 0.0)]


def test_facade_normals_are_signed_outward_for_both_windings() -> None:
    ccw = facade_filter.filter_building_facades(
        [_way(CCW_SQUARE, 1)], max_results=10, dedupe_ways=False)
    cw = facade_filter.filter_building_facades(
        [_way(list(reversed(CCW_SQUARE)), 2)], max_results=10, dedupe_ways=False)
    assert sorted(row["normal_deg"] for row in ccw) == [0.0, 90.0, 180.0, 270.0]
    assert sorted(row["normal_deg"] for row in cw) == [0.0, 90.0, 180.0, 270.0]


def test_facade_sun_facing_and_target_normals() -> None:
    rows = facade_filter.filter_building_facades(
        [_way(CCW_SQUARE, 1)], target_normals=[(170.0, 190.0)], sun_az_deg=180.0)
    assert [row["normal_deg"] for row in rows] == [180.0]
    behind = facade_filter.filter_building_facades(
        [_way(CCW_SQUARE, 1)], sun_az_deg=0.0, max_results=10)
    assert [row["normal_deg"] for row in behind] == [0.0]


def test_facade_neighbor_building_occludes_the_sun() -> None:
    tall = _way([(-0.0002, 0.0), (-0.0002, 0.0001), (-0.0003, 0.0001), (-0.0003, 0.0)],
                2, levels="10")
    short = _way([(-0.0002, 0.0), (-0.0002, 0.0001), (-0.0003, 0.0001), (-0.0003, 0.0)],
                 3, levels="1")
    shaded = facade_filter.filter_building_facades(
        [_way(CCW_SQUARE, 1), tall], target_normals=[(170.0, 190.0)],
        sun_az_deg=180.0, sun_el_deg=5.0)
    front = next(row for row in shaded if row["way_id"] == 1)
    assert front["occluded"] is True
    assert 18.0 <= front["occluders_m"][0] <= 25.0

    clear = facade_filter.filter_building_facades(
        [_way(CCW_SQUARE, 1), short], target_normals=[(170.0, 190.0)],
        sun_az_deg=180.0, sun_el_deg=5.0)
    assert next(row for row in clear if row["way_id"] == 1)["occluded"] is False


def _rect_way(corners_m: list[tuple[float, float]], osm_id: int) -> dict:
    """A building whose corners are given in local east/north metres from (0, 0)."""
    return _way([(north / METERS_PER_DEG_LAT, east / METERS_PER_DEG_LON)
                 for east, north in corners_m], osm_id)


def test_facade_name_falls_back_to_street_and_number() -> None:
    unnamed = _way(CCW_SQUARE, 7)
    unnamed["tags"] = {
        "building": "yes", "addr:street": "Заводская улица", "addr:housenumber": "36"}
    assert {row["name"] for row in facade_filter.filter_building_facades([unnamed])} == {
        "Заводская улица 36"}

    named = _way(CCW_SQUARE, 8)
    named["tags"] = {"building": "yes", "name": "Техникум", "addr:street": "Заводская"}
    assert facade_filter.filter_building_facades([named])[0]["name"] == "Техникум"


def test_facade_ranking_prefers_normal_alignment_over_wall_length() -> None:
    aligned = _rect_way([(0.0, 0.0), (11.0, 0.0), (11.0, 11.0), (0.0, 11.0)], 11)
    # 110 m wall whose normal sits 45 degrees off the sun, far enough north that it
    # cannot shade the aligned wall.
    off = (-0.7071 * 110.0, 300.0 - 0.7071 * 110.0)
    skewed = _rect_way([
        (0.0, 300.0), off, (off[0] + 7.1, off[1] - 7.1), (7.1, 300.0 - 7.1)], 12)

    rows = facade_filter.filter_building_facades(
        [aligned, skewed], sun_az_deg=180.0, max_results=10, dedupe_ways=False)
    assert rows[0]["way_id"] == 11 and rows[0]["facing_dev_deg"] == 0.0
    # Alignment is bucketed before wall width: the long skewed wall comes second
    # even though it is ten times longer than the aligned one.
    longest = max(rows, key=lambda row: row["length_m"])
    assert longest["way_id"] == 12 and longest["length_m"] > rows[0]["length_m"]
    assert rows[0]["facing_dev_deg"] < longest["facing_dev_deg"]


def test_facade_filter_rejects_malformed_elements() -> None:
    assert facade_filter.filter_building_facades([]) == []
    assert facade_filter.filter_building_facades([{"type": "node", "id": 1}]) == []
    with pytest.raises(TypeError):
        facade_filter.filter_building_facades("nodes")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        facade_filter.filter_building_facades([{
            "type": "way", "id": 4,
            "geometry": [{"lat": "x", "lon": 1}, {"lat": 0.0, "lon": 1}],
        }])
    with pytest.raises(ValueError):
        facade_filter.filter_building_facades([_way(CCW_SQUARE, 1)], min_edge_m=0.0)


# --- 6. Detective dispatch, speculative guard and CLI -----------------------


def test_detective_dispatch_runs_the_physics_actions(tmp_path: Path) -> None:
    image = make_image(tmp_path / "q.png")
    ctx = _ctx(tmp_path, image)

    dish = dispatch("dish_analyze", {
        "lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1],
        "dish_side": "right", "wall_normal_deg": WALL_NORMAL}, ctx)
    assert dish.ok and dish.payload["ok"] is True
    assert any(row["sat_lon"] == 36.0 for row in dish.payload["ruled_out_slots"])

    shadow = dispatch("wall_shadow", {
        "lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1], "date": "2025-04-23",
        "wall_normal_deg": WALL_NORMAL, "dx_right_ratio": -0.18,
        "dy_down_ratio": 1.0}, ctx)
    assert shadow.ok and shadow.payload["windows"]
    assert "flip dx_right_ratio" in shadow.payload["next_hint"]

    bad = dispatch("dish_analyze", {
        "lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1], "dish_side": "up"}, ctx)
    assert bad.ok is False and "dish_side" in str(bad.error)


def test_detective_facade_sun_reads_stubbed_fetch(tmp_path: Path, monkeypatch) -> None:
    image = make_image(tmp_path / "q.png")
    ctx = _ctx(tmp_path, image)
    monkeypatch.setattr(
        _detective_tools_spatial, "query_facade_sun_candidates",
        lambda *_args, **_kwargs: {
            "source": "stub", "elements": 2, "occluded_count": 0,
            "facades": [{"way_id": 9, "normal_deg": 180.0, "lat": 56.84, "lon": 60.61,
                         "occluded": False}],
        },
    )
    result = dispatch("facade_sun", {
        "lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1]}, ctx)
    assert result.ok and result.payload["facades"][0]["way_id"] == 9
    assert result.payload["source"] == "stub"


def test_bare_facade_guard_keeps_wall_guesses_unverified() -> None:
    hint = bare_facade_hint("add_hypothesis", {
        "label": "bare brick facade", "evidence": "red brick masonry wall"})
    assert hint is not None and "dish_analyze" in hint
    assert bare_facade_hint("finish", {"summary": "soviet panel block"}) is not None
    assert bare_facade_hint("add_hypothesis", {
        "label": "brick wall", "evidence": "12 Baker Street"}) is None
    assert bare_facade_hint("dish_analyze", {"label": "brick wall"}) is None

    guard = LoopGuard()
    guard.record_dispatch("add_hypothesis", {
        "label": "bare brick wall", "evidence": "red brick"})
    observed = guard.observe("add_hypothesis", {"ok": True})
    assert "Unverified architecture hypothesis" in observed["next_hint"]


def test_physics_args_normalize_float_jitter() -> None:
    left = _normalize_args("wall_shadow", {"lat": 56.84, "dx_right_ratio": 0.12344})
    right = _normalize_args("wall_shadow", {"lat": 56.84, "dx_right_ratio": 0.12346})
    assert left == right


def test_cli_registers_and_runs_the_physics_subcommands(capsys, monkeypatch) -> None:
    parser = cli.build_parser()
    dish = parser.parse_args([
        "dish", "--lat", "56.84", "--lon", "60.61", "--dish-side", "right",
        "--wall-normal", "188.1"])
    assert dish.dish_side == "right" and dish.min_el == 5.0
    shadow = parser.parse_args([
        "wall-shadow", "--lat", "56.84", "--lon", "60.61",
        "--date", "2025-04-23", "--dx-right", "-0.18", "--dy-down", "1.0"])
    assert shadow.func.__name__ == "cmd_wall_shadow"
    term = parser.parse_args([
        "terminator", "--utc", "2025-04-23T02:00:00Z", "--lat", "56.84",
        "--lon", "60.61"])
    assert term.func.__name__ == "cmd_terminator"
    facade = parser.parse_args([
        "facade-sun", "--lat", "56.84", "--lon", "60.61", "--normals", "150:210"])
    assert facade.normals == "150:210"

    assert cli.main(["dish", "--lat", "56.84", "--lon", "60.61",
                     "--dish-side", "right", "--wall-normal", "188.1"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["compatible_slots"]

    assert cli.main(["terminator", "--utc", "2025-04-23T02:00:00Z",
                     "--lat", "56.84", "--lon", "60.61"]) == 0
    assert json.loads(capsys.readouterr().out)["sunlit"] is True
    assert cli.main(["terminator", "--utc", "2025-04-23T20:00:00Z",
                     "--lat", "56.84", "--lon", "60.61"]) == 1
    assert json.loads(capsys.readouterr().out)["sunlit"] is False

    monkeypatch.setattr(
        _cli_v2_physics, "query_facade_sun_candidates",
        lambda *_args, **_kwargs: {
            "source": "stub", "elements": 1, "occluded_count": 0,
            "facades": [{"way_id": 3, "occluded": False}],
        },
    )
    assert cli.main(["facade-sun", "--lat", "56.84", "--lon", "60.61"]) == 0
    assert json.loads(capsys.readouterr().out)["facades"][0]["way_id"] == 3


def test_cli_wall_shadow_needs_ratios_and_unknown_normal_path(capsys, monkeypatch) -> None:
    assert cli.main(["wall-shadow", "--lat", "56.84", "--lon", "60.61",
                     "--date", "2025-04-23"]) == 2
    assert "dx-right" in json.loads(capsys.readouterr().out)["error"]

    assert cli.main(["wall-shadow", "--lat", "56.84", "--lon", "60.61",
                     "--date", "2025-04-23", "--dx-right", "-0.18",
                     "--dy-down", "1.0"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["intervals"] and payload["coverage_deg"] > 0.0


def test_cli_physics_module_is_wired_into_v2() -> None:
    assert hasattr(cli_v2, "add_physics_parsers")
    assert _cli_v2_physics.add_physics_parsers is not None


# --- 7. Facade fetch boundary and failure paths -----------------------------


def test_osm_xml_fallback_parses_ways_with_int_ids() -> None:
    from geo_rails import _facade_osm

    xml = b"""<?xml version="1.0"?><osm>
      <node id="1" lat="0.0" lon="0.0"/><node id="2" lat="0.0" lon="0.0001"/>
      <node id="3" lat="0.0001" lon="0.0001"/><node id="4" lat="0.0001" lon="0.0"/>
      <way id="55"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/>
        <tag k="building" v="yes"/><tag k="building:levels" v="4"/></way>
    </osm>"""
    ways = facade_filter.parse_facade_elements(_facade_osm._xml_elements(xml))
    assert [way.osm_id for way in ways] == [55]
    assert ways[0].height_m == pytest.approx(4 * 3.2)


def test_facade_payload_shapes_reject_bad_json() -> None:
    from geo_rails import _facade_osm

    assert _facade_osm._json_elements({"elements": []}) == []
    with pytest.raises(TypeError):
        _facade_osm._json_elements([{"elements": []}])
    with pytest.raises(TypeError):
        _facade_osm._json_elements({"elements": "nope"})
    with pytest.raises(ValueError):
        _facade_osm._xml_elements(b"not xml <<")


class _DeadSession:
    """Every Overpass mirror and the OSM fallback fail, as on an offline box."""

    def get(self, *_args, **_kwargs):
        raise requests.ConnectionError("offline")


def test_facade_fetch_raises_when_every_mirror_is_down() -> None:
    with pytest.raises(RuntimeError, match="failed on every Overpass mirror"):
        _facade_osm.query_facade_sun_candidates(
            FacadeQuery(0.0, 0.0, radius_m=50), session=_DeadSession())


def test_facade_fetch_validates_radius_and_timeout() -> None:
    with pytest.raises(TypeError):
        _facade_osm.query_facade_sun_candidates(
            FacadeQuery(0.0, 0.0, radius_m=250.5))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _facade_osm.query_facade_sun_candidates(0.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _facade_osm.query_facade_sun_candidates(FacadeQuery(0.0, 0.0, radius_m=5))
    with pytest.raises(ValueError):
        _facade_osm.query_facade_sun_candidates(FacadeQuery(0.0, 0.0, radius_m=50, timeout=0.0))


# --- 7. Review fixes: typology baseline, facade rank, guard, boundaries ------


def _typology_vector(**weights: float) -> list[float]:
    """A synthetic batched typology softmax: rare labels, baseline, reject."""
    labels = [
        label for label, _prompt in
        (*_scene_gate.TYPOLOGY_PROMPTS, *_scene_gate.TYPOLOGY_BASELINE_PROMPTS,
         *_scene_gate.TYPOLOGY_REJECT_PROMPTS)
    ]
    return [weights.get(label, 0.0) for label in labels]


def test_ordinary_scene_emits_no_rare_typology() -> None:
    # #1..#9 of the real set score like this: a lone rare prompt hoovering the
    # softmax because it had nothing ordinary to compete with.
    ordinary = _typology_vector(ordinary_urban_scene=0.88, rocket_launch_gantry=0.12)
    assert _scene_gate.typology_from_scores(ordinary) == []


def test_contested_typology_must_beat_the_ordinary_baseline() -> None:
    # An abandoned concrete-panel interior: over the threshold, but the ordinary
    # baseline still owns four tenths of the frame, so it is not a rare morphology.
    contested = _typology_vector(soviet_panel_apartment=0.60, ordinary_urban_scene=0.40)
    assert _scene_gate.typology_from_scores(contested) == []
    genuine = _typology_vector(
        uk_guided_busway=0.99, ordinary_urban_scene=0.005, ordinary_rural_scene=0.005)
    assert [row["label"] for row in _scene_gate.typology_from_scores(genuine)] == [
        "uk_guided_busway"]


def test_typology_rejects_a_vector_without_the_baseline_pair() -> None:
    assert _scene_gate.typology_from_scores([0.9] * len(_scene_gate.TYPOLOGY_PROMPTS)) == []


def test_scene_gate_blocks_road_traits_when_non_road_mass_splits() -> None:
    # Water and bare facade split the non-road mass, so no single context wins:
    # the road gate must still fire because the road share is only 0.2.
    scene = _scene_gate.scene_from_scores([0.2, 0.45, 0.05, 0.0, 0.30])
    assert scene["gate_road"] is True
    assert "driving_side" in scene["gated_traits"]
    allowed, gated = _scene_gate.gate_road_traits(["driving_side", "camera_era"], scene)
    assert allowed == ("camera_era",) and gated == ("driving_side",)


def test_scene_gate_keeps_road_traits_when_the_road_owns_the_frame() -> None:
    scene = _scene_gate.scene_from_scores([0.62, 0.12, 0.12, 0.07, 0.07])
    assert scene["context"] == "road_street" and scene["gate_road"] is False


def _square_way(osm_id: int, east: float, north: float, size: float = 10.0) -> dict:
    return _rect_way([
        (east, north), (east + size, north), (east + size, north + size),
        (east, north + size),
    ], osm_id)


def test_facade_ranks_the_near_wall_first_and_honours_the_radius() -> None:
    near = _square_way(31, 0.0, 1.3)
    far = _square_way(32, 0.0, 105.0)
    rows = facade_filter.filter_building_facades(
        [far, near], [(175.0, 200.0)], 142.0, 5.0, 25,
        sun_el_deg=40.0, ref_point=(0.0, 0.0), radius_m=120.0)
    assert rows[0]["way_id"] == 31
    assert rows[0]["dist_m"] < 15.0
    assert all(row["dist_m"] < 120.0 for row in rows)
    capped = facade_filter.filter_building_facades(
        [far, near], [(175.0, 200.0)], 142.0, 5.0, 25,
        sun_el_deg=40.0, ref_point=(0.0, 0.0), radius_m=60.0)
    assert {row["way_id"] for row in capped} == {31}


def test_facade_dedupes_one_segment_per_building() -> None:
    square = _square_way(33, 0.0, 0.0)
    per_way = facade_filter.filter_building_facades([square], max_results=10)
    every_side = facade_filter.filter_building_facades(
        [square], max_results=10, dedupe_ways=False)
    assert len(per_way) == 1 and len(every_side) == 4
    assert {row["way_id"] for row in every_side} == {33}


def test_facade_filter_rejects_bad_sun_and_radius() -> None:
    elements = [_way(CCW_SQUARE, 1)]
    with pytest.raises(ValueError):
        facade_filter.filter_building_facades(elements, sun_el_deg=float("nan"))
    with pytest.raises(TypeError):
        facade_filter.filter_building_facades(elements, sun_el_deg=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        facade_filter.filter_building_facades(elements, radius_m=float("inf"))
    with pytest.raises(TypeError):
        facade_filter.filter_building_facades(elements, ref_point=(0.0,))  # type: ignore[arg-type]


def test_facade_segments_do_not_collide_when_ids_are_missing() -> None:
    first = {"type": "way", "geometry": [{"lat": lat, "lon": lon} for lat, lon in CCW_SQUARE]}
    second = {**first, "geometry": [
        {"lat": lat + 0.0005, "lon": lon + 0.0005} for lat, lon in CCW_SQUARE]}
    ways = facade_filter.parse_facade_elements([first, second])
    assert len({way.osm_id for way in ways}) == 2


def test_facade_sun_forwards_target_normals_and_keeps_max_results(
    tmp_path: Path, monkeypatch,
) -> None:
    image = make_image(tmp_path / "q.png")
    ctx = _ctx(tmp_path, image)
    captured: dict = {}

    def fake_fetch(query, **_kwargs):
        captured["query"] = query
        return {
            "source": "stub", "elements": 1, "occluded_count": 0,
            "facades": [{"way_id": i, "occluded": False} for i in range(30)],
        }

    monkeypatch.setattr(_detective_tools_spatial, "query_facade_sun_candidates", fake_fetch)
    result = dispatch("facade_sun", {
        "lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1],
        "target_normals": "175:200", "max_results": 25}, ctx)
    assert result.ok
    assert captured["query"].target_normals == ((175.0, 200.0),)
    assert len(result.payload["facades"]) == 25
    dispatch("facade_sun", {
        "lat": YEKATERINBURG[0], "lon": YEKATERINBURG[1],
        "target_normals": [[175, 200], [10, 30]]}, ctx)
    assert captured["query"].target_normals == ((175.0, 200.0), (10.0, 30.0))
    with pytest.raises(ValueError):
        _detective_tools_spatial.parse_target_normals({"target_normals": "175"})


def test_facade_words_need_word_boundaries_and_no_solar_panels() -> None:
    assert bare_facade_hint("finish", {"summary": "a seawall along the cornwall coast"}) is None
    assert bare_facade_hint("finish", {"summary": "wallpaper pattern in the room"}) is None
    assert bare_facade_hint("finish", {"summary": "solar panels on the roof"}) is None
    assert bare_facade_hint("finish", {"summary": "bare brick facade"}) is not None


def test_short_street_and_house_number_counts_as_a_hard_anchor() -> None:
    for anchor in ("Заводская 36", "42 High Rd", "Rue de Rivoli 18"):
        assert bare_facade_hint(
            "add_hypothesis", {"label": "brick wall", "evidence": anchor}
        ) is None, anchor


def test_facade_nudge_is_suppressed_once_an_anchor_was_tested() -> None:
    pristine = LoopGuard()
    assert pristine.observe("add_hypothesis", {"ok": True}) == {"ok": True}

    walls = {"label": "bare brick wall", "evidence": "red brick"}
    physics = LoopGuard()
    physics.record_dispatch("facade_sun", {"lat": 1.0, "lon": 2.0})
    physics.record_dispatch("add_hypothesis", walls)
    assert "next_hint" not in physics.observe("add_hypothesis", {"ok": True})

    locked = LoopGuard()
    locked.record_dispatch("match", {"candidate_id": "h01"})
    locked.observe("match", {"decision": "LOCK"})
    locked.record_dispatch("add_hypothesis", walls)
    assert "next_hint" not in locked.observe("add_hypothesis", {"ok": True})


def test_physics_boundaries_reject_nan_and_bool() -> None:
    with pytest.raises(TypeError):
        dish_physics.analyze_dish_on_wall(True, 60.61)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dish_physics.analyze_dish_on_wall(float("nan"), 60.61)
    with pytest.raises(TypeError):
        dish_physics.analyze_dish_on_wall(56.84, 60.61, wall_normal_deg=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wall_shadow.solve_wall_shadow(56.84, float("nan"), "2025-04-23", 188.1, -0.18, 1.0)
    with pytest.raises(TypeError):
        wall_shadow.solve_wall_shadow(True, 60.61, "2025-04-23", 188.1, -0.18, 1.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        wall_shadow.is_sunlit_at(56.84, 60.61, "2025-04-23T10:00:00Z", float("nan"))


def test_dish_best_slot_without_a_wall_normal_is_the_highest_satellite() -> None:
    result = dish_physics.analyze_dish_on_wall(56.84, 60.61, "any", None, 5.0)
    compatible = result["compatible_slots"]
    assert result["best_slot"]["el_deg"] == max(row["el_deg"] for row in compatible)


def test_terminator_normalizes_aware_instants_to_utc() -> None:
    payload = _terminator.is_sunlit_at(56.84, 60.61, "2025-04-23T13:00:00+03:00")
    assert payload["utc"] == "2025-04-23T10:00:00+00:00"
    same = _terminator.is_sunlit_at(56.84, 60.61, "2025-04-23T10:00:00Z")
    assert payload["sun_el_deg"] == same["sun_el_deg"]


def test_cli_normals_need_two_numbers() -> None:
    assert _cli_v2_physics._parse_normals("175:200,10:30") == [(175.0, 200.0), (10.0, 30.0)]
    for bad in ("175", "175:", ":200", "175:200:210", "a:b"):
        with pytest.raises(ValueError):
            _cli_v2_physics._parse_normals(bad)


def test_house_units_and_civic_operators_survive_the_ocr_filter() -> None:
    clean, noise = _ocr_noise.filter_ocr_lines(["12a", "4b", "Transport for London", "—"])
    assert clean == ["12a", "4b", "Transport for London"]
    assert noise == ["—"]
    fixed, movable = _ocr_noise.split_movable_livery(
        ["Transport for London", "SPEDITION MÜLLER", "www.mueller-transport.de"])
    assert fixed == ["Transport for London"]
    assert movable == ["SPEDITION MÜLLER", "www.mueller-transport.de"]
