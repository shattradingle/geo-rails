"""Turn-0 auto-routing: scene/typology gates, OCR noise flood, solver auto-Overpass."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from geo_rails import _detective_intake as intake_mod
from geo_rails import _detective_prompt as prompt
from geo_rails import _scene_gate, _turn0_routing, solver
from geo_rails._detective_media import MediaInfo
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board

BARE = {"context": "bare_facade", "score": 0.7, "gate_road": True}
# Texture bursts a glare/foliage frame makes the decoder emit by the hundreds.
TEXTURE = ("#12", "#34", "#47", "#69", "1|2", "~~2", "00|", "¡¡2")


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (40, 90, 140)).save(path)
    return path


@pytest.fixture()
def ctx(tmp_path: Path, photo: Path) -> ToolContext:
    return ToolContext(photo, tmp_path, Board(tmp_path / "board.json"),
                       timeout=1.0, image_size=(400, 300))


def _patch_intake(monkeypatch: pytest.MonkeyPatch, cues: dict[str, object],
                  lines: tuple[object, ...]) -> None:
    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: lines)
    monkeypatch.setattr(intake_mod.cues_auto, "extract_visual_cues",
                        lambda _p: SimpleNamespace(**cues))
    monkeypatch.setattr(intake_mod.plonk, "predict_plonk",
                        lambda _p, **_k: SimpleNamespace(hotspots=()))
    monkeypatch.setattr(intake_mod.geoclip, "predict_geoclip",
                        lambda _p, **_k: SimpleNamespace(hotspots=()))
    monkeypatch.setattr(intake_mod.meta, "hierarchical_predict",
                        lambda _p, **_k: SimpleNamespace(
                            status="ok", country_scores=(), city_scores=()))
    monkeypatch.setattr(intake_mod, "prepare_match_query",
                        lambda _p, _o, auto_mask=True: _p)


def _line(text: str, confidence: float, source: str = "rapid") -> object:
    return intake_mod.ocr_anchor.OcrLine(text, confidence, (1, 2, 3, 4), source)


def test_typology_routes_cover_every_scene_gate_label() -> None:
    labels = {label for label, _prompt in _scene_gate.TYPOLOGY_PROMPTS}
    assert labels <= set(_turn0_routing.TYPOLOGY_ROUTES)
    for route in _turn0_routing.TYPOLOGY_ROUTES.values():
        assert route.overpass_tags and route.seed_queries and route.actions


def test_routing_maps_rare_typology_and_bare_facade() -> None:
    cues = {"scene_context": BARE,
            "typology": [{"label": "uk_guided_busway", "score": 0.62}]}
    routing = _turn0_routing.build_turn0_routing(cues, ocr_empty=True)
    assert routing["scene_context"] == "bare_facade"
    assert routing["bare_facade_gate"] is True
    assert routing["typology_labels"] == ["uk_guided_busway"]
    assert routing["overpass_tags"] == ["highway=bus_guideway", "busway=yes"]
    assert "guided busway UK" in routing["search_queries"]
    for action in ("dish_analyze", "wall_shadow", "facade_sun", "reverse",
                   "overpass_intersect", "web_search", "crop"):
        assert action in routing["recommended_actions"]
    assert any("dish_analyze" in text for text in routing["directives"])
    assert len(routing["overpass_tags"]) <= _turn0_routing.MAX_OVERPAST_TAGS
    assert len(routing["search_queries"]) <= _turn0_routing.MAX_SEARCH_QUERIES
    assert len(routing["directives"]) <= _turn0_routing.MAX_DIRECTIVES


def test_routing_survived_junk_wire_shapes() -> None:
    for junk in (None, {}, {"scene_context": None, "typology": "nonsense"},
                 {"scene_context": {"context": "beach_party"}, "typology": [None, 5]}):
        routing = _turn0_routing.build_turn0_routing(junk)
        assert routing["scene_context"] == "unknown"
        assert routing["bare_facade_gate"] is False
        assert routing["typology_labels"] == []
        assert routing["overpass_tags"] == []
        assert not _turn0_routing.routing_prompt_lines({"routing": routing})


def test_routing_prompt_lines_stay_silent_on_ordinary_street_scene() -> None:
    street = {"scene_context": {"context": "road_street", "gate_road": False},
              "typology": []}
    routing = _turn0_routing.build_turn0_routing(street)
    assert _turn0_routing.routing_prompt_lines({"routing": routing}) == []
    assert _turn0_routing.routing_prompt_lines(None) == []
    assert _turn0_routing.routing_prompt_lines({"ocr_empty": True}) == []


def test_cues_worker_preserves_scene_context_and_typology(ctx: ToolContext,
                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    row = {"label": "volcanic_caldera_lake", "score": 0.61}
    _patch_intake(monkeypatch, {"hard_cues": (), "soft_cues": (),
                                "recommended_meta_args": {}, "scene_context": BARE,
                                "typology": (row,)}, ())
    payload = intake_mod._cues_worker(ctx)
    assert payload["scene_context"] == BARE
    assert payload["typology"] == [row]
    assert isinstance(payload["scene_context"], dict)


def test_cues_worker_tolerates_fakes_without_scene_fields(ctx: ToolContext,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_intake(monkeypatch, {"hard_cues": (), "soft_cues": (),
                                "recommended_meta_args": {}}, ())
    payload = intake_mod._cues_worker(ctx)
    assert payload["scene_context"] == {} and payload["typology"] == []


def test_ocr_worker_demotes_texture_flood(ctx: ToolContext,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    flood = tuple(_line(TEXTURE[i % len(TEXTURE)], 0.91) for i in range(216))
    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: flood)
    payload = intake_mod._ocr_worker(ctx)
    assert payload["lines"] == [] and payload["count"] == 0
    assert payload["empty"] is True
    assert payload["ignored_count"] == 216
    monkeypatch.setenv("GEO_AUTO_REVERSE", "1")
    monkeypatch.setattr(intake_mod._reverse_serpapi, "load_api_key", lambda: "key")
    assert intake_mod._should_auto_reverse(payload) is True


def test_ocr_worker_flags_movable_livery(ctx: ToolContext,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    lines = (_line("GROOTHANDEL", 0.94), _line("Main St", 0.9),
             _line("De Kurk", 0.88))
    monkeypatch.setattr(intake_mod.ocr_anchor, "ocr_image", lambda _p: lines)
    payload = intake_mod._ocr_worker(ctx)
    assert payload["movable_lines"] == ["GROOTHANDEL"]
    assert [row["text"] for row in payload["lines"]] == ["Main St", "De Kurk"]
    assert payload["empty"] is False


def test_filter_turn0_ocr_rows_survives_empty_and_malformed() -> None:
    assert _turn0_routing.filter_turn0_ocr_rows([]) == ([], [], 0)
    kept, moved, dropped = _turn0_routing.filter_turn0_ocr_rows(
        [None, {"text": None}, {"text": 12}, {"text": "Main St"}])
    # A bare house number is real dwelling evidence; only the empty text is noise.
    assert [row["text"] for row in kept] == [12, "Main St"]
    assert moved == [] and dropped == 1


def test_filter_turn0_ocr_rows_drags_livery_group_and_keeps_duplicates() -> None:
    rows = [{"text": "GROOTHANDEL"}, {"text": "www.dekurk.nl"},
            {"text": "Main St"}, {"text": "Main St"},
            {"text": "#12"}, {"text": "#34"}]
    kept, moved, dropped = _turn0_routing.filter_turn0_ocr_rows(rows)
    assert [row["text"] for row in kept] == ["Main St", "Main St"]
    assert [row["text"] for row in moved] == ["GROOTHANDEL", "www.dekurk.nl"]
    assert dropped == 2


def test_run_turn0_intake_attaches_routing(ctx: ToolContext,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_intake(monkeypatch, {"hard_cues": (), "soft_cues": (),
                                "recommended_meta_args": {}, "scene_context": BARE,
                                "typology": ({"label": "offshore_stilt_house"},)},
                  (_line(TEXTURE[0], 0.9), _line(TEXTURE[1], 0.9)))
    media = MediaInfo("image", str(ctx.query_image), 400, 300)
    result = intake_mod.run_turn0_intake(media, ctx.board, ctx)
    assert result["ocr_empty"] is True
    assert result["cues"]["scene_context"] == BARE
    routing = result["routing"]
    assert routing["bare_facade_gate"] is True
    assert routing["typology_labels"] == ["offshore_stilt_house"]
    assert "building=stilt_house" in routing["overpass_tags"]


def test_bare_facade_initial_text_carries_wall_tool_directive(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_intake(monkeypatch, {"hard_cues": (), "soft_cues": (),
                                "recommended_meta_args": {}, "scene_context": BARE,
                                "typology": ()}, (_line("Main St", 0.9),))
    media = MediaInfo("image", str(ctx.query_image), 400, 300)
    intake = intake_mod.run_turn0_intake(media, ctx.board, ctx)
    text = prompt.initial_text(None, {"kind": "image"}, intake)
    assert "bare facade gate ACTIVE" in text
    for tool in ("dish_analyze", "wall_shadow", "facade_sun"):
        assert tool in text


def test_rare_typology_initial_text_carries_tags_and_queries(
        ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_intake(monkeypatch, {"hard_cues": (), "soft_cues": (),
                                "recommended_meta_args": {},
                                "scene_context": {"context": "road_street"},
                                "typology": ({"label": "uk_guided_busway"},)},
                  (_line("Main St", 0.9),))
    media = MediaInfo("image", str(ctx.query_image), 400, 300)
    intake = intake_mod.run_turn0_intake(media, ctx.board, ctx)
    text = prompt.initial_text(None, {"kind": "image"}, intake)
    assert "highway=bus_guideway" in text
    assert "guided busway UK" in text
    assert "Turn-0 ROUTING overpass tags" in text


def _patch_solver(monkeypatch: pytest.MonkeyPatch, photo: Path, cues: dict[str, object],
                  seen: list[object]) -> None:
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: {
        "media": str(photo), "image": str(photo), "raw_image": str(photo),
        "prior_crops": [],
        "is_video": False, "video": None, "audio": None, "ocr": None, "pins": [],
    })
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: ([
        {"lat": 51.51, "lon": -0.12, "probability": 0.8, "count": 3},
    ], []))
    monkeypatch.setattr(solver, "_cue_stage", lambda *a, **k: cues)
    monkeypatch.setattr(solver.overpass, "fetch_candidates",
                        lambda _bbox, tags, _limit, **_k: (seen.append(tags) or []))


def test_solve_media_auto_feeds_typology_overpass_tags(photo: Path, tmp_path: Path,
                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    _patch_solver(monkeypatch, photo, {"hard": [], "soft": [], "eliminated": [],
                                       "scene_context": {"context": "open_water"},
                                       "typology": [{"label": "volcanic_caldera_lake"}]}, seen)
    solver.solve_media(photo, tmp_path / "case", run_ocr=False,
                       run_sweep=False, auto_mask=False)
    assert seen == [[("natural", "volcano"), ("natural", "water")]]


def test_solve_media_keeps_explicit_overpass_cues(photo: Path, tmp_path: Path,
                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[object] = []
    _patch_solver(monkeypatch, photo, {"hard": [], "soft": [], "eliminated": [],
                                       "scene_context": {"context": "open_water"},
                                       "typology": [{"label": "volcanic_caldera_lake"}]}, seen)
    solver.solve_media(photo, tmp_path / "case", run_ocr=False,
                       run_sweep=False, auto_mask=False,
                       overpass_cues=[("highway", "bus_guideway")])
    assert seen == [[("highway", "bus_guideway")]]


def test_filter_turn0_ocr_rows_moves_duplicate_movable_rows() -> None:
    rows = [
        {"text": "GROOTHANDEL", "confidence": 0.9, "box": [0, 0, 10, 10]},
        {"text": "GROOTHANDEL", "confidence": 0.85, "box": [1, 1, 11, 11]},
        {"text": "Main Street", "confidence": 0.95, "box": [2, 2, 12, 12]},
    ]
    kept, moved, dropped = intake_mod._turn0_routing.filter_turn0_ocr_rows(rows)
    assert [r["text"] for r in kept] == ["Main Street"]
    assert len(moved) == 2
    assert dropped == 0
