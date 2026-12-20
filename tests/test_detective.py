"""Offline tests for the detective loop: chain, tools, proof gate and CLI."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _detective_llm as llm_mod
from geo_rails import _detective_llm_io as llm_io
from geo_rails import _detective_tools as tools_mod
from geo_rails import _detective_tools_geo as geotools
from geo_rails import _detective_tools_lookup as lookup
from geo_rails import _detective_tools_visual as visual
from geo_rails import cli, detective, satellite
from geo_rails._detective_gate import enforce_proof_gate
from geo_rails._detective_llm import (
    LlmError,
    LlmSession,
    LlmSettings,
    _provider_from,
    extract_json,
    image_data_url,
    load_roles,
    resolve_chain,
)
from geo_rails._detective_media import prepare_media
from geo_rails._detective_tools import ToolContext, ToolResult, dispatch
from geo_rails.board import Board


def roles_doc() -> dict:
    return {
        "providers": {
            "freellmapi": {
                "base_url": "http://127.0.0.1:3001/v1/chat/completions",
                "env_keys": [], "key_files": [], "headers": {},
                "models": {"gemini-3.8-flash": [0, 0], "glm-5.3-flash": [0, 0]},
            },
            "openrouter": {
                "base_url": "https://openrouter.ai/api/v1/chat/completions",
                "env_keys": ["OPENROUTER_API_KEY"], "key_files": [],
                "headers": {}, "models": {"z-ai/glm-5.3-flash": [1.0, 2.0]},
            },
        },
        "roles": {"vision": ["openrouter/z-ai/glm-5.3-flash"],
                  "other": ["freellmapi/gemini-3.8-flash"]},
    }


@pytest.fixture()
def settings(tmp_path: Path) -> LlmSettings:
    path = tmp_path / "roles.json"
    path.write_text(json.dumps(roles_doc()), encoding="utf-8")
    return load_roles(path)


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (1200, 800), (40, 90, 140)).save(path, quality=90)
    return path


@pytest.fixture()
def ctx(tmp_path: Path, photo: Path) -> ToolContext:
    board = Board(tmp_path / "board.json")
    return ToolContext(photo, tmp_path, board, timeout=1.0, image_size=(1200, 800))


def reply(content: str, usage: dict | None = None) -> dict:
    doc = {"choices": [{"message": {"content": content}}]}
    if usage:
        doc["usage"] = usage
    return doc


def action(name: str, **args: object) -> str:
    return json.dumps({"thought": "t", "action": name, "args": args})


def test_chain_free_first_and_dedupe(settings: LlmSettings) -> None:
    chain = resolve_chain(settings, "vision", True)
    assert chain[0] == "freellmapi/gemini-3.8-flash"
    assert chain[:2] == ["freellmapi/gemini-3.8-flash", "freellmapi/glm-5.3-flash"]
    assert "openrouter/z-ai/glm-5.3-flash" in chain
    assert len(chain) == len(set(chain))
    assert resolve_chain(settings, "vision", False)[0] == "openrouter/z-ai/glm-5.3-flash"


def test_unknown_role_is_loud(settings: LlmSettings) -> None:
    with pytest.raises(ValueError, match="unknown model role"):
        resolve_chain(settings, "nope", True)


def test_provider_rejects_bad_rate() -> None:
    with pytest.raises(ValueError, match="rate"):
        _provider_from("x", {"base_url": "https://x", "models": {"m": [1]}})


def test_model_falls_back_on_error(settings: LlmSettings) -> None:
    calls = []
    def fake(messages, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise RuntimeError("429")
        return action("finish", proposed_tier="ABSTAIN")
    session = LlmSession(settings, "vision", True, llm_fn=fake)
    doc = session.ask_json([{"role": "user", "content": "go"}])
    assert doc["action"] == "finish"
    assert session.model_used == "freellmapi/glm-5.3-flash"
    assert session.errors and "429" in session.errors[0]


def test_json_fence_and_repair(settings: LlmSettings) -> None:
    assert extract_json('```json\n{"action":"x","args":{}}\n```')["action"] == "x"
    replies = iter(["not json", '{"action":"finish","args":{"proposed_tier":"RING"}}'])
    session = LlmSession(settings, "vision", True, llm_fn=lambda _m, **_: next(replies))
    doc = session.ask_json([{"role": "user", "content": "go"}])
    assert doc["action"] == "finish"
    assert session.turns == 2


def test_cost_accumulates(settings: LlmSettings) -> None:
    session = LlmSession(settings, "vision", False,
                         llm_fn=lambda _m, **_: reply(
                             action("finish", proposed_tier="ABSTAIN"),
                             {"prompt_tokens": 1_000_000, "completion_tokens": 500_000}))
    session.ask_json([{"role": "user", "content": "go"}])
    assert session.model_used == "openrouter/z-ai/glm-5.3-flash"
    assert session.est_cost_usd == pytest.approx(2.0)
    assert session.prompt_tokens == 1_000_000


def test_all_models_fail_is_loud(settings: LlmSettings) -> None:
    def fake(messages, timeout):
        raise RuntimeError("down")
    session = LlmSession(settings, "vision", True, llm_fn=fake)
    with pytest.raises(LlmError, match="all models failed"):
        session.ask_json([{"role": "user", "content": "go"}])


def test_image_resize(photo: Path) -> None:
    url = image_data_url(photo, max_side=256)
    raw = base64.b64decode(url.split(",", 1)[1])
    assert Image.open(io.BytesIO(raw)).size[0] <= 256


def test_crop_tool_creates_artifact(ctx: ToolContext) -> None:
    result = dispatch("crop", {"box": [0.1, 0.1, 0.4, 0.5], "label": "Sign!"}, ctx)
    assert result.ok and result.artifacts
    path = Path(result.artifacts[0])
    assert path.is_file() and path.parent.name == "crops"
    assert Image.open(path).size[0] > 0


def test_crop_bad_box_is_structured_error(ctx: ToolContext) -> None:
    result = dispatch("crop", {"box": [0.4, 0.1, 0.2, 0.5], "label": "x"}, ctx)
    assert not result.ok and "ordered" in (result.error or "")


def test_exclude_updates_board(ctx: ToolContext) -> None:
    ctx.board.add_candidate("h01", "dead", 51.0, -0.1, probability_share=1.0)
    result = dispatch("exclude", {"candidate_id": "h01", "reason": "wrong roof",
                                  "artifact": "a.png", "covers": "roof"}, ctx)
    assert result.ok
    reloaded = Board(ctx.board.path)
    assert reloaded.candidates["h01"].status == "excluded"
    assert reloaded.candidates["h01"].excluded_reason == "wrong roof"


def test_nominatim_mocked_http(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        status_code = 200
        def json(self):
            return [{"lat": "51.5202", "lon": "-0.0716",
                     "display_name": "Princelet Street, London", "country_code": "gb"}]
    monkeypatch.setattr(lookup.requests, "get", lambda *_a, **_k: FakeResponse())
    result = dispatch("nominatim", {"query": "Princelet Street", "countrycodes": "gb"}, ctx)
    assert result.ok and result.payload["candidates"]
    cid = result.payload["candidates"][0]["candidate_id"]
    assert cid in ctx.board.candidates


def test_nominatim_malformed_http(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeResponse:
        status_code = 200
        def json(self):
            return {"not": "a list"}
    monkeypatch.setattr(lookup.requests, "get", lambda *_a, **_k: FakeResponse())
    result = dispatch("nominatim", {"query": "x"}, ctx)
    assert not result.ok and "non-list" in (result.error or "")


def test_street_contact_sheet(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    ctx.board.add_candidate("h01", "target", 51.52, -0.071, probability_share=1.0)
    views = []
    for index in range(2):
        path = ctx.out_dir / f"view{index}.png"
        Image.new("RGB", (300, 200), (index * 40, 90, 20)).save(path)
        views.append({"source": "gsv", "path": str(path), "lat": 51.52,
                      "lon": -0.071, "heading": float(index * 90), "status": "ok"})
    monkeypatch.setattr(visual.street_api, "fetch_street_views",
                        lambda *_a, **_k: views)
    result = dispatch("street", {"lat": 51.52, "lon": -0.071,
                                 "candidate_id": "h01"}, ctx)
    assert result.ok and result.artifacts
    assert Path(result.artifacts[0]).is_file()


def test_match_needs_registered_coordinates_to_influence_pin(ctx, monkeypatch):
    ctx.board.add_candidate("h01", "target", 51.52, -0.001, 1.0)
    path = ctx.out_dir / "reference.png"
    Image.new("RGB", (80, 60), (45, 30, 85)).save(path)
    monkeypatch.setattr(visual.match, "rank_candidates", lambda *a, **kw: [
        {"path": str(path), "decision": "LOCK", "inliers": 120, "dinov2_sim": .8}])
    args = dict(query_image="query", candidate_images=[str(path)], candidate_id="h01", auto_mask=False)
    view = dict(status="ok", path=str(path), lat=51.52)
    visual._register_locations(ctx, [view])
    first = dispatch("match", args, ctx)
    assert first.ok and "Unlocated" in first.payload["next_hint"]
    assert ctx.board.candidates["h01"].inliers == 0
    visual._register_locations(ctx, [dict(view, lon=0.0)])
    second = dispatch("match", args, ctx)
    assert second.ok and second.payload["view_lon"] == 0.0
    assert ctx.board.candidates["h01"].lon == 0.0
    assert ctx.board.candidates["h01"].inliers == 120


def _fake_dispatch(action_name: str, raw: dict, ctx: ToolContext) -> ToolResult:
    if action_name == "crop":
        return ToolResult("crop", True, {"image": "c"}, (str(ctx.query_image),))
    if action_name == "ocr":
        return ToolResult("ocr", True, {"lines": [{"text": "Princelet Street", "confidence": 0.99}]})
    if action_name == "nominatim":
        ctx.board.add_candidate("h01", "Princelet Street", 51.52, -0.071, 1.0)
        return ToolResult("nominatim", True, {"candidates": [
            {"candidate_id": "h01", "lat": 51.52, "lon": -0.071, "display_name": "Princelet Street, London"}], "count": 1})
    if action_name == "street":
        ctx.board.record_evidence("h01", "street_views", 4.0, "sheet.png", "views")
        return ToolResult("street", True, {"candidate_id": "h01", "count": 4},
                          (str(ctx.query_image),))
    if action_name == "match":
        ctx.board.record_evidence("h01", "match_inliers", 45.0, str(ctx.query_image), "LOCK")
        return ToolResult("match", True, {"candidate_id": "h01", "decision": "LOCK",
                                          "view_lat": 51.52, "view_lon": -0.071,
                                          "inliers": 45, "score": 0.9},
                          (str(ctx.query_image),))
    if action_name == "finish":
        return ToolResult("finish", True, {"candidate_id": raw.get("candidate_id"),
                                           "proposed_tier": raw.get("proposed_tier"),
                                           "summary": raw.get("summary", "")})
    return ToolResult(action_name, False, {}, error="unexpected")


def test_end_to_end_confirmed(tmp_path: Path, photo: Path, settings: LlmSettings,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    steps = iter([action("crop", box=[0.1, 0.1, 0.3, 0.3], label="sign"),
                  action("ocr", image="query"),
                  action("nominatim", query="Princelet Street"),
                  action("street", lat=51.52, lon=-0.071, candidate_id="h01"),
                  action("match", query_image="query", candidate_images=["a"],
                         candidate_id="h01"),
                  action("finish", candidate_id="h01", proposed_tier="CONFIRMED",
                         summary="locked")])
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    out = tmp_path / "run"
    payload = detective.investigate(str(photo), str(out), llm_fn=lambda _m, **_: next(steps),
                                    settings=settings, max_steps=6)
    assert payload["tier"] == "CONFIRMED"
    assert payload["final"]["candidate_id"] == "h01"
    assert payload["steps"] == 6
    for name in ("investigate.json", "board.json", "proof.png"):
        assert (out / name).is_file()


def test_hallucinated_confirm_is_blocked(tmp_path: Path, photo: Path,
                                         settings: LlmSettings,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    def fake(m, timeout):
        return action("finish", candidate_id=None,
                      proposed_tier="CONFIRMED", summary="trust me")
    payload = detective.investigate(str(photo), str(tmp_path / "run"), llm_fn=fake,
                                    settings=settings, max_steps=3)
    assert payload["tier"] == "ABSTAIN"
    assert payload["tier"] != "CONFIRMED"
    assert payload["downgraded"] is True


def test_budget_exhaustion_never_confirms(tmp_path: Path, photo: Path,
                                          settings: LlmSettings,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    def fake(m, timeout):
        return action("crop", box=[0.1, 0.1, 0.3, 0.3], label="sign")
    payload = detective.investigate(str(photo), str(tmp_path / "run"), llm_fn=fake,
                                    settings=settings, max_steps=2)
    assert payload["tier"] in {"ABSTAIN", "RING"}
    assert payload["tier"] != "CONFIRMED"


def test_gate_rejects_excluded_candidate(tmp_path: Path, photo: Path) -> None:
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "x", 1.0, 2.0, 1.0)
    board.exclude_candidate("h01", "wrong", "a.png", "roof")
    gate = enforce_proof_gate(board, [], "h01", "CONFIRMED")
    assert gate["tier"] == "ABSTAIN"


def test_media_rejects_bad_image(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="not a readable image"):
        prepare_media(bad, tmp_path / "out")


def test_sat_scan_uses_satresult_path(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = ctx.out_dir / "sat" / "sat_z17.png"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"png")
    shot = satellite.SatResult(51.5, -0.1, 17, 17, str(artifact), "", 256, 256, 5.0, 0.1, False)
    monkeypatch.setattr(satellite, "stitch_satellite", lambda *_a, **_k: shot)
    result = dispatch("sat_scan", {"lat": 51.5, "lon": -0.1, "prompts": []}, ctx)
    assert result.ok and result.artifacts == (str(artifact),) and result.payload["artifact_image"] == str(artifact)

def test_match_resolves_bare_street_name(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    street = ctx.out_dir / "street"
    street.mkdir()
    image = street / "ggpht_0.jpg"
    Image.new("RGB", (40, 30), (10, 20, 30)).save(image)
    seen: list[list[str]] = []
    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        seen.append(list(images))
        return [{"path": images[0], "decision": "LOCK", "inliers": 30}]
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    result = dispatch("match", {"candidate_images": ["ggpht_0.jpg"], "candidate_id": "h01"}, ctx)
    assert result.ok and seen == [[str(image)]]

def test_match_rejects_street_query_and_self_candidate(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    street = ctx.out_dir / "street"
    street.mkdir()
    fetched = street / "ggpht_0.jpg"
    Image.new("RGB", (40, 30), (10, 20, 30)).save(fetched)
    calls: list[list[str]] = []

    def fake_rank(_query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        calls.append(images)
        return [{"path": images[0], "decision": "CONFIRMED", "inliers": 99}]

    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    street_case = dispatch("match", {
        "query_image": str(fetched),
        "candidate_images": [str(ctx.query_image)],
        "candidate_id": "h01",
    }, ctx)
    assert not street_case.ok
    assert street_case.payload["error"] == visual.SELF_MATCH_ERROR
    assert "decision" not in street_case.payload

    crops = ctx.out_dir / "crops"
    crops.mkdir()
    crop = crops / "crop.png"
    Image.new("RGB", (40, 30), (30, 20, 10)).save(crop)
    self_case = dispatch("match", {
        "query_image": str(crop),
        "candidate_images": [str(crop)],
        "candidate_id": "h01",
    }, ctx)
    assert not self_case.ok
    assert self_case.payload["error"] == visual.SELF_MATCH_ERROR
    assert "decision" not in self_case.payload
    assert calls == []


def test_match_separates_query_and_reference_derivatives(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from geo_rails import rectify

    def fake_rectify(src: Path, dst: Path) -> dict:
        with Image.open(src) as image:
            image.resize((200, 150)).save(dst)
        return {"rectified": True, "path": str(dst)}

    def crop(image: Path, label: str) -> Path:
        result = dispatch("crop", {"image": str(image), "box": [0, 0, .6, .6],
                                   "label": label}, ctx)
        assert result.ok
        return Path(result.payload["image"])

    calls = []

    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        calls.append(images)
        return [{"path": images[0], "decision": "LOCK", "inliers": 99}]

    monkeypatch.setattr(rectify, "rectify_facade", fake_rectify)
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    original = ctx.query_image
    first = crop(original, "first")
    second = crop(first, "second")
    masked = ctx.out_dir / "masked_query.png"
    Image.new("RGB", (80, 60), (0, 30, 40)).save(masked)
    rectified = Path(dispatch("rectify_crop", {"image": str(first)}, ctx).payload["path"])
    ref = ctx.out_dir / "street.jpg"
    Image.new("RGB", (200, 100), (50, 10, 30)).save(ref)
    ref_crop = crop(Path(dispatch("rectify_crop", {"image": str(ref)}, ctx).payload["path"]), "ref")

    def compare(query: Path, candidate: Path) -> ToolResult:
        return dispatch("match", {"query_image": str(query), "candidate_images": [str(candidate)],
                                  "candidate_id": "h01", "auto_mask": False}, ctx)

    for query, candidate in ((original, first), (first, original), (first, second),
                             (original, masked), (original, crop(masked, "mask")),
                             (original, rectified), (ref_crop, ref)):
        result = compare(query, candidate)
        assert not result.ok and result.payload["error"] == visual.SELF_MATCH_ERROR
    assert not calls
    assert compare(first, ref_crop).ok
    copied = ctx.out_dir / "renamed.jpg"
    copied.write_bytes(original.read_bytes())
    duplicate = compare(first, copied)
    assert not duplicate.ok and duplicate.payload["same_image_match"]
    assert duplicate.payload["same_image_reason"] == "exact_sha256"
    for action in ("crop", "rectify_crop"):
        transformed = dispatch(action, {"image": str(copied), "box": [0, 0, .6, .6]}, ctx)
        assert not transformed.ok and "duplicate the query" in str(transformed.error)


def test_failed_model_skipped_on_next_turn(settings: LlmSettings,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    def fake_chat(_settings, model_id, _messages, _timeout):
        calls.append(model_id)
        if model_id.startswith("freellmapi/"):
            raise llm_mod.LlmError("timeout")
        return reply(action("finish", proposed_tier="ABSTAIN"))
    monkeypatch.setattr(llm_mod, "http_chat", fake_chat)
    session = LlmSession(settings, "vision", True)
    messages = [{"role": "user", "content": "go"}]
    session.ask_json(messages)
    assert calls == ["freellmapi/gemini-3.8-flash", "freellmapi/glm-5.3-flash",
                     "openrouter/z-ai/glm-5.3-flash"]
    session.ask_json(messages)
    assert calls[3:] == ["openrouter/z-ai/glm-5.3-flash"]

def test_dispatch_guards_unexpected_exception(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_raw: dict, _ctx: ToolContext) -> ToolResult:
        raise KeyError("unexpected")
    monkeypatch.setitem(tools_mod._SIMPLE, "crop", boom)
    result = dispatch("crop", {}, ctx)
    assert not result.ok and "KeyError" in (result.error or "")


def test_cli_parses_investigate(tmp_path: Path) -> None:
    args = cli.build_parser().parse_args(
        ["investigate", "shot.jpg", "--out-dir", str(tmp_path),
         "--max-steps", "3", "--model-role", "vision", "--no-free-first"])
    assert args.media == "shot.jpg"
    assert args.max_steps == 3
    assert args.func is not None


class _FakeResponse:
    def __init__(self, status: int, text: str, doc: dict | None = None) -> None:
        self.status_code = status
        self.text = text
        self._doc = doc or {}

    def json(self) -> dict:
        return self._doc


def test_glm_payload_reasoning_and_400_retry(settings: LlmSettings,
                                             monkeypatch: pytest.MonkeyPatch) -> None:
    bodies: list[dict] = []

    def fake_post(_url, *, json=None, headers=None, timeout=0):
        bodies.append(json)
        if len(bodies) == 1:
            return _FakeResponse(400, "reasoning is not supported by this model")
        return _FakeResponse(200, "", reply(action("finish", proposed_tier="ABSTAIN")))

    monkeypatch.setattr(llm_io.requests, "post", fake_post)
    doc = llm_io.http_chat(settings, "openrouter/z-ai/glm-5.3-flash",
                           [{"role": "user", "content": "go"}], 30.0)
    assert doc["choices"]
    assert bodies[0]["reasoning"] == {"max_tokens": 320}
    assert "reasoning" not in bodies[1]
    assert len(bodies) == 2


def test_glm_400_without_reasoning_error_is_loud(settings: LlmSettings,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_io.requests, "post",
                        lambda *_a, **_k: _FakeResponse(400, "bad model id"))
    with pytest.raises(LlmError, match="HTTP 400"):
        llm_io.http_chat(settings, "openrouter/z-ai/glm-5.3-flash", [], 30.0)


def test_freellmapi_timeout_capped(settings: LlmSettings,
                                  monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float] = []

    def fake_post(_url, *, json=None, headers=None, timeout=0):
        seen.append(timeout)
        return _FakeResponse(200, "", reply(action("finish", proposed_tier="ABSTAIN")))

    monkeypatch.setattr(llm_io.requests, "post", fake_post)
    llm_io.http_chat(settings, "freellmapi/glm-5.3-flash", [], 60.0)
    assert seen == [10.0]
    assert llm_io.effective_timeout("freellmapi/glm-5.3-flash", 120.0) == 10.0
    assert llm_io.effective_timeout("openrouter/z-ai/glm-5.3-flash", 60.0) == 60.0


def test_crop_auto_normalizes_pixel_and_1000_coords(tmp_path: Path) -> None:
    image = tmp_path / "small.png"
    Image.new("RGB", (100, 100), (20, 40, 60)).save(image)
    ctx = ToolContext(image, tmp_path, Board(tmp_path / "board.json"), timeout=1.0,
                      image_size=(100, 100))
    pixel = dispatch("crop", {"box": [10, 20, 50, 60], "label": "a"}, ctx)
    assert pixel.ok
    assert pixel.payload["box"] == pytest.approx([0.1, 0.2, 0.5, 0.6])
    thousand = dispatch("crop", {"box": [100, 200, 500, 600], "label": "b"}, ctx)
    assert thousand.ok
    assert thousand.payload["box"] == pytest.approx([0.1, 0.2, 0.5, 0.6])


def test_crop_out_of_range_box_is_structured_error(ctx: ToolContext) -> None:
    result = dispatch("crop", {"box": [10, 20, 2000, 3000], "label": "bad"}, ctx)
    assert not result.ok and "out of range" in (result.error or "")


def test_street_dedupes_within_25m(ctx: ToolContext,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    views = []
    for index in range(2):
        path = ctx.out_dir / f"cached{index}.png"
        Image.new("RGB", (40, 30), (index * 40, 90, 20)).save(path)
        views.append({"source": "gsv", "path": str(path), "lat": 51.52,
                      "lon": -0.071, "heading": 0.0, "status": "ok"})
    calls: list[tuple[float, float]] = []

    def fake_fetch(lat, lon, *_a, **_k):
        calls.append((lat, lon))
        return views

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    first = dispatch("street", {"lat": 51.52, "lon": -0.071}, ctx)
    assert first.ok and first.payload["next_hint"] and len(first.payload["view_paths"]) == 2
    second = dispatch("street", {"lat": 51.52001, "lon": -0.071}, ctx)
    assert second.ok and second.payload["reused_cache"] is True
    assert second.payload["view_paths"] == first.payload["view_paths"]
    assert second.payload["next_hint"]
    assert calls == [(51.52, -0.071)]


def test_sat_scan_caps_grid_at_25_cells(ctx: ToolContext,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    artifact = ctx.out_dir / "sat" / "sat_z15.png"
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"png")
    shot = satellite.SatResult(51.5, -0.1, 15, 15, str(artifact), "", 256, 256, 0.0, 0.0, False)
    stitched: list[int] = []

    def fake_stitch(_lat, _lon, _out, *, zoom, **_kwargs):
        stitched.append(zoom)
        return shot

    monkeypatch.setattr(geotools.satellite, "stitch_satellite", fake_stitch)
    scans: list[tuple[int, int]] = []

    def fake_scan(bbox, *, zoom, max_cells, **_kwargs):
        grid = geotools.sat_scan.cell_specs(
            geotools.sat_scan.BBox.parse(bbox), zoom, max_cells=100_000)
        assert len(grid) <= 25
        scans.append((zoom, max_cells))
        return []

    monkeypatch.setattr(geotools.sat_scan, "scan_bbox", fake_scan)
    result = dispatch("sat_scan", {
        "lat": 51.5, "lon": -0.1, "radius_m": 1500, "zoom": 17,
        "prompts": ["tower"],
    }, ctx)
    assert result.ok
    assert result.payload["effective_zoom"] == 15
    assert scans == [(15, 25)]
    assert stitched == [15]


def test_cooldown_persists_and_is_skipped(settings: LlmSettings,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    llm_io.record_failure("freellmapi/gemini-3.8-flash")
    assert llm_io.cooldown_path().is_file()
    assert llm_io.cooled_down("freellmapi/gemini-3.8-flash")
    called: list[str] = []

    def fake_chat(_settings, model_id, _messages, _timeout):
        called.append(model_id)
        return reply(action("finish", proposed_tier="ABSTAIN"))

    monkeypatch.setattr(llm_mod, "http_chat", fake_chat)
    session = LlmSession(settings, "vision", True)
    session.ask_json([{"role": "user", "content": "go"}])
    assert called
    assert "freellmapi/gemini-3.8-flash" not in called


def test_all_cooled_free_models_are_tried_anyway(settings: LlmSettings,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    for model_id in ("freellmapi/gemini-3.8-flash", "freellmapi/glm-5.3-flash"):
        llm_io.record_failure(model_id)
    called: list[str] = []

    def fake_chat(_settings, model_id, _messages, _timeout):
        called.append(model_id)
        return reply(action("finish", proposed_tier="ABSTAIN"))

    monkeypatch.setattr(llm_mod, "http_chat", fake_chat)
    session = LlmSession(settings, "other", True)
    session.ask_json([{"role": "user", "content": "go"}])
    assert called[0] == "freellmapi/gemini-3.8-flash"


def test_429_records_cooldown(settings: LlmSettings,
                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm_io.requests, "post",
                        lambda *_a, **_k: _FakeResponse(429, "rate limited"))
    with pytest.raises(LlmError):
        llm_io.http_chat(settings, "freellmapi/glm-5.3-flash", [], 30.0)
    assert llm_io.cooled_down("freellmapi/glm-5.3-flash")


def test_batch_actions_run_concurrently(tmp_path: Path, photo: Path,
                                        settings: LlmSettings,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time as clock

    active = {"now": 0, "peak": 0}
    guard = threading.Lock()

    def fake(name: str, raw: dict, ctx: ToolContext) -> ToolResult:
        with guard:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        clock.sleep(0.15)
        with guard:
            active["now"] -= 1
        return ToolResult(name, True, {"action": name}, (str(ctx.query_image),))

    monkeypatch.setattr(detective, "dispatch", fake)
    batch = json.dumps({"thought": "independent lookups", "actions": [
        {"action": "crop", "args": {"box": [0.1, 0.1, 0.3, 0.3], "label": "tower"}},
        {"action": "nominatim", "args": {"query": "Vilnius TV Tower"}},
        {"action": "plonk", "args": {"image": "query"}},
    ]})
    turns = iter([batch, action("finish", proposed_tier="ABSTAIN")])
    payload = detective.investigate(
        str(photo), str(tmp_path / "batch"), llm_fn=lambda _m, **_: next(turns),
        settings=settings, max_steps=4,
    )
    assert payload["steps"] == 4
    assert [entry["action"] for entry in payload["trace"]] == [
        "crop", "nominatim", "plonk", "finish",
    ]
    assert active["peak"] == 3


def test_batch_rejects_finish_and_oversize(tmp_path: Path, photo: Path,
                                           settings: LlmSettings,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    bad = json.dumps({"actions": [
        {"action": "finish", "args": {"proposed_tier": "ABSTAIN"}},
        {"action": "crop", "args": {"box": [0.1, 0.1, 0.3, 0.3]}},
    ]})
    payload = detective.investigate(
        str(photo), str(tmp_path / "bad"), llm_fn=lambda _m, **_: bad,
        settings=settings, max_steps=2,
    )
    assert "finish cannot be batched" in payload["error"]
    with pytest.raises(ValueError, match="too many actions"):
        detective.parse_actions({"actions": [{"action": "crop", "args": {}}] * 4})


def test_batch_allows_terminal_finish(tmp_path: Path, photo: Path,
                                      settings: LlmSettings,
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    batch = json.dumps({"actions": [
        {"action": "add_hypothesis", "args": {"lat": 51.5, "lon": -0.1, "label": "pin", "evidence": "sign"}},
        {"action": "finish", "args": {"candidate_id": "h01", "proposed_tier": "RING", "summary": "done"}},
    ]})
    payload = detective.investigate(
        str(photo), str(tmp_path / "term_finish"), llm_fn=lambda _m, **_: batch,
        settings=settings, max_steps=4,
    )
    assert "error" not in payload
    assert [entry["action"] for entry in payload["trace"]] == ["add_hypothesis", "finish"]
    assert payload["proposed_tier"] == "RING"
    solo = detective.parse_actions({"actions": [{"action": "finish", "args": {"proposed_tier": "ABSTAIN"}}]})
    assert [a.action for a in solo] == ["finish"]


def test_batched_turns_never_exceed_max_steps(tmp_path: Path, photo: Path,
                                              settings: LlmSettings,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    batch = json.dumps({"actions": [
        {"action": "crop", "args": {"box": [0.1, 0.1, 0.3, 0.3]}},
        {"action": "nominatim", "args": {"query": "x"}},
        {"action": "crop", "args": {"box": [0.2, 0.2, 0.4, 0.4]}},
    ]})
    payload = detective.investigate(
        str(photo), str(tmp_path / "over"), llm_fn=lambda _m, **_: batch,
        settings=settings, max_steps=4,
    )
    assert payload["steps"] == 4
    assert len(payload["trace"]) == 4
    assert "error" not in payload


def test_batch_larger_than_total_budget_truncates_cleanly(
    tmp_path: Path, photo: Path, settings: LlmSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    batch = json.dumps({"actions": [
        {"action": "crop", "args": {"box": [0.1, 0.1, 0.3, 0.3]}},
        {"action": "nominatim", "args": {"query": "x"}},
        {"action": "crop", "args": {"box": [0.2, 0.2, 0.4, 0.4]}},
    ]})
    payload = detective.investigate(
        str(photo), str(tmp_path / "cap"), llm_fn=lambda _m, **_: batch,
        settings=settings, max_steps=2,
    )
    assert payload["steps"] == 2
    assert [entry["action"] for entry in payload["trace"]] == ["crop", "crop"]
    assert payload["trace"][-1]["ok"] is False
    assert "reserved for finish" in payload["trace"][-1]["result"]["error"]
    assert payload["timeout_no_finish"] and payload["tier"] == "ABSTAIN"
    assert "error" not in payload


def test_proof_gate_rejects_nan_bool_and_zero_inlier_lock(tmp_path: Path) -> None:
    board = Board(tmp_path / "board.json")
    cid = "h01"
    board.add_candidate(cid, "Target", 51.5, -0.07, 1.0)
    landmarks = [{"x": 0.1, "y": 0.2, "lat": 51.5, "lon": -0.07}] * 4
    for bad_solved in [
        {"error_radius_m": float("nan"), "lat": 51.5, "lon": -0.07},
        {"error_radius_m": True, "lat": 51.5, "lon": -0.07},
        {"error_radius_m": 10.0, "lat": float("nan"), "lon": -0.07},
        {"error_radius_m": 10.0, "lat": None, "lon": None},
        {"error_radius_m": -5.0, "lat": 51.5, "lon": -0.07},
    ]:
        trace = [{"action": "pose", "ok": True, "args": {"landmarks": landmarks},
                  "result": {"solved": bad_solved}}]
        gate = enforce_proof_gate(board, trace, cid, "CONFIRMED")
        assert gate["tier"] != "CONFIRMED", bad_solved
    lock_zero = [{"action": "match", "ok": True, "args": {"candidate_id": cid},
                  "result": {"decision": "LOCK", "inliers": 0}}]
    assert enforce_proof_gate(board, lock_zero, cid, "CONFIRMED")["tier"] != "CONFIRMED"


def test_parallel_batch_sibling_crash_preserves_trace(
    tmp_path: Path, photo: Path, settings: LlmSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def flaky_dispatch(name: str, args: dict, ctx: ToolContext) -> ToolResult:
        if name == "nominatim":
            raise RuntimeError("boom")
        return ToolResult(name, True, {"ok": True})

    monkeypatch.setattr(detective, "dispatch", flaky_dispatch)
    batch = json.dumps({"actions": [
        {"action": "crop", "args": {"box": [0.1, 0.1, 0.3, 0.3]}},
        {"action": "nominatim", "args": {"query": "x"}},
    ]})
    turns = iter([batch, json.dumps({"action": "finish", "args": {"proposed_tier": "ABSTAIN"}})])
    payload = detective.investigate(
        str(photo), str(tmp_path / "crash"), llm_fn=lambda _m, **_: next(turns),
        settings=settings, max_steps=4,
    )
    assert "error" not in payload
    assert [(e["action"], e["ok"]) for e in payload["trace"][:2]] == [
        ("crop", True), ("nominatim", False),
    ]


def test_parse_action_json_string_args_and_schema_recovery(
    tmp_path: Path, photo: Path, settings: LlmSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parsed = detective.parse_action({"action": "crop", "args": '{"box": [0.1, 0.1, 0.3, 0.3]}'})
    assert parsed.args == {"box": [0.1, 0.1, 0.3, 0.3]}

    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    turns = iter([
        json.dumps({"action": "crop", "args": ["not-an-object"]}),
        action("crop", box=[0.1, 0.1, 0.3, 0.3]),
        action("finish", proposed_tier="RING"),
    ])
    payload = detective.investigate(
        str(photo), str(tmp_path / "recover"), llm_fn=lambda _m, **_: next(turns),
        settings=settings, max_steps=5,
    )
    assert "error" not in payload
    assert [e["action"] for e in payload["trace"]] == ["_schema_error", "crop", "finish"]


def test_loop_guard_dedupes_search_and_flags_thrash(
    tmp_path: Path, photo: Path, settings: LlmSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def count_dispatch(name: str, args: dict, ctx: ToolContext) -> ToolResult:
        calls.append(f"{name}:{args.get('query', '')}")
        return ToolResult(name, True, {"ok": True, "results": []})

    monkeypatch.setattr(detective, "dispatch", count_dispatch)
    turns = iter([
        action("web_search", query="foo"),
        action("web_search", query="foo"),
        action("web_search", query="bar"),
        action("web_search", query="baz"),
        action("finish", proposed_tier="ABSTAIN"),
    ])
    payload = detective.investigate(
        str(photo), str(tmp_path / "thrash"), llm_fn=lambda _m, **_: next(turns),
        settings=settings, max_steps=6,
    )
    assert calls == ["web_search:foo", "web_search:bar", "web_search:baz", "finish:"]
    assert payload["trace"][1]["ok"] is False
    assert "Duplicate web_search" in payload["trace"][1]["result"]["error"]


def test_action_budget_counts_each_tool_and_reserves_finish(tmp_path, photo, settings, monkeypatch):
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    seen = []

    def model(messages, **kwargs):
        seen.append(messages[-1]["content"][0]["text"])
        if len(seen) == 1:
            return json.dumps({"actions": [{"action": "crop"}, {"action": "ocr"}]})
        if len(seen) == 2:
            return json.dumps({"actions": [{"action": "nominatim"}, {"action": "crop"}]})
        assert "Active tools for this run (ONLY call these): finish." in messages[0]["content"]
        return action("finish", candidate_id="h01", proposed_tier="RING")

    payload = detective.investigate(
        str(photo), str(tmp_path / "reserve"), llm_fn=model, settings=settings, max_steps=4,
    )
    assert "4 actions left" in seen[0]
    assert '"budget_remaining": 2' in seen[1]
    assert '"budget_remaining": 1' in seen[2]
    assert [e["action"] for e in payload["trace"]] == ["crop", "ocr", "nominatim", "finish"]
    assert not payload["timeout_no_finish"]
    assert payload["model_proposal"]["candidate_id"] == "h01"


def test_invalid_finish_cannot_trigger_postprocessing(tmp_path, photo, settings, monkeypatch):
    def forbidden(*args):
        pytest.fail("unfinished answer must not trigger expensive postprocessing")

    monkeypatch.setattr(detective, "verify_unmatched_or_top_pin", forbidden)
    monkeypatch.setattr(detective, "g3_scores_for_board", forbidden)
    turns = iter([
        action("add_hypothesis", label="x", lat=51.5, lon=1.2, evidence="road"),
        action("finish", candidate_id="h01", proposed_tier="not-a-tier"),
    ])
    payload = detective.investigate(
        str(photo), str(tmp_path / "invalid"), llm_fn=lambda _m, **_: next(turns),
        settings=settings, max_steps=2, spot_snap=True,
    )
    assert not payload["trace"][-1]["ok"]
    assert payload["timeout_no_finish"] and payload["tier"] == "ABSTAIN"
    assert payload["model_proposal"] is None


def test_escalation_keeps_tools_batched_with_abstain(tmp_path, photo, settings, monkeypatch):
    monkeypatch.setattr(detective, "dispatch", _fake_dispatch)
    batch = json.dumps({"actions": [
        {"action": "crop", "args": {}},
        {"action": "finish", "args": {"proposed_tier": "ABSTAIN"}},
    ]})
    turns = iter([batch])
    payload = detective.investigate(
        str(photo), str(tmp_path / "batch_abstain"), llm_fn=lambda _m, **_: next(turns),
        settings=settings, max_steps=4, escalate_role="other", escalate_step=3,
    )
    assert [e["action"] for e in payload["trace"]] == ["crop", "finish"]
    assert not payload["timeout_no_finish"] and payload["tier"] == "ABSTAIN"
