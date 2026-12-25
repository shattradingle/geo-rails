"""Tests for v14 upgrades: Turn-0 Auto-Lens, 26-country meta, spot-snap, and role escalation."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from geo_rails import (
    _detective_intake as intake_mod,
)
from geo_rails import (
    _detective_llm as llm_mod,
)
from geo_rails import (
    _detective_prompt as prompt_mod,
)
from geo_rails import (
    _reverse_engines as rev_eng,
)
from geo_rails import (
    _spot_snap as snap_mod,
)
from geo_rails import (
    detective,
    meta,
)
from geo_rails._detective_gate import CONFIRMED, RING, enforce_proof_gate
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


def _blank_jpg(path: Path, *, query: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    color = (40, 60, 80) if query else (110, 120, 130)
    Image.new("RGB", (64, 64), color).save(path, format="JPEG")
    return path


def test_expanded_meta_covers_baltics_nordics_and_south_america() -> None:
    book = meta.load_meta()
    assert len(book.countries) == 42
    for country in ("Lithuania", "Latvia", "Estonia", "Finland", "Norway",
                    "Czechia", "Hungary", "Romania", "Austria", "Chile", "Argentina",
                    "Iceland", "Taiwan", "Mexico", "New Zealand", "Thailand"):
        assert country in book.countries
        assert 5 <= len(book.cities[country]) <= 8
    left = meta.filter_regions(["driving_side=left"], book)
    assert left.surviving == (
        "Australia", "Ireland", "Japan", "New Zealand", "South Africa", "Thailand", "United Kingdom",
    )


def test_register_broad_coverage_before_local_alternatives(tmp_path: Path) -> None:
    from geo_rails._detective_intake_consensus import register_consensus_priors

    board = Board(tmp_path / "board_reg.json")
    rows = [
        {"lat": 51.500, "lon": -0.100, "probability": 0.6},
        {"lat": 51.505, "lon": -0.102, "probability": 0.5},  # local alternative
        {"lat": 52.480, "lon": -1.890, "probability": 0.4},  # Birmingham
        {"lat": 53.480, "lon": -2.240, "probability": 0.3},  # Manchester
        {"lat": 55.950, "lon": -3.190, "probability": 0.2},
        {"lat": 57.150, "lon": -2.110, "probability": 0.1},
        {"lat": 50.820, "lon": -0.140, "probability": 0.05},  # 6th distinct candidate beyond top 5
    ]
    ids = register_consensus_priors(board, {"ok": True, "hotspots": rows}, {})
    assert len(ids) == 7
    assert board.candidates[ids[-1]].lat == 51.505
    assert round(board.candidates["p02"].lat, 2) == 52.48


def test_auto_reverse_triggers_only_on_weak_ocr_and_key(monkeypatch) -> None:
    monkeypatch.setenv("GEO_AUTO_REVERSE", "1")
    monkeypatch.setattr(intake_mod._reverse_serpapi, "load_api_key", lambda: "test-key")
    assert intake_mod._should_auto_reverse({"ok": True, "empty": True, "count": 0}) is True
    assert intake_mod._should_auto_reverse({"ok": True, "empty": False, "count": 1}) is True
    assert intake_mod._should_auto_reverse({"ok": True, "empty": False, "count": 3}) is False
    assert intake_mod._should_auto_reverse({"ok": False}) is True

    monkeypatch.setenv("GEO_AUTO_REVERSE", "0")
    assert intake_mod._should_auto_reverse({"ok": True, "empty": True, "count": 0}) is False

    monkeypatch.setenv("GEO_AUTO_REVERSE", "1")
    monkeypatch.setattr(intake_mod._reverse_serpapi, "load_api_key", lambda: None)
    assert intake_mod._should_auto_reverse({"ok": True, "empty": True, "count": 0}) is False


def test_intake_prompt_renders_meta_and_lens_hits() -> None:
    text = prompt_mod.initial_text(
        None, {"kind": "image"},
        intake={
            "ocr": {"ok": True, "lines": [], "overlay_lines": [], "empty": True},
            "ocr_empty": True,
            "meta": {
                "ok": True,
                "countries": [{"label": "Lithuania", "score": 0.71}],
                "cities": [{"label": "Vilnius, Lithuania", "score": 0.62}],
            },
            "reverse": {
                "ok": True,
                "tags": ["Gediminas Tower (Vilnius)"],
                "hits": [{"title": "Gediminas Castle Tower", "snippet": "Vilnius, Lithuania"}],
            },
        },
    )
    assert "Turn-0 StreetCLIP countries: Lithuania (0.71)" in text
    assert "Turn-0 StreetCLIP cities: Vilnius, Lithuania (0.62)" in text
    assert "Turn-0 Google Lens tags (untrusted):" in text
    assert "Gediminas Castle Tower" in text


def test_spot_snap_refines_ring_but_requires_corroboration(tmp_path: Path) -> None:
    query = _blank_jpg(tmp_path / "query.jpg", query=True)
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "near street", 51.5000, -0.1000)
    ctx = ToolContext(query, tmp_path, board)
    trace = [{"step": 0, "action": "nominatim", "ok": True, "args": {}, "result": {}}]

    def fake_fetch(lat, lon, out_dir, headings, radius_m, seq):
        p = _blank_jpg(out_dir / f"v_{seq}.jpg")
        return [{"status": "ok", "path": str(p), "lat": lat, "lon": lon,
                 "heading": 90.0, "panoid": f"pano_{seq}"}]

    def fake_rank(q, paths, timeout=20.0):
        # Pick the east probe (~110m away) with a real geometric LOCK.
        target = paths[-1]
        return [{"path": target, "inliers": 28, "dinov2_sim": 0.74,
                 "combined_score": 0.88, "decision": "LOCK"}]

    res = snap_mod.maybe_spot_snap(
        board, trace, ctx, "h01", RING, fetch_fn=fake_fetch, rank_fn=fake_rank,
    )
    assert res["ran"] is True
    assert res["snapped"] is True
    assert res["locked"] is True
    assert 50.0 <= res["shift_m"] <= 130.0
    gate = enforce_proof_gate(board, trace, "h01", CONFIRMED)
    assert gate["tier"] == "RING"
    assert "single_lineage_only" in gate["evidence_ledger"]["blockers"]


def test_spot_snap_rejects_far_warp_and_uninvestigated_prior(tmp_path: Path) -> None:
    query = _blank_jpg(tmp_path / "query.jpg", query=True)
    board = Board(tmp_path / "board.json")
    board.add_candidate("p01", "plonk prior", 51.5000, -0.1000)
    board.record_evidence("p01", "prior", 0.5, str(query), "turn0 plonk prior")
    ctx = ToolContext(query, tmp_path, board)
    res_prior = snap_mod.maybe_spot_snap(board, [], ctx, "p01", RING)
    assert res_prior["ran"] is False
    assert res_prior["reason"] == "uninvestigated_prior"

    board.add_candidate("h01", "investigated", 51.5000, -0.1000)
    def far_fetch(lat, lon, out_dir, headings, radius_m, seq):
        p = _blank_jpg(out_dir / f"far_{seq}.jpg")
        return [{"status": "ok", "path": str(p), "lat": 51.5100, "lon": -0.1000,
                 "heading": 0.0, "panoid": f"far_{seq}"}]

    def strong_rank(q, paths, timeout=20.0):
        return [{"path": paths[0], "inliers": 30, "dinov2_sim": 0.8,
                 "combined_score": 0.9, "decision": "LOCK"}]

    res_far = snap_mod.maybe_spot_snap(
        board, [], ctx, "h01", RING, fetch_fn=far_fetch, rank_fn=strong_rank,
    )
    assert res_far["snapped"] is False
    assert res_far["reason"] == "below_threshold"
    assert board.candidates["h01"].lat == 51.5000


def test_resolve_chain_preserves_explicit_role_order_and_switch_role(tmp_path: Path) -> None:
    prov = llm_mod.Provider("openrouter", "https://openrouter.ai/api/v1/chat/completions", (), (), {}, {
        "google/gemini-2.5-pro-preview": (1.25, 10.0),
        "z-ai/glm-5.3-flash": (0.15, 0.5),
    })
    settings = llm_mod.LlmSettings(
        {"openrouter": prov},
        {
            "vision": ("openrouter/z-ai/glm-5.3-flash",),
            "vision-high": (
                "openrouter/google/gemini-2.5-pro-preview",
                "openrouter/z-ai/glm-5.3-flash",
            ),
        },
        tmp_path / "roles.json",
    )
    high = llm_mod.resolve_chain(settings, "vision-high", free_first=False)
    assert high[0] == "openrouter/google/gemini-2.5-pro-preview"
    assert high[1] == "openrouter/z-ai/glm-5.3-flash"

    session = llm_mod.LlmSession(settings, "vision", free_first=True)
    session.switch_role("vision-high", free_first=False)
    assert session.chain()[0] == "openrouter/google/gemini-2.5-pro-preview"


def test_detective_hybrid_escalation_switches_role_at_step(tmp_path: Path) -> None:
    query = _blank_jpg(tmp_path / "q.jpg", query=True)
    prov = llm_mod.Provider("openrouter", "https://openrouter.ai/api/v1/chat/completions", (), (), {}, {
        "google/gemini-2.5-pro-preview": (1.25, 10.0),
        "z-ai/glm-5.3-flash": (0.15, 0.5),
    })
    settings = llm_mod.LlmSettings(
        {"openrouter": prov},
        {
            "vision": ("openrouter/z-ai/glm-5.3-flash",),
            "vision-high": ("openrouter/google/gemini-2.5-pro-preview",),
        },
        tmp_path / "roles.json",
    )
    calls = 0

    def fake_llm(messages, timeout=30.0):
        nonlocal calls
        calls += 1
        if calls < 3:
            return '{"thought":"add","action":"add_hypothesis","args":{"lat":51.5,"lon":-0.1,"label":"a","evidence":"e"}}'
        return '{"thought":"done","action":"finish","args":{"candidate_id":"h01","proposed_tier":"RING","summary":"done"}}'

    out = detective.investigate(
        str(query), str(tmp_path / "run"), max_steps=4, model_role="vision",
        free_first=False, llm_fn=fake_llm, settings=settings,
        auto_intake=False, spot_snap=False, escalate_role="vision-high", escalate_step=2,
    )
    assert out["escalated_role"] == "vision-high"
    assert out["model_used"] == "openrouter/google/gemini-2.5-pro-preview"


def test_spot_snap_rejects_high_inlier_abstain(tmp_path: Path) -> None:
    query = _blank_jpg(tmp_path / "query.jpg", query=True)
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "investigated", 51.5000, -0.1000)
    ctx = ToolContext(query, tmp_path, board)

    def near_fetch(lat, lon, out_dir, headings, radius_m, seq):
        p = _blank_jpg(out_dir / f"v_{seq}.jpg")
        return [{"status": "ok", "path": str(p), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": f"p_{seq}"}]

    def abstain_rank(q, paths, timeout=20.0):
        return [{"path": paths[0], "inliers": 34, "dinov2_sim": 0.10,
                 "combined_score": 0.25, "decision": "ABSTAIN"}]

    res = snap_mod.maybe_spot_snap(
        board, [], ctx, "h01", RING, fetch_fn=near_fetch, rank_fn=abstain_rank,
    )
    assert res["snapped"] is False
    assert res["reason"] == "below_threshold"


def test_intake_prompt_suppresses_visual_only_lens_lookalikes() -> None:
    text = prompt_mod.initial_text(
        None, {"kind": "image"},
        intake={
            "ocr": {"ok": True, "lines": [], "overlay_lines": [], "empty": True},
            "ocr_empty": True,
            "reverse": {
                "ok": True,
                "tags": [],
                "hits": [{"title": "Random Forest Trail", "snippet": "Scotland"}],
            },
        },
    )
    assert "Random Forest Trail" not in text
    assert "Google Lens" not in text


def test_reverse_cache_dedupes_turn0_query(tmp_path: Path, monkeypatch) -> None:
    from geo_rails import _detective_tools_lookup as lookup_mod

    query = _blank_jpg(tmp_path / "q.jpg", query=True)
    ctx = ToolContext(query, tmp_path, Board(tmp_path / "b.json"))
    calls = 0

    def fake_lens(path, timeout=20.0):
        nonlocal calls
        calls += 1
        return rev_eng.EngineResult(
            "serpapi_lens", "ok",
            (rev_eng.Hit("Riga Old Town", "https://example.com/riga", "[exact] Latvia"),),
            ("Riga (Capital of Latvia)",),
        )

    monkeypatch.setattr(intake_mod._reverse_serpapi, "serpapi_lens_reverse", fake_lens)
    res0 = intake_mod._reverse_worker(ctx)
    assert res0["ok"] is True
    assert calls == 1
    res1 = lookup_mod.run_reverse({"image": "query"}, ctx)
    assert res1.ok is True
    assert res1.payload["reused_cache"] is True
    assert calls == 1


def test_pick_key_does_not_rank_midrun_crop_prior_over_higher_prob_turn0_prior(tmp_path: Path) -> None:
    board = Board(tmp_path / "board.json")
    board.add_candidate("p01", "turn0 nyc", 40.713, -74.008, probability_share=0.6)
    board.record_evidence("p01", "prior", 0.6, "q.jpg", "turn0 geoclip prior")
    board.add_candidate("p06", "midrun crop russia", 56.563, 42.745, probability_share=0.1)
    board.record_evidence("p06", "prior", 0.1, "crop.png", "plonk prior")
    gate = enforce_proof_gate(board, [], None, RING)
    assert gate["candidate_id"] == "p01"


def test_reverse_worker_formats_serpapi_hits(tmp_path: Path, monkeypatch) -> None:
    query = _blank_jpg(tmp_path / "q.jpg", query=True)
    ctx = ToolContext(query, tmp_path, Board(tmp_path / "b.json"))
    monkeypatch.setattr(
        intake_mod._reverse_serpapi,
        "serpapi_lens_reverse",
        lambda path, timeout=20.0: rev_eng.EngineResult(
            "serpapi_lens", "ok",
            (rev_eng.Hit("Riga Old Town", "https://example.com/riga", "Latvia"),),
            ("Riga (Capital of Latvia)",),
        ),
    )
    res = intake_mod._reverse_worker(ctx)
    assert res["ok"] is True
    assert res["tags"] == ["Riga (Capital of Latvia)"]
    assert res["hits"][0]["title"] == "Riga Old Town"


def test_consensus_priors_and_board_state_sort(tmp_path: Path) -> None:
    from geo_rails._detective_intake_consensus import register_consensus_priors

    board = Board(tmp_path / "board_cons.json")
    geoclip_res = {"ok": True, "hotspots": [
        {"lat": -35.84, "lon": -71.91, "probability": 0.14},  # lone Chile
        {"lat": 41.89, "lon": -123.97, "probability": 0.03},  # Cascadia neighbor
    ]}
    plonk_res = {"ok": True, "hotspots": [
        {"lat": 47.47, "lon": -120.43, "probability": 0.42},  # Washington cluster
        {"lat": 49.02, "lon": -116.45, "probability": 0.06},  # BC/WA cluster
    ]}
    ids = register_consensus_priors(board, plonk_res, geoclip_res)
    assert ids[0] == "p01"
    assert round(board.candidates["p01"].lat, 2) == 47.47

    board.add_candidate("h01", "investigated_close", 47.59, -122.32)
    board.add_candidate("h02", "investigated_hit", 47.60, -122.33)
    board.record_evidence("h02", "match_inliers", 14.0, "a.jpg", "match")
    state = prompt_mod.board_state(board)
    assert state["active"][0]["id"] == "h02"
    assert any(row["id"] == "h01" for row in state["active"][:3])


def test_consensus_balances_plonk_overconfidence(tmp_path: Path) -> None:
    from geo_rails._detective_intake_consensus import rank_consensus_spots

    plonk_res = {"ok": True, "hotspots": [{"lat": 48.85, "lon": 2.35, "probability": 0.60}]}
    geoclip_res = {"ok": True, "hotspots": [{"lat": 35.68, "lon": 139.69, "probability": 0.30}]}
    ranked = rank_consensus_spots(plonk_res, geoclip_res)
    assert ranked[0].source == "geoclip"
    assert ranked[0].score > ranked[1].score


def test_run_prior_reuses_turn0_and_never_overwrites_prob(tmp_path: Path, monkeypatch) -> None:
    from PIL import Image

    from geo_rails import _detective_tools_lookup as lookup_mod

    q = tmp_path / "q200.jpg"
    Image.new("RGB", (200, 200), (110, 120, 130)).save(q, format="JPEG")
    board = Board(tmp_path / "b_prior.json")
    board.add_candidate("p01", "geoclip hotspot", 47.47, -120.43, probability_share=0.53)
    board.record_evidence("p01", "agent", 1.0, str(q), "turn0 geoclip prior")
    ctx = ToolContext(q, tmp_path, board)
    res = lookup_mod.run_prior({"image": "query"}, ctx, "geoclip")
    assert res.ok and res.payload.get("reused_turn0") is True
    assert board.candidates["p01"].probability_share == 0.53
