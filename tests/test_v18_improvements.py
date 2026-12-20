"""Regression tests for v18 detective rails, Bing honeypot filtering, and snap fixes."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from geo_rails import (
    _country_geo,
    _detective_gate,
    _detective_intake,
    _detective_tools_lookup,
    _detective_tools_visual,
    _detective_verify,
    _reverse_serpapi,
    _spot_snap,
    _spot_snap_beam,
    _web_search_extra,
    _wiki_leads,
    detective,
    match,
    overpass_intersect,
    web_search,
)
from geo_rails._detective_guard import LoopGuard
from geo_rails._detective_media import MediaInfo
from geo_rails._detective_tools_base import ToolContext, ToolResult
from geo_rails.board import Board


def _bing_row(url: str, title: str) -> str:
    b64 = base64.urlsafe_b64encode(url.encode()).decode().rstrip("=")
    return f'<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;u=a1{b64}">{title}</a></h2></li>'


def test_web_search_rejects_bing_portal_honeypot_and_uses_wiki_coords(
    tmp_path: Path, monkeypatch,
) -> None:
    spam = _bing_row("https://www.bbc.co.uk/", "BBC Home") + _bing_row(
        "https://www.arsenal.com/", "Arsenal FC"
    )
    monkeypatch.setattr(web_search, "_post", lambda *_a, **_k: SimpleNamespace(status_code=200, text="<html></html>"))
    monkeypatch.setattr(web_search, "_bing_get", lambda *_a, **_k: SimpleNamespace(status_code=200, text=spam))
    monkeypatch.setattr(_web_search_extra, "_BING_HONEYPOT_UNTIL", 0.0)
    monkeypatch.setattr(_web_search_extra, "_BING_HONEYPOT_STREAK", 0)
    monkeypatch.setattr(
        web_search, "_fetch_wiki",
        lambda *_a, **_k: [web_search.SearchHit(
            "File:Tingalpa Creek Bridge, Brisbane.jpg",
            "https://commons.wikimedia.org/wiki/File:Tingalpa.jpg",
            "[coords: -27.461976,153.122463]",
        )],
    )
    img = tmp_path / "q.png"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(img)
    ctx = ToolContext(img, tmp_path / "out", Board(tmp_path / "board.json"))
    res = _detective_tools_lookup.run_web_search({"query": '"Tingalpa Bridge" Queensland'}, ctx)
    assert res.ok
    assert any(r["source"] == "wikimedia_coords" for r in res.payload["auto_nominatim"])
    cand = next(iter(ctx.board.candidates.values()))
    assert abs(cand.lat - (-27.461976)) < 1e-5


def test_loop_guard_caps_crops_searches_and_alternating_thrash(tmp_path: Path) -> None:
    guard = LoopGuard()
    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Pin", 51.5, -0.1, 0.5)

    for i in range(3):
        args = {"box": [i * 10, 0, i * 10 + 50, 50], "image": "query"}
        assert guard.duplicate_reason("crop", args, board) is None
        guard.record_dispatch("crop", args)
    assert "Crop budget" in (guard.duplicate_reason("crop", {"box": [9, 9, 50, 50], "image": "query"}, board) or "")

    assert guard.duplicate_reason("web_search", {"query": '"201-9333" 租'}, board) is None
    guard.record_dispatch("web_search", {"query": '"201-9333" 租'})
    assert "Duplicate web_search" in (guard.duplicate_reason("web_search", {"query": "201-9333 租"}, board) or "")

    for i in range(6):
        act = "web_search" if i % 2 == 0 else "nominatim"
        a = {"query": f"uniq-{i}"}
        guard.record_dispatch(act, a)
    assert "lookup turns without visual verification" in (
        guard.duplicate_reason("web_search", {"query": "uniq-final"}, board) or ""
    )


def test_auto_verify_matches_trailing_staged_views_and_unverified_pin(
    tmp_path: Path, monkeypatch,
) -> None:
    img = tmp_path / "q.png"
    Image.new("RGB", (64, 64)).save(img)
    vpath = tmp_path / "street_walk" / "w01_s1.jpg"
    vpath.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(vpath)

    board = Board(tmp_path / "board.json")
    board.add_candidate("h01", "Curitiba", -25.4125, -49.194, 0.5)
    ctx = ToolContext(img, tmp_path, board)
    ctx.candidate_views["h01"] = [str(vpath)]
    seen: list[dict] = []
    monkeypatch.setattr(
        _detective_verify, "run_match",
        lambda args, _c: (
            seen.append(args),
            ToolResult("match", True, {"decision": "LOCK", "inliers": 28}, (str(vpath),)),
        )[1],
    )
    trace: list[dict] = []
    assert _detective_verify.verify_unmatched_or_top_pin(board, trace, ctx) is True
    assert trace[0]["action"] == "match"
    assert str(vpath) in seen[0]["candidate_images"]

    board2 = Board(tmp_path / "board2.json")
    board2.add_candidate("h01", "Brisbane", -27.52, 153.18, 0.6)
    ctx2 = ToolContext(img, tmp_path, board2)
    trace2: list[dict] = []
    called: list[str] = []
    monkeypatch.setattr(
        _detective_verify, "run_street",
        lambda _a, _c: (called.append("street"), ToolResult("street", True, {"count": 4}))[1],
    )
    monkeypatch.setattr(
        _detective_verify, "run_match",
        lambda _a, _c: (called.append("match"), ToolResult("match", False, {"decision": "ABSTAIN", "inliers": 3}))[1],
    )
    assert _detective_verify.verify_unmatched_or_top_pin(board2, trace2, ctx2) is True
    assert called == ["street", "match"]


def test_intake_quarantines_person_apparel_ocr_and_reverses_pure_crop(
    tmp_path: Path, monkeypatch,
) -> None:
    img = tmp_path / "selfie.png"
    arr = np.full((300, 400, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(img)
    out = tmp_path / "out"
    out.mkdir()
    masked = out / "masked_query.png"
    pure = out / "pure_bg_0.png"
    Image.new("RGB", (400, 300)).save(masked)
    Image.new("RGB", (180, 300)).save(pure)

    ctx = ToolContext(img, out, Board(out / "board.json"))
    monkeypatch.setattr(_detective_intake, "prepare_match_query", lambda *_a, **_k: masked)
    monkeypatch.setattr(_detective_intake, "extract_pure_crops", lambda *_a, **_k: [pure])
    monkeypatch.setattr(_detective_intake, "person_box_for", lambda _p: (100, 40, 260, 290))
    monkeypatch.setattr(
        _detective_intake.ocr_anchor, "ocr_image",
        lambda _p: [
            SimpleNamespace(text="Michal Apollo", confidence=0.95, box=[120, 60, 240, 110]),
            SimpleNamespace(text="Laugavegur 10", confidence=0.92, box=[10, 10, 95, 40]),
        ],
    )
    monkeypatch.setattr(_detective_intake.cues_auto, "extract_visual_cues", lambda _p: SimpleNamespace(hard_cues=(), soft_cues=(), recommended_meta_args={"eliminated": ["Poland"]}))
    monkeypatch.setattr(_detective_intake.plonk, "predict_plonk", lambda _p, **_k: SimpleNamespace(hotspots=()))
    monkeypatch.setattr(_detective_intake.geoclip, "predict_geoclip", lambda _p, **_k: SimpleNamespace(hotspots=()))
    monkeypatch.setattr(
        _detective_intake.meta, "hierarchical_predict",
        lambda _p, **_k: SimpleNamespace(status="ok", country_scores=[SimpleNamespace(label="Iceland", score=0.72)], city_scores=[]),
    )
    rev_paths: list[Path] = []
    monkeypatch.setattr(_detective_intake, "_should_auto_reverse", lambda _o: True)
    monkeypatch.setattr(
        _detective_intake._reverse_serpapi, "serpapi_lens_reverse",
        lambda p, **_k: (rev_paths.append(Path(p)), SimpleNamespace(engine="serpapi", status="empty", hits=(), tags=(), detail=""))[1],
    )
    intake = _detective_intake.run_turn0_intake(MediaInfo("image", str(img), 400, 300), ctx.board, ctx)
    assert [r["text"] for r in intake["ocr"]["lines"]] == ["Laugavegur 10"]
    assert any(r["text"] == "Michal Apollo" for r in intake["ocr"]["overlay_lines"])
    assert rev_paths == [pure]
    assert intake["preferred_countries"] == ["is"]
    assert intake["eliminated_countries"] == ["pl"]


def test_nominatim_country_conflict_and_strong_geometry_decision(tmp_path: Path) -> None:
    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Czerwone Wierchy", 49.23, 19.91, 0.6)
    ctx = ToolContext(
        tmp_path / "q.png", tmp_path, board,
        preferred_countries=frozenset({"is"}),
        eliminated_countries=frozenset({"pl"}),
    )
    rows = [{"candidate_id": "h01", "country": "pl", "lat": 49.23, "lon": 19.91}]
    warn = _wiki_leads.annotate_nominatim_conflicts(rows, ctx)
    assert warn and "Country warning" in warn
    assert rows[0]["country_conflict"] == "eliminated"
    assert board.candidates["h01"].probability_share <= 0.05
    assert "is" in _country_geo.iso2_set(["Iceland"])

    strong_flat = match.classify_match_decision([
        {"inliers": 56, "dinov2_sim": 0.44, "combined_score": 0.55},
        {"inliers": 52, "dinov2_sim": 0.43, "combined_score": 0.54},
    ])
    assert strong_flat["decision"] != "ABSTAIN"

    cand = board.candidates["h01"]
    win = _spot_snap.SnapWinner(_spot_snap.SnapView(str(tmp_path / "v.jpg"), 49.23, 19.91, 0.0, None), 32, 0.43, 0.50, "ABSTAIN")
    assert _spot_snap._should_snap(cand, win) is True


def test_v19_honeypot_digits_island_filter_overpass_mirror_and_nonperson_prior(
    tmp_path: Path, monkeypatch,
) -> None:
    # 1. Digit prefix "201" + missing CJK script must reject Bing UK portal spam.
    hits = [
        web_search.SearchHit("Firearms form 201 - GOV.UK", "https://www.gov.uk/firearms", ""),
        web_search.SearchHit("HTTP 201 Created", "https://siteground.com/201", ""),
    ]
    assert _web_search_extra.filter_bing_honeypot(hits, '"201-9333" 租 台南') == []

    # 2. Single-word island/region coords stripped, multi-word / File: kept.
    assert _wiki_leads.extract_wiki_coords([
        {"title": "Sardinia", "snippet": "[coords: 40.000000,9.000000]"},
        {"title": "File:Bridge.jpg", "snippet": "[coords: -27.461976,153.122463]"},
    ]) == [{"title": "File:Bridge.jpg", "lat": -27.461976, "lon": 153.122463}]

    # 3. Non-person scene with caption mask keeps full query for Turn-0 priors (u06).
    img = tmp_path / "street_caption.png"
    Image.new("RGB", (400, 300), (80, 90, 100)).save(img)
    out = tmp_path / "out_u06"
    out.mkdir()
    masked, pure = out / "masked_query.png", out / "pure_bg_0.png"
    Image.new("RGB", (400, 300)).save(masked)
    Image.new("RGB", (400, 140)).save(pure)
    seen_p: list[Path] = []
    ctx = ToolContext(img, out, Board(out / "b.json"))
    monkeypatch.setattr(_detective_intake, "prepare_match_query", lambda *_a, **_k: masked)
    monkeypatch.setattr(_detective_intake, "extract_pure_crops", lambda *_a, **_k: [pure])
    monkeypatch.setattr(_detective_intake, "person_box_for", lambda _p: None)
    monkeypatch.setattr(_detective_intake.ocr_anchor, "ocr_image", lambda _p: ())
    monkeypatch.setattr(_detective_intake.cues_auto, "extract_visual_cues", lambda _p: SimpleNamespace(hard_cues=(), soft_cues=(), recommended_meta_args={}))
    monkeypatch.setattr(_detective_intake.plonk, "predict_plonk", lambda p, **_k: (seen_p.append(Path(p)), SimpleNamespace(hotspots=()))[1])
    monkeypatch.setattr(_detective_intake.geoclip, "predict_geoclip", lambda p, **_k: (seen_p.append(Path(p)), SimpleNamespace(hotspots=()))[1])
    monkeypatch.setattr(_detective_intake.meta, "hierarchical_predict", lambda _p, **_k: SimpleNamespace(status="ok", country_scores=[], city_scores=[]))
    monkeypatch.setattr(_detective_intake, "_should_auto_reverse", lambda _o: False)
    ink = _detective_intake.run_turn0_intake(MediaInfo("image", str(img), 400, 300), ctx.board, ctx)
    assert ink["prior_on_query"] is True
    assert seen_p == [img, img]

    # 4. Overpass mirror returning 200 HTML fails over to mirror 2 cleanly.
    seen_mirrors: list[str] = []
    def fake_fetch(url: str, _q: str, _t: float):
        seen_mirrors.append(url)
        if len(seen_mirrors) == 1:
            return 200, b"<html>runtime error</html>", 0.1
        return 200, b'{"elements":[{"type":"node","lat":54.6,"lon":25.2,"tags":{"building":"industrial"}},{"type":"node","lat":54.6001,"lon":25.2001,"tags":{"landuse":"forest"}}]}', 0.1
    ov = overpass_intersect.query_spatial_intersection(
        54.6, 25.2, ["building=industrial", "landuse=forest"],
        fetch=fake_fetch, mirrors=("http://m1", "http://m2"),
    )
    assert ov["ok"] is True and seen_mirrors == ["http://m1", "http://m2"]

    # 5. LoopGuard caps sat_grid at 2 and reports exhausted tools.
    g = LoopGuard()
    for i in range(2):
        assert g.duplicate_reason("sat_grid", {"lat": 1.0 + i, "lon": 2.0}) is None
        g.record_dispatch("sat_grid", {"lat": 1.0 + i, "lon": 2.0})
    assert "sat_grid budget" in (g.duplicate_reason("sat_grid", {"lat": 9.0, "lon": 9.0}) or "")
    assert "sat_grid" in g.exhausted_tools()


def test_v20_ecosia_parser_auto_verify_cap_and_early_abstain_escalate(
    tmp_path: Path, monkeypatch,
) -> None:
    # 1. Ecosia organic card parsing ignores Ecosia chrome and unquotes on 0 hits.
    sample_html = (
        '<div data-test-id="mainline-result-web">'
        '<a data-test-id="result-link" href="https://www.ecosia.org/privacy">Privacy</a>'
        '</div>'
        '<div data-test-id="mainline-result-web">'
        '<a data-test-id="result-link" href="https://www.unipolrental.it/sedi">x</a>'
        '<a data-test-id="result-title">UnipolRental Sedi Bologna</a>'
        '<div data-test-id="web-result-description">Via Emilia Ponente 123, Bologna.</div>'
        '</div>'
    )
    queries: list[str] = []
    def fake_eco(q: str, _t: float):
        queries.append(q)
        return SimpleNamespace(status_code=200, text="" if '"' in q else sample_html)
    monkeypatch.setattr(_web_search_extra, "_ecosia_get", fake_eco)
    hits = _web_search_extra.fetch_ecosia('"UnipolRental" Bologna', 5, 5.0, web_search.SearchHit)
    assert len(hits) == 1 and "unipolrental.it" in hits[0].url
    assert queries == ['"UnipolRental" Bologna', "UnipolRental Bologna"]

    # 2. Auto-verify checks h* before p* and caps at 2 candidates.
    img = tmp_path / "q.png"
    Image.new("RGB", (64, 64)).save(img)
    board = Board(tmp_path / "b.json")
    for cid, lat in (("p01", 10.0), ("p02", 11.0), ("h01", 12.0), ("h02", 13.0)):
        board.add_candidate(cid, cid, lat, 10.0, 0.2)
    ctx = ToolContext(img, tmp_path, board)
    for cid in ("p01", "p02", "h01", "h02"):
        vp = tmp_path / f"{cid}.jpg"
        Image.new("RGB", (64, 64)).save(vp)
        ctx.candidate_views[cid] = [str(vp)]
    checked: list[str] = []
    monkeypatch.setattr(
        _detective_verify, "run_match",
        lambda a, _c: (checked.append(a["candidate_id"]), ToolResult("match", False, {"decision": "ABSTAIN", "inliers": 3}))[1],
    )
    _detective_verify.verify_unmatched_or_top_pin(board, [], ctx)
    assert len(checked) == 2 and all(c.startswith("h") for c in checked)

    # 3. Premature ABSTAIN at step 0 with escalate_role switches role immediately instead of exiting.
    from geo_rails._detective_llm import LlmSettings, Provider
    settings = LlmSettings(
        {"p": Provider("p", "http://127.0.0.1:9", ("K",), (), {}, {})},
        {"vision": ("p/m1",), "vision-high": ("p/m2",)},
        tmp_path / "roles.json",
    )
    seen_models: list[str] = []
    replies = iter([
        {"thought": "give up", "action": "finish", "args": {"proposed_tier": "ABSTAIN"}},
        {"thought": "done", "action": "finish", "args": {"proposed_tier": "ABSTAIN", "summary": "checked"}},
    ])
    def fake_llm(_m, **kw):
        seen_models.append(kw.get("model_id", ""))
        return {"content": next(replies)}
    # Wire LlmSession cleanly via monkeypatch on _invoke so we observe escalated role.
    from geo_rails._detective_llm import LlmSession
    monkeypatch.setattr(LlmSession, "_invoke", lambda _s, model_id, _msgs: (seen_models.append(model_id), json.dumps(next(replies)))[1])
    detective.investigate(
        str(img), str(tmp_path / "esc"), llm_fn=fake_llm, settings=settings,
        max_steps=6, model_role="vision", free_first=False,
        escalate_role="vision-high", escalate_step=4,
    )
    assert seen_models == ["p/m1", "p/m2"]


def test_v21_commons_blocks_hardware_and_foreign_country_autopin(tmp_path: Path) -> None:
    board = Board(tmp_path / "b.json")
    ctx = ToolContext(
        tmp_path / "q.png", tmp_path, board,
        preferred_countries=frozenset({"fi"}),
        eliminated_countries=frozenset({"de"}),
    )
    # 1. Hardware/product Commons titles like PinePhone Docking Bar are filtered out.
    assert _wiki_leads.extract_wiki_coords([
        {"title": "File:PinePhone Docking Bar.jpg", "snippet": "[coords: 29.627336,-95.383178]"},
    ]) == []
    # 2. Foreign geotagged Wikimedia hits conflicting with preferred country are never auto-pinned.
    hits = [
        {"title": "File:Houston Harbor Dock.jpg", "snippet": "[coords: 29.75,-95.28]"},
        {"title": "File:Lehtisaari Dock.jpg", "snippet": "[coords: 62.255,25.723]"},
    ]
    resolved = _wiki_leads.auto_nominatim_leads([], ctx, lambda *_a: [], hits=hits)
    assert [r["query"] for r in resolved] == ["File:Lehtisaari Dock.jpg"]


def test_v22_litterbox_upload_short_ocr_reverse_and_country_street_guard(
    tmp_path: Path, monkeypatch,
) -> None:
    # 1. Litterbox succeeds first without falling back to dead x0.at/freeimage.
    called_urls: list[str] = []
    def fake_post(url: str, **_kw):
        called_urls.append(url)
        return SimpleNamespace(status_code=200, text="https://litter.catbox.moe/abc123.jpg")
    monkeypatch.setattr(_reverse_serpapi.requests, "post", fake_post)
    assert _reverse_serpapi._upload_temp_image(b"jpeg", 10.0) == "https://litter.catbox.moe/abc123.jpg"
    assert called_urls == [_reverse_serpapi.LITTERBOX_UPLOAD_URL]

    # 2. Short garbled OCR tokens ("BuFE", "Patagonliar") still trigger Turn-0 auto-reverse.
    monkeypatch.setenv("GEO_AUTO_REVERSE", "1")
    monkeypatch.setattr(_detective_intake._reverse_serpapi, "load_api_key", lambda: "k")
    assert _detective_intake._should_auto_reverse({
        "ok": True, "empty": False, "count": 2,
        "lines": [{"text": "BuFE"}, {"text": "Patagonliar"}],
    }) is True

    # 3. Foreign street() coordinates become low-weight p* with warning when preferred country differs.
    board = Board(tmp_path / "b.json")
    board.add_candidate("p01", "Milan", 45.46, 9.19, 0.4)
    ctx = ToolContext(tmp_path / "q.png", tmp_path, board, preferred_countries=frozenset({"it"}))
    view_p = tmp_path / "street" / "v0.jpg"
    view_p.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64)).save(view_p)
    monkeypatch.setattr(
        _detective_tools_visual, "fetch_street_with_fallback",
        lambda args, _fn: ([{"source": "gsv", "path": str(view_p), "lat": args.lat, "lon": args.lon, "heading": 0, "status": "ok"}], args.radius_m),
    )
    res = _detective_tools_visual.run_street({"lat": 42.274, "lon": -71.0, "radius_m": 120}, ctx)
    cid = res.payload["candidate_id"]
    assert cid.startswith("p") and "conflicts with Turn-0 country" in res.payload["hint"]

    # 4. 13-inlier ABSTAIN false match does not outrank a verified PLAUSIBLE/high-VPR pin.
    b2 = Board(tmp_path / "b2.json")
    b2.add_candidate("h01", "Boston false match", 42.274, -71.0, 0.05)
    b2.record_evidence("h01", "match_inliers", 13.0, str(view_p), "match decision ABSTAIN")
    b2.record_evidence("h01", "match_vpr_similarity", 0.19, str(view_p), "semantic similarity")
    b2.add_candidate("h02", "Bologna", 44.49, 11.34, 0.4)
    b2.record_evidence("h02", "match_inliers", 14.0, str(view_p), "match decision PLAUSIBLE")
    b2.record_evidence("h02", "match_vpr_similarity", 0.50, str(view_p), "semantic similarity")
    gate = _detective_gate.enforce_proof_gate(b2, [], None, "RING")
    assert gate["candidate_id"] == "h02"


def test_v23_commons_file_routing_nominatim_country_scope_and_level_zoom(
    tmp_path: Path, monkeypatch,
) -> None:
    # 1. File: / site:commons.wikimedia.org runs Commons/Wiki first & skips Bing "Files" trap.
    bing_called: list[str] = []
    monkeypatch.setattr(web_search, "_bing_get", lambda q, **_k: (bing_called.append(q), SimpleNamespace(status_code=200, text=""))[1])
    monkeypatch.setattr(
        web_search, "_fetch_wiki",
        lambda *_a: [web_search.SearchHit("File:M.Apollo.jpg", "https://commons.wikimedia.org/wiki/File:M.Apollo.jpg", "[coords: 64.020017,-21.395094]")],
    )
    res = web_search.search_web_text('"File:M.Apollo.jpg" site:commons.wikimedia.org')
    assert res["ok"] and not bing_called
    assert "File:M.Apollo.jpg" in res["results"][0]["title"]
    assert _web_search_extra.filter_bing_honeypot(
        [web_search.SearchHit("Files - Google", "https://files.google.com/", ""), web_search.SearchHit("Files Home", "https://files.community/", "")],
        '"File:M.Apollo.jpg" site:commons.wikimedia.org',
    ) == []

    # 2. nominatim_search passes addressdetails=1 and reads nested address.country_code.
    seen_params: list[dict] = []
    def fake_get(_url, params=None, **_k):
        seen_params.append(dict(params or {}))
        return SimpleNamespace(status_code=200, json=lambda: [{"lat": "-0.49", "lon": "-80.35", "display_name": "Rio Chita, Ecuador", "address": {"country_code": "ec"}}])
    monkeypatch.setattr(_detective_tools_lookup.requests, "get", fake_get)
    nom_hits = _detective_tools_lookup.nominatim_search("Chita river", "", 2, 5.0)
    assert seen_params[0].get("addressdetails") == 1 and nom_hits[0].country_code == "ec"

    # 3. auto_nominatim_leads passes preferred countrycodes, blocks Ecuador on JP, and skips non-wiki site: queries.
    b3 = Board(tmp_path / "b3.json")
    ctx3 = ToolContext(tmp_path / "q.png", tmp_path, b3, preferred_countries=frozenset({"jp"}))
    assert _wiki_leads.auto_nominatim_leads(["Chita river"], ctx3, lambda *_a: nom_hits, source_query='site:akiyajapan.com "Chita"') == []
    seen_codes: list[str] = []
    def fake_nom(_q, cc, _l, _t):
        seen_codes.append(cc)
        return nom_hits
    assert _wiki_leads.auto_nominatim_leads(["Chita river"], ctx3, fake_nom, source_query="Chita river") == []
    assert seen_codes == ["jp"]

    # 4. zoom_lock retries pitch=0.0 when 16..24 inliers at vpr_sim >= 0.65 miss 25.
    pitches: list[float] = []
    def fake_zoom(w, _q, _o, _t, _p, _rf, _rw, *, pitch=_spot_snap_beam.ZOOM_PITCH):
        pitches.append(pitch)
        inl = 22 if pitch < 0 else 28
        return _spot_snap.SnapWinner(w.view, inl, 0.74, 0.78, "LOCK" if inl >= 25 else "PLAUSIBLE"), 3
    monkeypatch.setattr(_spot_snap_beam, "zoom_lock", fake_zoom)
    init = _spot_snap.SnapWinner(_spot_snap.SnapView(str(tmp_path / "v.jpg"), 53.54, 9.98, 90.0, None), 19, 0.73, 0.70, "PLAUSIBLE")
    best, views = _spot_snap_beam.maybe_zoom_lock(init, 10, tmp_path / "q.png", tmp_path, 20.0, lambda x: x, lambda x: x, lambda *_: [], True)
    assert pitches == [_spot_snap_beam.ZOOM_PITCH, 0.0] and best.inliers == 28 and views == 16


def test_v24_plausible_weak_vpr_blocked_anchor_priority_and_wiki_commons(
    tmp_path: Path, monkeypatch,
) -> None:
    from geo_rails import (
        _detective_gate,
        _detective_verify,
        _spot_snap,
        _web_search_extra,
    )
    from geo_rails.web_search import SearchHit

    # 1. PLAUSIBLE >= 25 inliers with weak VPR (<0.65) cannot LOCK or confirm (u03 22.65km regression guard).
    assert _detective_gate.visual_lock_ok(64, "PLAUSIBLE", 0.5627) is False
    assert _detective_gate.visual_lock_ok(55, "STRONG", 0.8241) is True
    assert _detective_gate.visual_lock_ok(28, "PLAUSIBLE", 0.71) is True
    b1 = Board(tmp_path / "b1.json")
    b1.add_candidate("h03", "Turaida", 57.1831, 24.8516)
    tr1 = [
        {"action": "street", "ok": True, "args": {"candidate_id": "h03"}, "result": {"candidate_id": "h03", "count": 4}},
        {
            "action": "match", "ok": True, "args": {"candidate_id": "h03"},
            "result": {"candidate_id": "h03", "decision": "PLAUSIBLE", "inliers": 64, "vpr_sim": 0.5627},
        },
    ]
    assert _detective_gate.enforce_proof_gate(b1, tr1, "h03", "CONFIRMED")["tier"] == "ABSTAIN"
    tr1[1]["result"].update(view_lat=57.1831, view_lon=24.8516)
    assert _detective_gate.enforce_proof_gate(b1, tr1, "h03", "CONFIRMED")["tier"] == "RING"

    # 2. _pick_key and verify_unmatched_or_top_pin prefer untouched Wikimedia/Nominatim anchors + commons offstreet.
    q = tmp_path / "q.png"
    Image.new("RGB", (32, 32)).save(q)
    b2 = Board(tmp_path / "b2.json")
    b2.add_candidate("h01", "File:Tingalpa.jpg", -27.462, 153.122)
    b2.record_evidence("h01", "agent", 1.0, "wikimedia geotag: File:Tingalpa.jpg", "wikimedia geotag: File:Tingalpa.jpg")
    b2.add_candidate("h02", "Emiliano Perneta", -25.419, -49.191)
    b2.record_evidence("h02", "agent", 1.0, "nominatim:Emiliano Perneta", "nominatim:Emiliano Perneta")
    b2.add_candidate("h03", "street -27.519,153.187", -27.519, 153.187)
    b2.record_evidence("h03", "match_inliers", 5.0, "x.jpg", "match decision ABSTAIN")
    assert _detective_gate.enforce_proof_gate(b2, [], None, "RING")["candidate_id"] == "h01"

    called: list[tuple[str, str]] = []
    tr2 = [{"action": "match", "ok": False, "args": {"candidate_id": "h03"}, "result": {"decision": "ABSTAIN", "inliers": 5}}]
    ctx2 = ToolContext(q, tmp_path, b2)
    monkeypatch.setattr(_detective_verify, "run_street", lambda a, _c: (called.append(("street", a["candidate_id"])), ToolResult("street", False, {"count": 0}))[1])
    monkeypatch.setattr(_detective_verify, "run_offstreet", lambda a, _c: (called.append(("offstreet", a["candidate_id"])), ToolResult("offstreet", True, {"count": 1}))[1])
    monkeypatch.setattr(_detective_verify, "run_match", lambda a, _c: (called.append(("match", a["candidate_id"])), ToolResult("match", True, {"candidate_id": a["candidate_id"], "decision": "CONFIRMED", "inliers": 752}))[1])
    assert _detective_verify.verify_unmatched_or_top_pin(b2, tr2, ctx2) is True
    assert called == [("street", "h01"), ("offstreet", "h01"), ("match", "h01")]

    # 3. Enrich matching multi-word un-geotagged Wikipedia hit with Commons [coords:] files.
    monkeypatch.setattr(
        _web_search_extra, "query_mediawiki",
        lambda *_a, **_k: [SearchHit("File:M.Apollo.jpg", "https://commons.wikimedia.org/wiki/File:M.Apollo.jpg", "[coords: 64.020017,-21.395094]")],
    )
    hits = [SearchHit("Michał Apollo – Wikipedia, wolna encyklopedia", "https://pl.wikipedia.org/wiki/Micha%C5%82_Apollo", "Polish researcher")]
    merged = _web_search_extra.enrich_wiki_commons_files("Michal Apollo Tatra Skymarathon", hits, 5, 5.0, SearchHit)
    assert any(h.title == "File:M.Apollo.jpg" and "[coords:" in h.snippet for h in merged)
    assert _spot_snap.visual_lock_ok is _detective_gate.visual_lock_ok


def test_v25_nominatim_country_conflict_prefix_and_spot_snap_offstreet_upgrade(
    tmp_path: Path, monkeypatch,
) -> None:
    from geo_rails import (
        _detective_gate,
        _detective_tools_lookup,
        _spot_snap,
        _spot_snap_stage2,
    )

    # 1. Hard-eliminated Nominatim hits get p* prefix, while soft meta_mismatch keeps h* (u01/u15 guard).
    b1 = Board(tmp_path / "b1.json")
    b1.add_candidate("p01", "Romania prior", 46.18, 23.29, 0.8)
    ctx1 = ToolContext(
        tmp_path / "q.png", tmp_path, b1,
        preferred_countries=frozenset({"nl"}), eliminated_countries=frozenset({"hu"}),
    )
    monkeypatch.setattr(
        _detective_tools_lookup, "nominatim_search",
        lambda q, *_a: (
            [_detective_tools_lookup.NominatimHit(46.98, 17.70, "Nagyvazsony, Hungary", "hu")]
            if "Nagy" in q
            else [_detective_tools_lookup.NominatimHit(53.541, 9.984, "Elbphilharmonie, Hamburg", "de")]
        ),
    )
    res_hu = _detective_tools_lookup.run_nominatim({"query": "Nagyvazsony", "countrycodes": "hu"}, ctx1)
    res_de = _detective_tools_lookup.run_nominatim({"query": "Elbphilharmonie", "countrycodes": "de"}, ctx1)
    assert res_hu.payload["candidates"][0]["candidate_id"].startswith("p")
    assert res_de.payload["candidates"][0]["candidate_id"].startswith("h")

    # 1b. Tie-break multi-match Nominatim candidates by distance to Turn-0 visual priors (u17 Vagan vs Rost).
    bt = Board(tmp_path / "bt.json")
    bt.add_candidate("p01", "Lofoten prior", 68.037, 14.013, 2.3)
    bt.record_evidence("p01", "agent", 1.0, "turn0 plonk", "turn0 plonk prior")
    bt.add_candidate("h01", "Lyngvaer, Rost", 67.501, 12.078, 1.0)
    bt.record_evidence("h01", "agent", 1.0, "nominatim:Lyngvaer", "nominatim:Lyngvaer")
    bt.add_candidate("h03", "Lyngvaer, Vagan", 68.240, 14.264, 1.0)
    bt.record_evidence("h03", "agent", 1.0, "nominatim:Lyngvaer", "nominatim:Lyngvaer")
    assert _detective_gate.enforce_proof_gate(bt, [], None, "RING")["candidate_id"] == "h03"

    # 2. try_offstreet_upgrade promotes non-locked PLAUSIBLE GSV match to CONFIRMED via Commons/Lookaround (u17 guard).
    q = tmp_path / "q2.png"
    os_view = tmp_path / "commons_e10.jpg"
    Image.new("RGB", (32, 32)).save(q)
    Image.new("RGB", (32, 32)).save(os_view)
    b2 = Board(tmp_path / "b2.json")
    b2.add_candidate("h01", "Lyngvaer", 68.2409, 14.2645)
    cand2 = b2.candidates["h01"]
    hooks = _spot_snap_stage2.Stage2Hooks(
        lambda probes, *_a: [_spot_snap.SnapView(str(os_view), 68.2412, 14.2660, 0.0, "c1")],
        lambda _q, views, *_a: [_spot_snap.SnapWinner(views[0], 140, 0.84, 0.91, "CONFIRMED")],
        _spot_snap._should_snap,
        _spot_snap._apply_snap,
    )
    w_init = _spot_snap.SnapWinner(_spot_snap.SnapView(str(q), 68.2409, 14.2645, 0.0, None), 15, 0.6247, 0.61, "PLAUSIBLE")
    pctx = _spot_snap_stage2.Stage2Pass(b2, [], cand2, w_init, q, tmp_path, 20.0, 23, None, None, lambda *_a: [], None, set(), [])
    up = _spot_snap_stage2.try_offstreet_upgrade(pctx, hooks, current={"locked": False}, offstreet_fn=lambda *_a: [])
    assert up is not None and up["locked"] is True and up["stage"] == "offstreet" and up["inliers"] == 140

    # Exact/near-duplicate Commons copy (dinov2_sim=0.9997) is flagged as copy provenance, not locked.
    dup_hooks = _spot_snap_stage2.Stage2Hooks(
        lambda probes, *_a: [_spot_snap.SnapView(str(os_view), 68.2412, 14.2660, 0.0, "c1")],
        lambda _q, views, *_a: [_spot_snap.SnapWinner(views[0], 962, 0.9997, 0.99, "CONFIRMED")],
        _spot_snap._should_snap,
        _spot_snap._apply_snap,
    )
    dup_up = _spot_snap_stage2.try_offstreet_upgrade(pctx, dup_hooks, current={"locked": False}, offstreet_fn=lambda *_a: [])
    assert dup_up is not None and dup_up["same_image_match"] is True and dup_up["locked"] is False


def test_v27_overpass_mirrors_abstain_guard_exclude_latlon_and_vpr_tiebreak(
    tmp_path: Path, monkeypatch,
) -> None:
    from geo_rails import (
        _detective_gate,
        _detective_tools,
        _detective_tools_lookup,
        detective,
        overpass,
    )
    from geo_rails._detective_llm import LlmSession, LlmSettings, Provider

    # 1. overpass.fetch_candidates rotates past HTTP 500 mirrors onto working mirror (u06/u19 guard).
    seen_urls: list[str] = []
    ok_body = b'{"elements":[{"type":"node","id":42,"lat":53.5,"lon":-2.1,"tags":{"name":"M60"}}]}'
    def mirror_fetch(url, _q, _t):
        seen_urls.append(url)
        return (500, b"whitelist only", 0.1) if "openstreetmap.fr" in url or len(seen_urls) == 1 else (200, ok_body, 0.1)
    pins = overpass.fetch_candidates((53.4, -2.2, 53.6, -2.0), [("highway", "motorway")], 4, fetch=mirror_fetch)
    assert len(seen_urls) >= 2 and len(pins) == 1 and pins[0].osm_id == 42

    # 2. early_abstain still nudges after step >= escalate_step, and 1st web_search bypasses crop/ocr streak (u02 guard).
    g = LoopGuard()
    b0 = Board(tmp_path / "b0.json")
    b0.add_candidate("p01", "Paris", 48.75, 2.41, 0.5)
    for i in range(6):
        g.record_dispatch("crop" if i % 2 == 0 else "ocr", {"box": [i, 0, 50, 50]})
    assert g.duplicate_reason("web_search", {"query": '"UnipolRental" Italy'}, b0) is None
    g.record_dispatch("web_search", {"query": '"UnipolRental" Italy'})
    assert "lookup turns" in (g.duplicate_reason("web_search", {"query": "UnipolRental 2"}, b0) or "")

    img = tmp_path / "q.png"
    Image.new("RGB", (32, 32)).save(img)
    settings = LlmSettings(
        {"p": Provider("p", "http://127.0.0.1:9", ("K",), (), {}, {})},
        {"vision": ("p/m1",), "vision-high": ("p/m2",)},
        tmp_path / "roles.json",
    )
    replies = iter([
        {"thought": "step0", "action": "crop", "args": {"box": [0, 0, 200, 200], "label": "car"}},
        {"thought": "give up at step 1", "action": "finish", "args": {"proposed_tier": "ABSTAIN", "summary": "none"}},
        {"thought": "actually search", "action": "finish", "args": {"proposed_tier": "ABSTAIN", "summary": "checked"}},
    ])
    monkeypatch.setattr(LlmSession, "_invoke", lambda *_a: json.dumps(next(replies)))
    monkeypatch.setattr(detective, "dispatch", lambda action, args, _ctx: ToolResult(action, True, dict(args)))
    out = detective.investigate(
        str(img), str(tmp_path / "esc2"), llm_fn=lambda *_a, **_k: {}, settings=settings,
        max_steps=6, model_role="vision", free_first=False, escalate_role="vision-high", escalate_step=1,
    )
    assert [(e["action"], e["ok"]) for e in out["trace"]] == [
        ("crop", True), ("finish", False), ("finish", True),
    ]
    assert out["steps"] == 3 and not out["timeout_no_finish"]

    # 3. Block narrow sat_grid exclusion of Turn-0 p* priors (u19) and raw lat,lon in nominatim (u13).
    b3 = Board(tmp_path / "b3.json")
    b3.add_candidate("p01", "plonk 53.55,-1.80", 53.55, -1.80, 1.5)
    b3.record_evidence("p01", "agent", 1.0, "turn0 plonk", "turn0 plonk prior")
    ctx3 = ToolContext(img, tmp_path, b3)
    ex_res = _detective_tools.run_exclude({
        "candidate_id": "p01", "reason": "2.5 km satellite grid shows pastoral fields",
        "artifact": "sat.png", "covers": "2.5km",
    }, ctx3)
    assert ex_res.ok is False and b3.candidates["p01"].status != "excluded"
    nom_ll = _detective_tools_lookup.run_nominatim({"query": "54.044, 25.408"}, ctx3)
    assert nom_ll.ok is False

    # 4. ABSTAIN <12 noise does not beat higher VPR street pins (u09 0.651 > 0.616, u16 0.367 > 0.316).
    b4 = Board(tmp_path / "b4.json")
    b4.add_candidate("h01", "street 22.6295,120.2935", 22.6295, 120.2935, 1.0)
    b4.record_evidence("h01", "match_inliers", 9.0, "v1.jpg", "match decision ABSTAIN")
    b4.record_evidence("h01", "match_vpr_similarity", 0.651, "v1.jpg", "semantic similarity")
    b4.add_candidate("h02", "nominatim street", 22.620, 120.300, 1.0)
    b4.record_evidence("h02", "agent", 1.0, "nominatim:X", "nominatim:X")
    b4.record_evidence("h02", "match_inliers", 9.0, "v2.jpg", "match decision ABSTAIN")
    b4.record_evidence("h02", "match_vpr_similarity", 0.616, "v2.jpg", "semantic similarity")
    assert _detective_gate.enforce_proof_gate(b4, [], None, "RING")["candidate_id"] == "h01"

    b5 = Board(tmp_path / "b5.json")
    b5.add_candidate("h01", "far merivale", -27.479, 153.012, 1.0)
    b5.record_evidence("h01", "match_inliers", 11.0, "a.jpg", "match decision ABSTAIN")
    b5.record_evidence("h01", "match_vpr_similarity", 0.316, "a.jpg", "semantic similarity")
    b5.add_candidate("h02", "35 merivale", -27.474, 153.016, 1.0)
    b5.record_evidence("h02", "match_inliers", 9.0, "b.jpg", "match decision ABSTAIN")
    b5.record_evidence("h02", "match_vpr_similarity", 0.367, "b.jpg", "semantic similarity")
    assert _detective_gate.enforce_proof_gate(b5, [], None, "RING")["candidate_id"] == "h02"





