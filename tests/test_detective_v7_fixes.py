"""Verification for v6.2 rural radius fallback and match candidate_id auto-views."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _detective_tools_visual as visual
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board


@pytest.fixture()
def ctx(tmp_path: Path) -> ToolContext:
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (40, 90, 140)).save(photo)
    return ToolContext(photo, tmp_path, Board(tmp_path / "board.json"),
                       timeout=1.0, image_size=(1200, 800))


def test_street_rural_fallback_widens_radius_and_stores_candidate_views(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[float] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **kwargs):
        radius = float(kwargs["radius_m"])
        calls.append(radius)
        if radius < 1000.0:
            return []
        path = out_dir / "panoramax_0.jpg"
        Image.new("RGB", (80, 60), (20, 40, 60)).save(path)
        return [{"source": "panoramax", "path": str(path), "lat": lat, "lon": lon,
                 "heading": 0.0, "panoid": "P1", "status": "ok"}]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    res = dispatch("street", {"lat": 56.911, "lon": -4.63, "radius_m": 150.0}, ctx)
    assert res.ok
    assert calls == [150.0, 1000.0]
    assert res.payload["effective_radius_m"] == 1000.0
    cid = res.payload["candidate_id"]
    assert len(ctx.candidate_views[cid]) == 1


def test_match_resolves_candidate_id_when_images_omitted_or_hallucinated(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = ctx.out_dir / "street" / "s01_ggpht_0.jpg"
    view.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), (50, 60, 70)).save(view)
    ctx.board.add_candidate("p08", "Sydney", -33.8688, 151.2093, 1.0)
    ctx.candidate_views["p08"] = [str(view)]

    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [])
    monkeypatch.setattr(visual.match, "rank_candidates", lambda _q, images, **_k: [
        {"path": images[0], "dinov2_sim": 0.62, "inliers": 28,
         "combined_score": 0.65, "decision": "PLAUSIBLE"}])

    omitted = dispatch("match", {"query_image": "query", "candidate_id": "p08"}, ctx)
    assert omitted.ok and omitted.payload["substituted_views"] is True
    assert omitted.payload["inliers"] == 28

    hallucinated = dispatch("match", {
        "query_image": "query",
        "candidate_images": [str(ctx.out_dir / "street" / "h00_s1_180.jpg")],
        "candidate_id": "p08",
    }, ctx)
    assert hallucinated.ok and hallucinated.payload["substituted_views"] is True

    # Nearby add_hypothesis created within 150m of an existing street stop reuses its views.
    from geo_rails._detective_tools_base import StreetCacheEntry
    ctx.street_history.append(StreetCacheEntry(-33.8688, 151.2093, [str(view)]))
    ctx.board.add_candidate("h02", "20m shift", -33.8687, 151.2094, 1.0)
    nearby = dispatch("match", {"query_image": "query", "candidate_id": "h02"}, ctx)
    assert nearby.ok and nearby.payload["substituted_views"] is True


def test_match_still_fails_on_missing_path_without_cached_views(
    ctx: ToolContext,
) -> None:
    missing = dispatch("match", {
        "query_image": "query",
        "candidate_images": ["nope.jpg"],
        "candidate_id": "h99",
    }, ctx)
    assert not missing.ok
    assert "FileNotFoundError" in (missing.error or missing.payload.get("error", ""))
    empty = dispatch("match", {"query_image": "query"}, ctx)
    assert not empty.ok
    assert "candidate_images must not be empty" in (empty.error or empty.payload.get("error", ""))


def test_kartaview_clamps_radius_to_500m() -> None:
    from geo_rails import street_api

    seen: list[dict] = []

    class FakeSession:
        def get(self, _url, params=None, **_kwargs):
            seen.append(dict(params or {}))

            class _Resp:
                def raise_for_status(self):
                    return None

                def json(self):
                    return {"result": {"data": []}}

            return _Resp()

    assert street_api._fetch_kartaview_photos(FakeSession(), 51.5, -0.1, 3000.0) == []
    assert seen[0]["radius"] == 500


def test_parallel_stage_views_never_collide_on_same_dir(tmp_path: Path) -> None:
    import time
    from concurrent.futures import ThreadPoolExecutor

    from geo_rails._street_render import next_seq, stage_views

    def worker(idx: int) -> list[dict]:
        seq = next_seq(tmp_path, "s")
        return stage_views(tmp_path, f"_s{seq:02d}", f"s{seq:02d}_", lambda d: _write_view(d, idx))

    def _write_view(stage: Path, idx: int) -> list[dict]:
        time.sleep(0.05)
        p = stage / f"img_{idx}.jpg"
        Image.new("RGB", (40, 30), (idx * 30, 50, 70)).save(p)
        return [{"status": "ok", "path": str(p)}]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, (1, 2)))
    assert all(len(r) == 1 and Path(r[0]["path"]).is_file() for r in results)


def test_strong_match_refines_noisy_seed_to_view_coords(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch,
) -> None:
    view = ctx.out_dir / "street" / "s01_ggpht_0.jpg"
    view.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (80, 60), (50, 60, 70)).save(view)
    ctx.view_coords[str(view.resolve())] = (19.4326, -99.1332)
    ctx.board.add_candidate("p06", "Noisy geoclip", 19.4308, -99.1313, 1.0)
    ctx.candidate_views["p06"] = [str(view)]

    monkeypatch.setattr(visual, "prepare_match_query", lambda p, _o, auto=True: p)
    monkeypatch.setattr(visual, "_zoomed_views", lambda *_a: [])
    monkeypatch.setattr(visual.match, "rank_candidates", lambda _q, images, **_k: [
        {"path": images[0], "dinov2_sim": 0.72, "inliers": 60,
         "combined_score": 0.74, "decision": "STRONG"}])

    res = dispatch("match", {"query_image": "query", "candidate_id": "p06"}, ctx)
    assert res.ok
    assert ctx.board.candidates["p06"].lat == pytest.approx(19.4326)
    assert ctx.board.candidates["p06"].lon == pytest.approx(-99.1332)
