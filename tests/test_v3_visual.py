"""Offline tests for v3 walking, query masking and video keyframe strips."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from geo_rails import _detective_media as media_mod
from geo_rails import _detective_tools_visual as visual
from geo_rails import _match_mask as mask_mod
from geo_rails import geo_math, video
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board


@pytest.fixture()
def photo(tmp_path: Path) -> Path:
    path = tmp_path / "photo.jpg"
    Image.new("RGB", (400, 300), (40, 90, 140)).save(path)
    return path


@pytest.fixture()
def ctx(tmp_path: Path, photo: Path) -> ToolContext:
    return ToolContext(photo, tmp_path, Board(tmp_path / "board.json"),
                       timeout=1.0, image_size=(400, 300))


def _view(path: Path, panoid: str, lat: float, lon: float) -> dict:
    return {"source": "gsv", "path": str(path), "lat": lat, "lon": lon,
            "heading": 0.0, "panoid": panoid, "status": "ok"}


def test_street_walk_steps_dedupes_and_builds_sheet(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = ctx.out_dir / "shared.png"
    Image.new("RGB", (80, 60), (10, 20, 30)).save(shared)
    calls: list[tuple[float, float, tuple[float, ...]]] = []

    def fake_fetch(lat: float, lon: float, out_dir: Path, **kwargs) -> list[dict]:
        headings = tuple(kwargs["headings"])
        calls.append((lat, lon, headings))
        unique = ctx.out_dir / f"walk_{len(calls)}.png"
        Image.new("RGB", (80, 60), (len(calls) * 30, 40, 80)).save(unique)
        return [_view(shared, "same-pano", lat, lon), _view(unique, f"p{len(calls)}", lat, lon)]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", fake_fetch)
    result = dispatch("street_walk", {
        "lat": 51.51977, "lon": -0.07262, "bearing_deg": 0.0,
        "steps": 3, "step_m": 30.0}, ctx)
    assert result.ok, result.payload
    assert len(calls) == 3
    assert calls[0][2] == (0.0, 90.0, 270.0)
    assert result.payload["count"] == 4  # one shared pano + three unique
    assert [point["step"] for point in result.payload["points"]] == [1, 2, 3]
    first, last = result.payload["points"][0], result.payload["points"][2]
    assert geo_math.distance_m(51.51977, -0.07262, first["lat"], first["lon"]) == pytest.approx(30, abs=1)
    assert geo_math.distance_m(51.51977, -0.07262, last["lat"], last["lon"]) == pytest.approx(90, abs=1)
    sheet = Path(result.artifacts[0])
    assert sheet.name == "street_walk_sheet.png" and sheet.is_file()
    assert result.payload["next_hint"]


def test_street_walk_clamps_steps_and_partial_failure(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    ok = ctx.out_dir / "ok.png"
    Image.new("RGB", (40, 30), (1, 2, 3)).save(ok)

    def flaky(lat: float, lon: float, out_dir: Path, **kwargs) -> list[dict]:
        if lat > 51.5206:
            raise visual.street_api.StreetApiError("dead pano")
        return [_view(ok, "p0", lat, lon)]

    monkeypatch.setattr(visual.street_api, "fetch_street_views", flaky)
    result = dispatch("street_walk", {
        "lat": 51.52, "lon": -0.07, "bearing_deg": 0.0,
        "steps": 9, "step_m": 5.0}, ctx)
    assert result.ok and result.payload["step_m"] == 15.0
    assert len(result.payload["points"]) == 4
    assert result.payload["count"] == 1
    assert "errors" in result.payload


def test_prepare_match_query_clean_returns_original(tmp_path: Path) -> None:
    clean = tmp_path / "clean.png"
    Image.new("RGB", (300, 200), (90, 110, 100)).save(clean)
    returned = mask_mod.prepare_match_query(clean, tmp_path / "out")
    assert returned == clean
    assert not (tmp_path / "out" / "masked_query.png").exists()


def test_prepare_match_query_never_masks_over_75_percent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (200, 100), (200, 200, 200)).save(image)
    monkeypatch.setattr(mask_mod, "_person_box", lambda _img: mask_mod.MaskBox(0, 0, 200, 100))
    assert mask_mod.prepare_match_query(image, tmp_path / "out") == image

    monkeypatch.setattr(mask_mod, "_person_box", lambda _img: mask_mod.MaskBox(0, 0, 200, 40))
    monkeypatch.setattr(mask_mod, "_caption_boxes", lambda _img: [mask_mod.MaskBox(0, 50, 200, 95)])
    masked = mask_mod.prepare_match_query(image, tmp_path / "out2")
    array = cv2.imread(str(masked))
    gray = np.all(array == mask_mod.NEUTRAL_GRAY, axis=2)
    assert gray.mean() <= mask_mod.MAX_MASK_FRACTION
    assert gray.mean() > 0.0


def test_run_match_masks_query_only_after_self_guard(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    street = ctx.out_dir / "street"
    street.mkdir()
    candidate = street / "ggpht_0.jpg"
    Image.new("RGB", (40, 30), (10, 20, 30)).save(candidate)
    masked = ctx.out_dir / "masked_query.png"
    Image.new("RGB", (40, 30), (128, 128, 128)).save(masked)
    seen: list[tuple[Path, list[str]]] = []
    mask_calls: list[tuple[Path, bool]] = []

    def fake_mask(query: Path, out_dir: Path, auto_mask: bool = True) -> Path:
        mask_calls.append((query, auto_mask))
        return masked

    def fake_rank(query: Path, images: list[str], timeout: float = 0) -> list[dict]:
        seen.append((query, list(images)))
        return [{"path": images[0], "decision": "LOCK", "inliers": 30}]

    monkeypatch.setattr(visual, "prepare_match_query", fake_mask)
    monkeypatch.setattr(visual.match, "rank_candidates", fake_rank)
    result = dispatch("match", {"query_image": "query",
                                "candidate_images": [str(candidate)],
                                "candidate_id": "h01"}, ctx)
    assert result.ok
    assert seen == [(masked, [str(candidate)])]
    assert mask_calls == [(ctx.query_image.resolve(), True)]

    blocked = dispatch("match", {
        "query_image": "query",
        "candidate_images": [str(ctx.query_image)],
        "candidate_id": "h01"}, ctx)
    assert not blocked.ok
    assert blocked.payload["error"] == visual.SELF_MATCH_ERROR
    assert len(seen) == 1 and len(mask_calls) == 1


def _write_frames(root: Path, count: int = 6) -> tuple[Path, ...]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    paths = []
    for index in range(count):
        noise = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        if index in {2, 5}:
            noise = cv2.GaussianBlur(noise, (9, 9), 0)
        path = root / f"frame_{index:05d}.png"
        cv2.imwrite(str(path), noise)
        paths.append(path)
    return tuple(paths)


def test_video_keyframes_2x2_sheet_and_sharpest_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    frames = _write_frames(tmp_path / "raw")
    monkeypatch.setattr(media_mod.video, "extract_frames", lambda *_a, **_k: frames)
    info = media_mod.prepare_media(clip, tmp_path / "out")
    assert info.kind == "video" and len(info.frames) == 4
    assert all(Path(path).is_file() for path in info.frames)
    scores = [media_mod._frame_score(Path(p)).score for p in info.frames]
    assert info.query_image == info.frames[int(np.argmax(scores))]
    sheet = Path(info.contact_sheet)
    assert sheet.name == "video_keyframes_sheet.png" and sheet.is_file()
    with Image.open(sheet) as opened:
        assert opened.size == (960, 640)


def test_video_keyframes_skip_corrupt_and_fail_when_all_bad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"fake")
    frames = list(_write_frames(tmp_path / "raw"))
    bad = tmp_path / "raw" / "bad.png"
    bad.write_bytes(b"not a frame")
    monkeypatch.setattr(media_mod.video, "extract_frames",
                        lambda *_a, **_k: tuple(frames[:5] + [bad]))
    info = media_mod.prepare_media(clip, tmp_path / "out")
    assert len(info.frames) == 4 and all(Path(p).is_file() for p in info.frames)

    monkeypatch.setattr(media_mod.video, "extract_frames",
                        lambda *_a, **_k: (bad,))
    with pytest.raises(video.VideoError, match="no usable video frame"):
        media_mod.prepare_media(clip, tmp_path / "out2")
