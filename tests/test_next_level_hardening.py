"""Hardening regression tests for next-level geolocation modules (17 edge/concurrency fixes)."""

from __future__ import annotations

import builtins
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from PIL import Image

from geo_rails import (
    _detective_gate as gate,
)
from geo_rails import (
    _detective_guard as guard,
)
from geo_rails import (
    _detective_prompt as prompt,
)
from geo_rails import (
    _detective_tools as tools,
)
from geo_rails import (
    _detective_tools_advanced as adv,
)
from geo_rails import (
    _detective_tools_base as base,
)
from geo_rails import (
    doc_exhaust,
    global_street,
    lidar_skyline,
    match_lg,
    match_loftr,
    multi_frame,
    night_audio,
    rectify,
    street_api,
)
from geo_rails.board import Board


def test_global_street_and_street_api_validation_and_zero_coords(tmp_path: Path) -> None:
    with pytest.raises(TypeError):
        street_api.fetch_street_views(True, 0.0, tmp_path)
    with pytest.raises(ValueError):
        global_street.fetch_provider_views("streetside", 51.5, -0.1, tmp_path, headings=(float("nan"),))
    with pytest.raises(ValueError):
        global_street.fetch_provider_views("streetside", 51.5, -0.1, tmp_path, fov=0.0)
    with pytest.raises(ValueError):
        global_street.fetch_provider_views("streetside", 51.5, -0.1, tmp_path, pitch=float("nan"))

    # List ["auto"] triggers regional routing just like ("auto",)
    called: list[str] = []
    with patch.object(street_api, "_dispatch_source", side_effect=lambda src, *a, **kw: called.append(src) or []):
        street_api.fetch_street_views(51.5, 0.0, tmp_path, sources=["auto"])
    assert "streetside" in called and "gsv" in called

    # Greenwich lon=0.0 is preserved, not overwritten by query lon
    fake_pano = SimpleNamespace(lat=51.4778, lon=0.0, id="p0", date=SimpleNamespace(year=2024, month=5))
    tex = Image.fromarray(np.random.default_rng(7).integers(0, 255, (256, 256, 3), dtype=np.uint8))
    views = global_street._save_cubemap_faces([tex], "streetside", fake_pano, tmp_path, (0.0,), (51.48, -0.05))
    assert views and views[0]["lon"] == 0.0

    # Historical selection prefers distinct years, then fills overflow from remaining captures
    hist = [
        SimpleNamespace(id="a", date=SimpleNamespace(year=2024, month=6)),
        SimpleNamespace(id="b", date=SimpleNamespace(year=2024, month=1)),
        SimpleNamespace(id="c", date=SimpleNamespace(year=2019, month=3)),
        SimpleNamespace(id=None, date=SimpleNamespace(year=2015, month=2)),
    ]
    picked = global_street._select_historical(hist, 3, True)
    assert [p.id for p in picked] == ["b", "c", "a"]


def _tilted_facade() -> np.ndarray:
    img = np.full((480, 480, 3), (155, 95, 75), dtype=np.uint8)
    for x in range(40, 460, 60):
        cv2.rectangle(img, (x, 20), (x + 28, 460), (35, 35, 40), -1)
        cv2.rectangle(img, (x, 20), (x + 28, 460), (225, 220, 210), 2)
    for y in range(40, 460, 80):
        cv2.line(img, (10, y), (470, y), (220, 215, 205), 3)
    src = np.float32([[0, 0], [480, 0], [480, 480], [0, 480]])
    dst = np.float32([[96, 0], [384, 0], [480, 480], [0, 480]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (480, 480), borderValue=(20, 20, 25))


def test_rectify_singular_vp_and_imwrite_failure(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        rectify._rectify_homography(200.0, 200.0, 400, 400)

    src = tmp_path / "tilt.jpg"
    cv2.imwrite(str(src), _tilted_facade())
    with patch.object(cv2, "imwrite", return_value=False):
        res = rectify.rectify_facade(src, tmp_path / "out.jpg")
    assert res["rectified"] is False and res["reason"] == "write_failed"


def test_match_loftr_small_image_path_norm_and_daemon_wire(tmp_path: Path) -> None:
    tiny = tmp_path / "tiny.png"
    cv2.imwrite(str(tiny), np.zeros((5, 5), dtype=np.uint8))
    with pytest.raises(OSError):
        match_loftr._load_gray(tiny)

    q = tmp_path / "dark.jpg"
    c = tmp_path / "cand.jpg"
    cv2.imwrite(str(q), np.full((64, 64, 3), 20, dtype=np.uint8))
    cv2.imwrite(str(c), np.full((64, 64, 3), 25, dtype=np.uint8))

    # Daemon fast path called first when python_exe is None
    with patch("geo_rails._aidet_client.call_aidet", return_value={"results": [{"path": str(c), "matches": 40, "inliers": 32, "error": None}]}):
        rows = match_loftr.match_loftr(q, [c])
    assert len(rows) == 1 and rows[0].inliers == 32

    # dense_rescue matches resolved path even if sparse row used relative path
    rel_c = str(tmp_path / "." / "cand.jpg")
    sparse = [match_lg.LightGlueMatch(rel_c, 10, 4)]
    with patch.object(match_loftr, "match_loftr", return_value=[match_lg.LightGlueMatch(str(c.resolve()), 50, 28)]):
        merged = match_loftr.dense_rescue(q, sparse)
    assert merged[0].inliers == 28 and merged[0].path == rel_c


def test_multi_frame_lidar_night_audio_and_doc_exhaust_edge_guards(tmp_path: Path) -> None:
    # multi_frame NaN/bool/max_clusters/string timestamp
    frames = [
        multi_frame.FrameHypotheses("f1", "10.0", [{"lat": 51.5, "lon": -0.1, "score": 0.9}]),  # type: ignore[arg-type]
        multi_frame.FrameHypotheses("f2", "40.0", [{"lat": 51.5002, "lon": -0.1001, "score": 0.8}]),  # type: ignore[arg-type]
    ]
    with pytest.raises(ValueError):
        multi_frame.intersect_frame_candidates(frames, max_speed_mps=float("nan"))
    with pytest.raises(ValueError):
        multi_frame.intersect_frame_candidates(frames, max_speed_mps=True)
    assert multi_frame.intersect_frame_candidates(frames, max_clusters=0)["count"] == 0
    assert multi_frame.intersect_frame_candidates(frames)["count"] == 1

    # lidar_skyline bad raycast params + missing pyproj -> RuntimeError
    dsm = np.full((11, 11), 10.0, dtype=np.float32)
    with pytest.raises(ValueError):
        lidar_skyline.raycast_urban_skyline(dsm, pixel_m=0.0)
    with pytest.raises(ValueError):
        lidar_skyline.raycast_urban_skyline(dsm, eye_height_m=float("nan"))

    real_import = builtins.__import__
    def block_pyproj(name, *a, **kw):
        if name == "pyproj":
            raise ImportError("no pyproj")
        return real_import(name, *a, **kw)
    with patch.object(builtins, "__import__", side_effect=block_pyproj):
        with pytest.raises(RuntimeError):
            lidar_skyline._wgs84_to_bng(51.5, -0.1)

    # night_audio NaN + 3D + missing faster_whisper -> RuntimeError
    noisy = np.full((2, 2, 1024), np.nan, dtype=np.float32)
    hum = night_audio.detect_audio_mains_hum(noisy, 8000)
    assert hum["mains_hz"] is None and hum["snr"] == 0.0

    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    with patch("geo_rails.night_audio.profile_audio.decode_audio", return_value=None), \
         patch("geo_rails.night_audio.profile_audio.read_wav", return_value=(np.zeros(8000, dtype=np.float32), 8000)), \
         patch("geo_rails.night_audio.profile_audio.audio_stats", return_value=SimpleNamespace(duration_s=1.0, rms_db=-20.0)), \
         patch("geo_rails.night_audio.profile_audio.transcribe", side_effect=ImportError("no faster_whisper")):
        with pytest.raises(RuntimeError):
            night_audio.analyze_clip_cues(wav, run_whisper=True)

    # doc_exhaust malformed JSON + max_photos=0 short-circuit
    bad_resp = SimpleNamespace(status_code=200, content=b"{}", raise_for_status=lambda: None, json=lambda: {"query": "oops"})
    sess = SimpleNamespace(get=lambda *a, **kw: bad_resp)
    assert doc_exhaust.query_global_heritage(48.85, 2.35, session=sess) == []

    called: list[int] = []
    with patch("geo_rails.planning_photos.search_planit_applications", side_effect=lambda *a, **kw: called.append(1) or []):
        res = doc_exhaust.fetch_lbc_and_appeal_docs(51.5, -0.1, tmp_path, max_photos=0)
    assert res["count"] == 0 and not called


def test_detective_wiring_security_and_parallel_races(tmp_path: Path) -> None:
    # _number rejects NaN
    with pytest.raises(ValueError):
        base._number({"lat": float("nan")}, "lat", lo=-90.0, hi=90.0)

    # compact_result preserves lidar_skyline match & rectify_crop reason
    c_lidar = prompt.compact_result({"action": "lidar_skyline", "ok": True, "sky_view_factor": 0.3, "match": {"bearing_deg": 90.0}})
    c_rect = prompt.compact_result({"action": "rectify_crop", "ok": True, "rectified": False, "reason": "warp_not_better", "before_dev_deg": 10.0})
    assert c_lidar["match"]["bearing_deg"] == 90.0
    assert c_rect["reason"] == "warp_not_better" and c_rect["before_dev_deg"] == 10.0

    # proof gate requires a passing geometric match (street existence alone never confirms)
    board = Board(tmp_path / "b.json")
    board.add_candidate("h01", "Test", 51.5, -0.1, probability_share=1.0, covers="Test")
    for act in ("gsv_history", "doc_exhaust"):
        trace = [
            {"action": "nominatim", "ok": True, "args": {}, "result": {"candidates": [{"candidate_id": "h01", "lat": 51.5, "lon": -0.1}]}},
            {"action": act, "ok": True, "args": {}, "result": {"candidate_id": "h01", "count": 2}},
        ]
        assert gate.enforce_proof_gate(board, trace, "h01", "CONFIRMED")["tier"] == "RING"
        with_match = [*trace, {"action": "match", "ok": True, "args": {"candidate_id": "h01"}, "result": {"inliers": 28, "decision": "STRONG", "vpr_sim": 0.72}}]
        assert gate.enforce_proof_gate(board, with_match, "h01", "CONFIRMED")["tier"] == "RING"
        assert act in guard.DEDUPE_ACTIONS

    # audio_night_cues rejects arbitrary path outside out_dir / query parent
    q = tmp_path / "q.jpg"
    cv2.imwrite(str(q), np.zeros((32, 32, 3), dtype=np.uint8))
    ctx = base.ToolContext(q, tmp_path, board)
    denied = tools.dispatch("audio_night_cues", {"media_path": "/etc/passwd"}, ctx)
    assert not denied.ok and "workspace" in (denied.error or "")

    # Parallel doc_exhaust calls produce unique image paths & unique contact sheets
    barrier = threading.Barrier(2)
    orig_next_seq = adv.next_seq

    def synced_seq(out_dir, prefix):
        s = orig_next_seq(out_dir, prefix)
        barrier.wait(timeout=3.0)
        return s

    def fake_fetch(lat, lon, stage, **kw):
        p = Path(stage) / "lbc_0_0_00.jpg"
        cv2.imwrite(str(p), np.full((48, 48, 3), 120, dtype=np.uint8))
        return {"views": [{"source": "doc_exhaust", "path": str(p), "lat": lat, "lon": lon, "status": "ok"}], "count": 1, "sightlines": [], "errors": {}}

    with patch.object(adv, "next_seq", side_effect=synced_seq), \
         patch.object(doc_exhaust, "fetch_lbc_and_appeal_docs", side_effect=fake_fetch):
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(adv.run_doc_exhaust, {"lat": 51.51, "lon": -0.1}, ctx)
            f2 = pool.submit(adv.run_doc_exhaust, {"lat": 51.49, "lon": -0.1}, ctx)
            r1, r2 = f1.result(), f2.result()
    assert r1.payload["view_paths"][0] != r2.payload["view_paths"][0]
    assert r1.artifacts != r2.artifacts

    # Parallel rectify_crop calls produce distinct rectified output paths
    cv2.imwrite(str(q), _tilted_facade())
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(adv.run_rectify_crop, {"image": "query"}, ctx)
        f2 = pool.submit(adv.run_rectify_crop, {"image": "query"}, ctx)
        rr1, rr2 = f1.result(), f2.result()
    assert rr1.payload["rectified"] and rr2.payload["rectified"]
    assert rr1.payload["path"] != rr2.payload["path"]
