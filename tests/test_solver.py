import json
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import solver


def _png(path: Path, colour=(80, 120, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), colour).save(path)
    return path


def _intake(image: Path) -> dict:
    return {"media": str(image), "image": str(image), "is_video": False,
            "video": None, "audio": None, "ocr": None, "pins": []}


def test_solve_confirmed_writes_atomic_state(tmp_path, monkeypatch):
    image = _png(tmp_path / "target.png")
    match = _png(tmp_path / "street.jpg", (60, 100, 140))
    hotspot = {"lat": 51.5, "lon": -0.12, "probability": 0.9,
               "count": 2, "bbox": (51.0, -1.0, 52.0, 0.0), "top_points": []}
    ranking = [{"path": str(match), "combined_score": 0.91, "inliers": 180,
                "dinov2_sim": 0.88, "backend": "megalo"}]
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: _intake(image))
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: ([hotspot], []))
    monkeypatch.setattr(solver, "_sweep_rank",
                        lambda *a, **k: (ranking, {str(match): "h01"}))
    payload = solver.solve_media(image, tmp_path / "case", run_ocr=False,
                                 run_cues=False, auto_mask=False)
    assert payload["decision"]["tier"] == "CONFIRMED"
    assert payload["final"]["winner"] == "h01"
    assert payload["final"]["lat"] == pytest.approx(51.5)
    saved = json.loads((tmp_path / "case" / "solve.json").read_text())
    assert saved["decision"]["tier"] == "CONFIRMED"
    assert (tmp_path / "case" / "board.json").is_file()
    assert saved["proof_png"] and Path(saved["proof_png"]).is_file()


def test_solve_abstains_and_warns_on_offline_prior(tmp_path, monkeypatch):
    image = _png(tmp_path / "target.png")
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: _intake(image))

    def offline(*args, **kwargs):
        raise RuntimeError("model cache is offline")

    monkeypatch.setattr(solver.geoclip, "predict_geoclip", offline)
    payload = solver.solve_media(
        image, tmp_path / "case", global_model="geoclip", run_ocr=False,
        run_cues=False, run_sweep=False, auto_mask=False)
    assert payload["decision"]["tier"] == "ABSTAIN"
    assert payload["final"]["tier"] == "ABSTAIN"
    assert any(item["stage"] == "geoclip" for item in payload["warnings"])
    assert (tmp_path / "case" / "solve.json").is_file()
    assert (tmp_path / "case" / "board.json").is_file()


def test_solve_video_uses_best_frame_and_audio(tmp_path, monkeypatch):
    media = tmp_path / "clip.mp4"
    media.write_bytes(b"not a real container")
    frame = _png(tmp_path / "frame.png")
    monkeypatch.setattr(
        solver.video, "extract_best_frames",
        lambda *a, **k: {"frames": [{"outputs": {"frame": str(frame)}}],
                         "top_k": 1})
    monkeypatch.setattr(
        solver.profile_audio, "analyse_clip",
        lambda *a, **k: {"speech_detected": True, "transcript": {"text": "hi"}})
    payload = solver.solve_media(
        media, tmp_path / "case", global_model="none", run_ocr=False,
        run_cues=False, run_sweep=False, auto_mask=False)
    assert payload["intake"]["is_video"] is True
    assert payload["image"] == str(frame)
    assert payload["intake"]["video"]["top_k"] == 1
    assert payload["intake"]["audio"]["speech_detected"] is True
    assert (tmp_path / "case" / "solve.json").is_file()


def test_solve_rejects_missing_media(tmp_path):
    with pytest.raises(FileNotFoundError):
        solver.solve_media(tmp_path / "missing.png", tmp_path / "case")


def test_zero_view_candidate_widens_retry_and_warns(tmp_path, monkeypatch):
    image = _png(tmp_path / "target.png")
    calls = []

    def empty(*args, **kwargs):
        calls.append({"radius_m": kwargs.get("radius_m"), "sources": kwargs.get("sources")})
        return []

    monkeypatch.setattr(solver.street_api, "fetch_street_views", empty)
    warnings: list[dict[str, str]] = []
    row = {"id": "h01", "label": "London", "lat": 51.5, "lon": -0.1,
           "probability": 0.8}
    ranking, owner = solver._sweep_rank(
        image, [row], tmp_path, headings=(0,), match_timeout=1.0,
        use_vpr=False, screen_xfeat=False, warnings=warnings)
    assert ranking == [] and owner == {}
    assert [call["radius_m"] for call in calls] == [60.0, 400.0]
    assert "gsv" in calls[1]["sources"] and "lookaround" in calls[1]["sources"] and "panoramax" in calls[1]["sources"]
    assert any("zero street views for candidate h01" in item["error"]
               for item in warnings)


def test_zero_view_retry_uses_widened_views(tmp_path, monkeypatch):
    image = _png(tmp_path / "target.png")
    view = _png(tmp_path / "street.jpg")
    radii = []

    def staged(*args, **kwargs):
        radii.append(kwargs.get("radius_m"))
        if len(radii) == 1:
            return []
        return [{"status": "ok", "path": str(view), "panoid": "p1"}]

    monkeypatch.setattr(solver.street_api, "fetch_street_views", staged)
    monkeypatch.setattr(solver.match, "rank_candidates",
                        lambda *a, **k: [{"path": str(view), "inliers": 30,
                                          "dinov2_sim": 0.7, "combined_score": 0.9}])
    warnings: list[dict[str, str]] = []
    row = {"id": "h01", "label": "London", "lat": 51.5, "lon": -0.1,
           "probability": 0.8}
    ranking, owner = solver._sweep_rank(
        image, [row], tmp_path, headings=(0,), match_timeout=1.0,
        use_vpr=False, screen_xfeat=False, warnings=warnings)
    assert radii == [60.0, 400.0]
    assert ranking and owner[str(view)] == "h01"
    assert warnings == []


def test_default_out_dir_is_per_image_and_stable(tmp_path):
    first = _png(tmp_path / "one.png")
    second = _png(tmp_path / "two.png", (10, 20, 30))
    root = tmp_path / "solve"
    run_dir = solver.default_out_dir(first, root)
    assert run_dir == solver.default_out_dir(first, root)
    assert run_dir != solver.default_out_dir(second, root)
    assert run_dir.parent == root
    stem, _, digest = run_dir.name.partition("_")
    assert stem == "one" and len(digest) == 8


def test_default_out_dir_rejects_missing_media(tmp_path):
    with pytest.raises(FileNotFoundError):
        solver.default_out_dir(tmp_path / "nope.png", tmp_path / "solve")


def test_solve_twice_in_one_dir_resets_board(tmp_path, monkeypatch):
    image = _png(tmp_path / "target.png")
    hotspot = {"lat": 51.5, "lon": -0.12, "probability": 0.9,
               "count": 2, "bbox": (51.0, -1.0, 52.0, 0.0), "top_points": []}
    monkeypatch.setattr(solver, "_intake", lambda *a, **k: _intake(image))
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: ([hotspot], []))
    run = solver.default_out_dir(image, tmp_path / "solve")
    first = solver.solve_media(image, run, run_ocr=False, run_cues=False,
                               run_sweep=False, auto_mask=False)
    second = solver.solve_media(image, run, run_ocr=False, run_cues=False,
                                run_sweep=False, auto_mask=False)
    assert second["decision"]["tier"] == first["decision"]["tier"]
    board_state = json.loads((run / "board.json").read_text())
    assert sorted(board_state["candidates"]) == ["h01"]


def test_two_images_never_share_a_default_run_dir(tmp_path, monkeypatch):
    first = _png(tmp_path / "first.png")
    second = _png(tmp_path / "second.png", (10, 20, 30))
    hotspot = {"lat": 51.5, "lon": -0.12, "probability": 0.9,
               "count": 2, "bbox": (51.0, -1.0, 52.0, 0.0), "top_points": []}

    def intake(media, *a, **k):
        return _intake(Path(media))

    monkeypatch.setattr(solver, "_intake", intake)
    monkeypatch.setattr(solver, "_global_priors", lambda *a, **k: ([hotspot], []))
    for image in (first, second):
        run = solver.default_out_dir(image, tmp_path / "solve")
        payload = solver.solve_media(image, run, run_ocr=False, run_cues=False,
                                     run_sweep=False, auto_mask=False)
        assert payload["out_dir"] == str(run)
