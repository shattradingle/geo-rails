from pathlib import Path

import cv2
import numpy as np
import pytest

from geo_rails import crops, video


def make_clip(path, frames=8, fps=1.0, blur_every_other=True):
    height, width = 180, 240
    rng = np.random.default_rng(11)
    base = rng.integers(0, 255, (height, width, 3), dtype=np.uint8)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = base.copy()
            if blur_every_other and index % 2 == 0:
                frame = cv2.GaussianBlur(frame, (15, 15), 0)
            cv2.rectangle(frame, (90, 70), (150, 175), (15, 15, 15), -1)
            writer.write(frame)
    finally:
        writer.release()
    assert path.is_file() and path.stat().st_size > 0


@pytest.fixture()
def fake_model(monkeypatch):
    monkeypatch.setattr(video, "_load_session", lambda _onnx: object())
    monkeypatch.setattr(
        video,
        "_person_box",
        lambda _session, image: crops.BBox(90, 70, 150, image.shape[0]),
    )


def test_probe_streams_reports_video_and_no_audio(tmp_path):
    clip = tmp_path / "clip.mp4"
    make_clip(clip)
    info = video.probe_streams(clip)
    assert info.has_video and not info.has_audio
    assert info.duration_s and info.duration_s > 1.0


def test_probe_streams_rejects_bad_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        video.probe_streams(tmp_path / "missing.mp4")
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(video.VideoError):
        video.probe_streams(bad)


def test_extract_frames_and_validate_fps(tmp_path):
    clip = tmp_path / "clip.mp4"
    make_clip(clip)
    frames = video.extract_frames(clip, tmp_path / "frames", fps=1.0)
    assert len(frames) == 8
    with pytest.raises(ValueError):
        video.extract_frames(clip, tmp_path / "x", fps=0)
    with pytest.raises(ValueError):
        video.extract_frames(clip, tmp_path / "x", fps=11)


def test_extract_best_frames_beats_median_and_writes_outputs(tmp_path, fake_model):
    clip = tmp_path / "clip.mp4"
    make_clip(clip)
    out = tmp_path / "out"
    payload = video.extract_best_frames(clip, out, top_k=3, fps=1.0)
    assert payload["frames_seen"] == 8
    assert payload["top_k"] == 3
    assert payload["top_mean_score"] > payload["median_score"]
    assert payload["lift_vs_median"] > 1.0
    assert payload["audio"]["status"] == "absent"
    assert len(payload["frames"]) == 3
    assert (out / "frames.json").is_file()
    for frame in payload["frames"]:
        assert frame["person_box"] is not None
        assert frame["outputs"]["masked"].endswith("_masked.png")
        assert Path(frame["outputs"]["masked"]).is_file()
    assert payload["frames"][0]["score"] >= payload["frames"][1]["score"]


def test_masked_panels_skip_impossible_side_panels():
    image = np.full((100, 100, 3), 120, dtype=np.uint8)
    outputs = video._masked_and_panels(image, crops.BBox(5, 10, 95, 90))
    assert set(outputs) == {"masked"}
    no_person = video._masked_and_panels(image, None)
    assert set(no_person) == {"masked"}


def test_score_frames_rejects_empty():
    with pytest.raises(video.VideoError):
        video.score_frames((), object())


def test_score_frame_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        video.score_frame(object(), tmp_path / "missing.jpg")


def test_audio_failure_is_recorded_not_raised(tmp_path, monkeypatch):
    def boom(_src, timeout):
        raise RuntimeError("whisper exploded")

    monkeypatch.setattr(video.profile_audio, "analyse_clip", boom)
    result = video._audio_info(tmp_path / "clip.mp4", True, 5.0)
    assert result["status"] == "error"
    assert "whisper exploded" in result["error"]
    assert video._audio_info(tmp_path / "clip.mp4", False, 5.0) == {"status": "absent"}
