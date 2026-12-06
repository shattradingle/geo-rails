"""Fail-first tests for scene-rails indoor/off-camera cues merged into geo-rails."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from geo_rails._detective_tools import dispatch
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board
from geo_rails.scene_cues import (
    dewarp_reflection,
    estimate_temporal_flicker,
    indoor_prior_countries,
)


def test_dewarp_reflection_flips_and_enhances_crop(tmp_path: Path) -> None:
    src = tmp_path / "mirror.png"
    img = Image.new("RGB", (200, 100), color=(40, 40, 40))
    draw = ImageDraw.Draw(img)
    # Bright vertical stripe on the LEFT of the crop box [0.0, 0.0, 0.5, 1.0]
    draw.rectangle([10, 10, 25, 90], fill=(220, 220, 220))
    img.save(src)

    out = tmp_path / "dewarped.png"
    res = dewarp_reflection(src, (0.0, 0.0, 0.5, 1.0), out, mirror_flip=True)
    assert out.is_file()
    assert res.mirrored is True
    with Image.open(out) as flipped:
        arr = np.asarray(flipped.convert("L"))
    # After horizontal mirror flip, bright stripe must now be on the RIGHT half
    left_mean = float(arr[:, : arr.shape[1] // 2].mean())
    right_mean = float(arr[:, arr.shape[1] // 2 :].mean())
    assert right_mean > left_mean + 15.0


def test_temporal_flicker_distinguishes_50hz_vs_60hz_at_30fps() -> None:
    # At 30 fps: 100 Hz flicker (50 Hz mains) aliases to |100 - 3*30| = 10 Hz.
    # 120 Hz flicker (60 Hz mains) aliases to 0 Hz (DC), while at 25 fps 120 Hz aliases to 5 Hz.
    t_30 = np.arange(120) / 30.0
    sig_50hz_at_30fps = 128.0 + 18.0 * np.sin(2.0 * np.pi * 100.0 * t_30)
    est_50 = estimate_temporal_flicker(sig_50hz_at_30fps.tolist(), fps=30.0)
    assert est_50.mains_hz == 50
    assert est_50.confidence >= 0.6

    t_25 = np.arange(125) / 25.0
    sig_60hz_at_25fps = 128.0 + 18.0 * np.sin(2.0 * np.pi * 120.0 * t_25)
    est_60 = estimate_temporal_flicker(sig_60hz_at_25fps.tolist(), fps=25.0)
    assert est_60.mains_hz == 60
    assert est_60.confidence >= 0.6

    # Flat constant signal must abstain (None), never guess 50 or 60
    est_flat = estimate_temporal_flicker([128.0] * 120, fps=30.0)
    assert est_flat.mains_hz is None
    assert est_flat.confidence == 0.0


def test_indoor_prior_intersects_socket_mains_and_cockpit() -> None:
    res = indoor_prior_countries(
        {"socket": "type_g", "mains_hz": "50", "cockpit_drive": "rhd", "radiator": "uk_trv_panel"}
    )
    assert "GB" in res.top_countries
    assert "IE" in res.top_countries
    assert "US" not in res.top_countries
    assert res.scores["GB"] > 0.0

    # Contradictory cues must surface conflict instead of silently returning US
    conflict = indoor_prior_countries({"socket": "type_g", "mains_hz": "60"})
    assert conflict.conflicts


def test_detective_dispatch_runs_scene_tools(tmp_path: Path) -> None:
    img_path = tmp_path / "room.png"
    Image.new("RGB", (120, 120), color=(90, 95, 100)).save(img_path)
    board = Board(tmp_path / "board.json")
    ctx = ToolContext(board=board, query_image=img_path, out_dir=tmp_path)

    r_prior = dispatch(
        "indoor_prior",
        {"cues": {"socket": "type_g", "light_switch": "uk_rocker_down_on"}},
        ctx,
    )
    assert r_prior.ok is True
    assert "GB" in r_prior.payload["top_countries"]

    r_dewarp = dispatch(
        "scene_dewarp",
        {"box": [0.1, 0.1, 0.8, 0.8], "label": "glass_sign", "mirror_flip": True},
        ctx,
    )
    assert r_dewarp.ok is True
    assert Path(r_dewarp.payload["image"]).is_file()

    # Second scene_dewarp call must not overwrite the first output file
    r_dewarp2 = dispatch(
        "scene_dewarp",
        {"box": [0.1, 0.1, 0.8, 0.8], "label": "glass_sign", "mirror_flip": True},
        ctx,
    )
    assert r_dewarp2.ok is True
    assert r_dewarp2.payload["image"] != r_dewarp.payload["image"]


def test_scene_cues_rejects_nan_inf_and_dedupes_keys() -> None:
    nan_luma = [128.0] * 40
    nan_luma[5] = float("nan")
    est = estimate_temporal_flicker(nan_luma, fps=29.5)
    assert est.mains_hz is None and est.confidence == 0.0

    inf_luma = [128.0] * 40
    inf_luma[3] = float("inf")
    est_inf = estimate_temporal_flicker(inf_luma, fps=29.5)
    assert est_inf.mains_hz is None and est_inf.confidence == 0.0

    for bad_fps in (float("nan"), float("inf"), 0.0, -30.0):
        try:
            estimate_temporal_flicker([128.0] * 40, fps=bad_fps)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for fps={bad_fps}")

    dedup = indoor_prior_countries({"socket": "type_g", " socket ": "type_a_b"})
    assert dedup.matched_cues == {"socket": "type_a_b"}
    assert max(dedup.scores.values()) == 1.0
