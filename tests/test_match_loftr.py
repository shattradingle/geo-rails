"""TDD tests for geo_rails.match_loftr (dense LoFTR RANSAC fallback + spread gating)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from geo_rails import match_lg, match_loftr


def _write_img(path: Path, seed: int = 1, bright: int = 120) -> Path:
    rng = np.random.default_rng(seed)
    arr = np.clip(rng.integers(bright - 30, bright + 30, size=(240, 320, 3)), 0, 255).astype(np.uint8)
    cv2.imwrite(str(path), arr)
    return path


def test_ransac_with_spread_rejects_clustered_texture_matches() -> None:
    # 30 matches all cramped inside a 15x15 pixel corner -> must be rejected as repetitive texture!
    rng = np.random.default_rng(5)
    kp0 = rng.uniform(10, 25, size=(30, 2)).astype(np.float32)
    kp1 = kp0 + np.array([2.0, 3.0], dtype=np.float32)
    assert match_loftr._verified_inliers(kp0, kp1, (240, 320)) == 0

    # 30 matches spread across the full facade -> accepted!
    kp0_wide = rng.uniform([20, 20], [300, 220], size=(30, 2)).astype(np.float32)
    kp1_wide = kp0_wide + np.array([5.0, -4.0], dtype=np.float32)
    assert match_loftr._verified_inliers(kp0_wide, kp1_wide, (240, 320)) >= 25


def test_run_worker_filters_low_confidence_matches(tmp_path: Path) -> None:
    target = _write_img(tmp_path / "t.jpg", seed=1)
    cand = _write_img(tmp_path / "c.jpg", seed=2)
    rng = np.random.default_rng(9)
    kp0 = rng.uniform([20, 20], [300, 220], size=(40, 2)).astype(np.float32)
    kp1 = kp0 + np.array([3.0, 2.0], dtype=np.float32)
    conf = np.concatenate([np.full(25, 0.85, dtype=np.float32), np.full(15, 0.30, dtype=np.float32)])

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    def fake_matcher(inp):
        return {
            "keypoints0": _FakeTensor(kp0),
            "keypoints1": _FakeTensor(kp1),
            "confidence": _FakeTensor(conf),
        }

    out = match_loftr.run_worker(target, [cand], matcher=fake_matcher, conf_min=0.70, _tensor_fn=lambda g: g)
    rows = out["results"]
    assert len(rows) == 1
    assert rows[0]["matches"] == 25
    assert rows[0]["inliers"] >= 20


def test_match_lightglue_triggers_loftr_on_dark_gray_zone_and_keeps_max(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dark_q = _write_img(tmp_path / "dark.jpg", seed=1, bright=45)
    c1 = _write_img(tmp_path / "c1.jpg", seed=2, bright=140)
    monkeypatch.setattr(
        match_lg, "_run_raw_lightglue",
        lambda *a, **kw: [match_lg.LightGlueMatch(str(c1), 10, 6)],
    )
    monkeypatch.setattr(
        match_loftr, "match_loftr",
        lambda *a, **kw: [match_lg.LightGlueMatch(str(c1), 24, 19)],
    )
    res = match_lg.match_lightglue(dark_q, [c1], dense_fallback=True)
    assert len(res) == 1
    assert res[0].inliers == 19
