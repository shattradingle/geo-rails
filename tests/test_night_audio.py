"""TDD tests for geo_rails.night_audio (50/60Hz audio hum FFT + night sky-glow analysis)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from geo_rails import night_audio


def test_detect_audio_mains_hum_separates_50hz_and_60hz() -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float64) / sr
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.08, size=t.shape)

    sig50 = 0.06 * np.sin(2 * np.pi * 50.0 * t) + 0.04 * np.sin(2 * np.pi * 100.0 * t) + noise
    r50 = night_audio.detect_audio_mains_hum(sig50.astype(np.float32), sr)
    assert r50["mains_hz"] == 50 and r50["snr"] >= 4.0 and "GB" in r50["regions"]

    sig60 = 0.06 * np.sin(2 * np.pi * 60.0 * t) + 0.04 * np.sin(2 * np.pi * 120.0 * t) + noise
    r60 = night_audio.detect_audio_mains_hum(sig60.astype(np.float32), sr)
    assert r60["mains_hz"] == 60 and r60["snr"] >= 4.0 and "US" in r60["regions"]

    r_flat = night_audio.detect_audio_mains_hum(noise.astype(np.float32), sr)
    assert r_flat["mains_hz"] is None


def test_analyze_night_sky_separates_urban_sodium_from_dark_rural(tmp_path: Path) -> None:
    # Urban night shot: warm orange sky-glow top, darker buildings bottom
    urban = np.full((300, 400, 3), (35, 55, 95), dtype=np.uint8)  # BGR warm orange-amber
    urban[120:, :] = (18, 20, 26)
    u_path = tmp_path / "urban_night.jpg"
    cv2.imwrite(str(u_path), urban)
    ru = night_audio.analyze_night_sky(u_path)
    assert ru["is_night"] is True
    assert ru["density_bucket"] in {"dense_urban_core", "suburban"}
    assert ru["sky_glow_cast"] == "warm_sodium"

    # Dark rural sky with tiny bright star dots
    rural = np.full((300, 400, 3), (6, 5, 5), dtype=np.uint8)
    for x in range(20, 380, 45):
        rural[30 + (x % 40), x] = (230, 230, 235)
    r_path = tmp_path / "rural_night.jpg"
    cv2.imwrite(str(r_path), rural)
    rr = night_audio.analyze_night_sky(r_path)
    assert rr["is_night"] is True
    assert rr["density_bucket"] == "rural_dark"
    assert rr["star_point_count"] >= 4
