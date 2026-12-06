"""Audio mains-hum/transcript cues and night sky-glow density physics priors."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import profile_audio, scene_cues


def _band_snr(freqs: np.ndarray, psd: np.ndarray, center_hz: float) -> float:
    sig_mask = np.abs(freqs - center_hz) <= 1.2
    bg_mask = (np.abs(freqs - center_hz) >= 3.0) & (np.abs(freqs - center_hz) <= 10.0)
    if not np.any(sig_mask) or not np.any(bg_mask):
        return 0.0
    peak = float(np.max(psd[sig_mask]))
    floor = float(np.median(psd[bg_mask]))
    return peak / max(floor, 1e-12)


def detect_audio_mains_hum(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Detect 50 Hz vs 60 Hz electrical mains hum harmonics in mono PCM audio."""
    if sample_rate < 400 or audio.size < sample_rate:
        return {"mains_hz": None, "snr": 0.0, "snr_50": 0.0, "snr_60": 0.0, "regions": []}
    mono = audio.reshape(audio.shape[0], -1).mean(axis=1) if audio.ndim > 1 else audio.ravel()
    sig = np.nan_to_num(mono.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if float(np.std(sig)) < 1e-12:
        return {"mains_hz": None, "snr": 0.0, "snr_50": 0.0, "snr_60": 0.0, "regions": []}
    sig = sig - float(np.mean(sig))
    win = np.hanning(len(sig))
    spec = np.abs(np.fft.rfft(sig * win)) ** 2
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / sample_rate)
    snr_50 = sum(_band_snr(freqs, spec, f) for f in (50.0, 100.0, 150.0)) / 3.0
    snr_60 = sum(_band_snr(freqs, spec, f) for f in (60.0, 120.0, 180.0)) / 3.0
    best_hz: int | None = None
    best_snr = max(snr_50, snr_60)
    if snr_50 >= 4.0 and snr_50 > snr_60 * 1.35:
        best_hz = 50
    elif snr_60 >= 4.0 and snr_60 > snr_50 * 1.35:
        best_hz = 60
    regions = sorted(scene_cues.INDOOR_CUE_COUNTRIES["mains_hz"].get(str(best_hz), ())) if best_hz else []
    return {
        "mains_hz": best_hz, "snr": round(best_snr, 2),
        "snr_50": round(snr_50, 2), "snr_60": round(snr_60, 2), "regions": regions,
    }


def analyze_clip_cues(media_path: str | Path, *, run_whisper: bool = False) -> dict[str, Any]:
    """Extract mains-hum FFT + optional Whisper transcript from a video or audio clip."""
    src = Path(media_path)
    if not src.is_file():
        raise FileNotFoundError(f"media missing: {src}")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "clip.wav"
        profile_audio.decode_audio(src, wav)
        audio, sr = profile_audio.read_wav(wav)
        stats = profile_audio.audio_stats(audio, sr)
        hum = detect_audio_mains_hum(audio, sr)
        transcript: dict[str, Any] = {}
        if run_whisper:
            try:
                tr = profile_audio.transcribe(audio, sr)
            except ImportError as exc:
                raise RuntimeError(f"Whisper transcription requires faster_whisper: {exc}") from exc
            transcript = {"text": tr.text[:500], "language": tr.language}
    return {
        "duration_s": round(stats.duration_s, 2),
        "rms_db": round(stats.rms_db, 2),
        "mains_hum": hum,
        "transcript": transcript,
    }


def analyze_night_sky(image_path: str | Path) -> dict[str, Any]:
    """Classify night sky-glow chromaticity, star visibility, and urban density bucket."""
    src = Path(image_path)
    if not src.is_file():
        raise FileNotFoundError(f"image missing: {src}")
    bgr = cv2.imread(str(src), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"cannot decode image: {src}")
    h, w = bgr.shape[:2]
    top = bgr[: max(16, int(h * 0.35)), :]
    gray_all = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_top = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
    mean_all = float(gray_all.mean())
    mean_top = float(gray_top.mean())
    is_night = mean_all < 95.0 and mean_top < 115.0
    b_m, g_m, r_m = (float(top[..., i].mean()) for i in (0, 1, 2))
    warm_ratio = r_m / max(b_m, 1.0)
    if warm_ratio >= 1.35:
        cast = "warm_sodium"
    elif b_m / max(r_m, 1.0) >= 1.25:
        cast = "cool_led_or_twilight"
    else:
        cast = "neutral"
    # Detect pinpoint bright stars on dark sky patches (local peak >> blurred background)
    blur = cv2.GaussianBlur(gray_top, (9, 9), 0)
    diff = gray_top.astype(np.int16) - blur.astype(np.int16)
    star_mask = (diff > 60) & (blur < 35)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(star_mask.astype(np.uint8))
    stars = sum(1 for i in range(1, num_labels) if 1 <= int(stats[i, cv2.CC_STAT_AREA]) <= 12)
    if not is_night:
        density = "daylight"
    elif mean_top < 18.0 and (stars >= 3 or mean_top < 12.0):
        density = "rural_dark"
    elif mean_top >= 45.0 or (warm_ratio >= 1.4 and mean_top >= 28.0):
        density = "dense_urban_core"
    else:
        density = "suburban"
    return {
        "is_night": is_night, "mean_luma": round(mean_all, 1), "top_luma": round(mean_top, 1),
        "sky_glow_cast": cast, "warm_ratio": round(warm_ratio, 2),
        "star_point_count": stars, "density_bucket": density,
    }
