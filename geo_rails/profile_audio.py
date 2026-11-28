"""Read the tt-profile store and measure one clip's audio (speech vs ambience)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Profile:
    handle: str
    nickname: str
    signature: str
    followers: int
    following: int
    hearts: int
    videos: int
    bio_link: str


@dataclass(frozen=True)
class Item:
    id: str
    kind: str
    author: str
    create_time: int
    caption: str
    sound_title: str
    sound_artist: str
    transcript: str
    ocr_text: str


@dataclass(frozen=True)
class AudioStats:
    duration_s: float
    rms_dbfs: float
    peak_dbfs: float
    centroid_hz: float
    low_band_ratio: float
    mid_band_ratio: float
    high_band_ratio: float
    silence_ratio: float


@dataclass(frozen=True)
class Transcript:
    language: str
    duration_s: float
    text: str


def _int(value: object, field: str) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"bad integer for {field}: {value!r}") from exc


def _text(value: object) -> str:
    return "" if value is None else str(value)


def read_store(db_path: Path) -> tuple[Profile, list[Item]]:
    if not db_path.is_file():
        raise FileNotFoundError(f"no store: {db_path}")
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        meta = conn.execute("select * from profile_meta limit 1").fetchone()
        if meta is None:
            raise ValueError("profile_meta is empty")
        profile = Profile(
            handle=_text(meta["handle"]),
            nickname=_text(meta["nickname"]),
            signature=_text(meta["signature"]),
            followers=_int(meta["follower_count"], "follower_count"),
            following=_int(meta["following_count"], "following_count"),
            hearts=_int(meta["heart_count"], "heart_count"),
            videos=_int(meta["video_count"], "video_count"),
            bio_link=_text(meta["bio_link"]),
        )
        items = [
            Item(
                id=_text(r["id"]),
                kind=_text(r["kind"]),
                author=_text(r["author"]),
                create_time=_int(r["create_time"], "create_time"),
                caption=_text(r["caption"]),
                sound_title=_text(r["sound_title"]),
                sound_artist=_text(r["sound_artist"]),
                transcript=_text(r["transcript"]),
                ocr_text=_text(r["ocr_text"]),
            )
            for r in conn.execute("select * from items order by create_time desc")
        ]
    finally:
        conn.close()
    return profile, items


def decode_audio(src: Path, dst: Path, timeout: float = 60.0) -> None:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            "16000",
            str(dst),
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg rc={proc.returncode}: {proc.stderr.strip()[-300:]}")


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as fh:
        if fh.getsampwidth() != 2:
            raise ValueError(f"expected 16-bit wav, got {fh.getsampwidth() * 8}-bit")
        sr = fh.getframerate()
        samples = np.frombuffer(fh.readframes(fh.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768.0, sr


def audio_stats(audio: np.ndarray, sr: int) -> AudioStats:
    if audio.size == 0 or sr <= 0:
        raise ValueError("empty audio")
    rms = float(np.sqrt(np.mean(audio**2)))
    peak = float(np.max(np.abs(audio)))
    rms_dbfs = 20 * np.log10(max(rms, 1e-9))
    peak_dbfs = 20 * np.log10(max(peak, 1e-9))
    spec = np.abs(np.fft.rfft(audio * np.hanning(audio.size)))
    freqs = np.fft.rfftfreq(audio.size, 1 / sr)
    energy = float(np.sum(spec**2)) + 1e-12
    centroid = float(np.sum(freqs * spec**2) / energy)
    low = float(np.sum(spec[freqs < 300] ** 2) / energy)
    mid = float(np.sum(spec[(freqs >= 300) & (freqs < 3000)] ** 2) / energy)
    high = float(np.sum(spec[freqs >= 3000] ** 2) / energy)
    frame = max(int(sr * 0.05), 1)
    frames = np.array(
        [
            np.sqrt(np.mean(audio[i : i + frame] ** 2))
            for i in range(0, audio.size - frame, frame)
        ]
    )
    threshold = 10 ** (-45 / 20)  # -45 dBFS as "near silent"
    silence = float(np.mean(frames < threshold)) if frames.size else 1.0
    return AudioStats(
        duration_s=audio.size / sr,
        rms_dbfs=round(rms_dbfs, 2),
        peak_dbfs=round(peak_dbfs, 2),
        centroid_hz=round(centroid, 1),
        low_band_ratio=round(low, 3),
        mid_band_ratio=round(mid, 3),
        high_band_ratio=round(high, 3),
        silence_ratio=round(silence, 3),
    )


def transcribe(audio: np.ndarray, sr: int, model_name: str = "base.en") -> Transcript:
    from faster_whisper import WhisperModel

    if sr != 16000:
        raise ValueError("whisper needs 16 kHz mono")
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio, vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return Transcript(
        language=info.language, duration_s=round(info.duration, 2), text=text
    )


def analyse_clip(src: Path, timeout: float = 60.0) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "clip.wav"
        decode_audio(src, wav, timeout=timeout)
        audio, sr = read_wav(wav)
        stats = audio_stats(audio, sr)
        tr = transcribe(audio, sr)
    return {
        "file": str(src),
        "audio": stats.__dict__,
        "transcript": tr.__dict__,
        "speech_detected": bool(tr.text),
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        raise SystemExit("usage: profile_audio.py <store.db> [clip.wav]")
    profile, items = read_store(Path(sys.argv[1]).expanduser())
    print(json.dumps(profile.__dict__, indent=2))
    for it in items[:5]:
        print(json.dumps(it.__dict__))
    if len(sys.argv) > 2:
        print(json.dumps(analyse_clip(Path(sys.argv[2])), indent=2))
