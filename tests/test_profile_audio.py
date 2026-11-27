import sqlite3
import wave

import numpy as np
import pytest

from geo_rails import profile_audio as pa

SCHEMA = """
create table profile_meta(handle, sec_uid, user_id, nickname, signature, follower_count,
  following_count, heart_count, video_count, avatar_url, bio_link, verified,
  private_account, reposts_status, comments_status, raw_json, first_seen, updated_at);
create table items(id, handle, kind, repost_index, author, author_id, author_nickname,
  create_time, caption, duration, play_count, digg_count, comment_count, share_count,
  save_count, sound_id, sound_title, sound_artist, hashtags_json, mentions_json,
  poi_json, cover_url, video_url, music_url, share_url, raw_json, ocr_text, ocr_done,
  ocr_attempts, ocr_error, transcript, transcript_done, transcript_attempts,
  transcript_error, tags_json, first_seen, last_seen);
"""


def _store(tmp_path):
    db = tmp_path / "store.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.execute(
        "insert into profile_meta(handle,nickname,signature,follower_count,following_count,heart_count,video_count,bio_link)"
        " values('h','Nick','',110,3,150,9,'')"
    )
    conn.execute(
        "insert into items(id,kind,author,create_time,caption,sound_title,sound_artist,transcript,ocr_text)"
        " values('1','post','h',100,'cap','original sound','artist','hello','ocr')"
    )
    conn.commit()
    conn.close()
    return db


def test_read_store(tmp_path):
    profile, items = pa.read_store(_store(tmp_path))
    assert profile.handle == "h" and profile.followers == 110
    assert items[0].id == "1" and items[0].transcript == "hello"


def test_read_store_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        pa.read_store(tmp_path / "nope.db")


def test_read_store_empty_meta(tmp_path):
    db = tmp_path / "store.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()
    with pytest.raises(ValueError):
        pa.read_store(db)


def test_audio_stats_tone_and_silence():
    sr = 16000
    t = np.arange(sr) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440 * t)
    stats = pa.audio_stats(tone.astype(np.float32), sr)
    assert abs(stats.centroid_hz - 440) < 60
    assert stats.mid_band_ratio > 0.5
    silent = pa.audio_stats(np.zeros(sr, dtype=np.float32), sr)
    assert silent.silence_ratio == 1.0
    with pytest.raises(ValueError):
        pa.audio_stats(np.array([], dtype=np.float32), sr)


def test_read_wav_rejects_8bit(tmp_path):
    p = tmp_path / "x.wav"
    with wave.open(str(p), "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(1)
        fh.setframerate(16000)
        fh.writeframes(b"\x80" * 10)
    with pytest.raises(ValueError):
        pa.read_wav(p)


def test_decode_audio_missing_source(tmp_path):
    with pytest.raises(RuntimeError):
        pa.decode_audio(tmp_path / "nope.wav", tmp_path / "out.wav")


def test_transcribe_requires_16k():
    with pytest.raises(ValueError):
        pa.transcribe(np.zeros(100, dtype=np.float32), 44100)
