import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from geo_rails import plonk

AIDET = Path.home() / ".venvs/aidet/bin/python"
_STREETCLIP_CACHE = (
    Path.home() / ".cache/huggingface/hub/models--geolocal--StreetCLIP/snapshots"
)


def _clip_processor_cached() -> bool:
    return _STREETCLIP_CACHE.is_dir() and any(
        (snapshot / "preprocessor_config.json").is_file()
        for snapshot in _STREETCLIP_CACHE.iterdir()
        if snapshot.is_dir()
    )


def test_clip_processor_guard_missing_cache(tmp_path, monkeypatch):
    module = sys.modules[__name__]
    monkeypatch.setattr(module, "_STREETCLIP_CACHE", tmp_path / "missing")
    assert module._clip_processor_cached() is False


def test_clip_processor_guard_detects_snapshot(tmp_path, monkeypatch):
    module = sys.modules[__name__]
    snapshots = tmp_path / "snapshots"
    (snapshots / "abc").mkdir(parents=True)
    (snapshots / "abc" / "preprocessor_config.json").write_text("{}")
    monkeypatch.setattr(module, "_STREETCLIP_CACHE", snapshots)
    assert module._clip_processor_cached() is True


def _sphere(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)


def test_sphere_projection_and_latlon_roundtrip():
    lat = np.array([51.5, -33.9, 0.0, 78.2])
    lon = np.array([-0.12, 18.4, 179.9, -120.0])
    points = _sphere(lat, lon)
    got = plonk.sample_to_latlon(points * 3.0)
    assert np.allclose(got[:, 0], lat, atol=1e-9)
    assert np.allclose(got[:, 1], lon, atol=1e-9)
    assert np.allclose(np.linalg.norm(plonk.project_sphere(points * 7), axis=1), 1.0)


def test_euler_step_stays_on_sphere_and_is_identity_at_zero_dt():
    points = plonk.project_sphere(np.random.default_rng(3).normal(size=(16, 3)))
    velocity = np.random.default_rng(4).normal(size=(16, 3))
    moved = plonk.euler_step(points, velocity, 0.05)
    assert np.allclose(np.linalg.norm(moved, axis=1), 1.0)
    assert not np.allclose(moved, points)
    assert np.allclose(plonk.euler_step(points, velocity, 0.0), points)


def test_euler_step_rejects_bad_input():
    with pytest.raises(ValueError):
        plonk.project_sphere(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        plonk.project_sphere(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        plonk.euler_step(np.ones((2, 3)), np.ones((2, 2)), 0.1)
    with pytest.raises(ValueError):
        plonk.euler_step(np.ones((2, 3)), np.ones((2, 3)), math.nan)


def test_scheduler_ramps_from_zero_to_one():
    gammas = plonk.scheduler_gammas(32)
    assert gammas.shape == (33,)
    assert gammas[0] < 1e-6
    assert gammas[-1] == pytest.approx(1.0, abs=1e-3)
    assert np.all(np.diff(gammas) > 0)
    with pytest.raises(ValueError):
        plonk.scheduler_gammas(1)


def test_hotspot_clustering_reuses_geoclip_on_sphere_samples():
    london = _sphere(np.full(40, 51.5), np.full(40, -0.1) + np.linspace(-0.3, 0.3, 40))
    tokyo = _sphere(np.full(20, 35.68), np.full(20, 139.7))
    samples = plonk.sample_to_latlon(np.vstack([london, tokyo]))
    weights = np.full(len(samples), 1 / len(samples))
    hotspots = plonk.cluster_hotspots(samples, weights, radius_km=100, top_k=3)
    assert len(hotspots) == 2
    assert hotspots[0].lat == pytest.approx(51.5, abs=0.3)
    assert hotspots[0].count == 40
    assert hotspots[1].lat == pytest.approx(35.68, abs=0.2)


def test_parse_worker_accepts_valid_and_rejects_malformed():
    good = json.dumps({"backend": "x", "latency_s": 1.5,
                       "samples": [[51.5, -0.1], [35.7, 139.7]]})
    samples, backend, latency = plonk._parse_worker(good)
    assert samples.shape == (2, 2) and backend == "x" and latency == 1.5
    for bad in ("", "{nope", json.dumps({"samples": []}),
                json.dumps({"samples": [[91, 0]]}),
                json.dumps({"samples": [["a", "b"]]}),
                json.dumps({"samples": [[1, 2]], "latency_s": True})):
        with pytest.raises((ValueError, TypeError)):
            plonk._parse_worker(bad)


def test_ensure_weights_uses_env_dir_and_atomic_download(tmp_path, monkeypatch):
    monkeypatch.setenv("GEO_RAILS_PLONK_DIR", str(tmp_path))
    assert plonk.cache_dir() == tmp_path

    def fake_download(name, dest, root, timeout):
        assert timeout == 5
        (root / name).write_bytes(b"x")

    monkeypatch.setattr(plonk, "_download", fake_download)
    root = plonk.ensure_weights(timeout=5)
    assert root == tmp_path
    assert all((tmp_path / name).is_file() for name in plonk.PLONK_WEIGHTS)


def test_ensure_weights_ignores_empty_cache_file(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(plonk, "_download", lambda n, d, r, t: calls.append(n))
    (tmp_path / "config.json").write_bytes(b"")
    plonk.ensure_weights(tmp_path, timeout=5)
    assert "config.json" in calls and "model.safetensors" in calls


def test_predict_plonk_rejects_bad_arguments(tmp_path):
    image = tmp_path / "x.png"
    image.write_bytes(b"")
    with pytest.raises(FileNotFoundError):
        plonk.predict_plonk(tmp_path / "missing.png")
    with pytest.raises(ValueError):
        plonk.predict_plonk(image, num_samples=0)
    with pytest.raises(ValueError):
        plonk.predict_plonk(image, radius_km=0)


@pytest.mark.skipif(
    not (
        AIDET.is_file()
        and (Path.home() / ".cache/geo_rails/plonk/model.safetensors").is_file()
        and _clip_processor_cached()
    ),
    reason="PLONK weights/aidet/StreetCLIP cache incomplete; offline test skips live smoke",
)
def test_live_smoke_if_weights_cached(tmp_path):
    import cv2

    image = tmp_path / "scene.jpg"
    cv2.imwrite(str(image), np.full((224, 224, 3), 128, dtype=np.uint8))
    result = plonk.predict_plonk(image, num_samples=8, num_steps=4, top_k=2)
    assert result.samples.shape == (8, 2)
    assert len(result.hotspots) >= 1
