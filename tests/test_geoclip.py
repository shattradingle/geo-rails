import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import requests

from geo_rails import _geoclip_assets, geoclip

ROOT = Path(__file__).resolve().parents[1]
AIDET = Path.home() / ".venvs/aidet/bin/python"


def _payload(**overrides):
    doc = {
        "image": "x.jpg",
        "backend": "in-process",
        "latency_s": 1.234,
        "predictions": [
            {"lat": 51.5, "lon": -0.1, "probability": 0.7},
            {"lat": 35.7, "lon": 139.7, "probability": 0.3},
        ],
        "hotspots": [
            {
                "lat": 51.5,
                "lon": -0.1,
                "probability": 0.7,
                "count": 2,
                "bbox": [51.4, -0.2, 51.6, 0.0],
                "top_points": [
                    {"lat": 51.5, "lon": -0.1, "probability": 0.4}
                ],
            }
        ],
    }
    doc.update(overrides)
    return doc


def test_haversine_london_paris():
    km = geoclip.haversine_km(51.5074, -0.1278, 48.8566, 2.3522)
    assert 330 < km < 360
    assert geoclip.haversine_km(51.5, -0.1, 51.5, -0.1) == 0


def test_single_cluster_probability_and_bbox():
    gps = np.array([[51.50, -0.10], [51.55, -0.15], [51.45, -0.05]])
    weights = np.array([0.5, 0.3, 0.2])
    got = geoclip.cluster_hotspots(gps, weights, radius_km=100)
    assert len(got) == 1
    hotspot = got[0]
    assert hotspot.count == 3
    assert hotspot.probability == pytest.approx(1.0)
    assert hotspot.bbox[0] == pytest.approx(51.45)
    assert hotspot.bbox[2] == pytest.approx(51.55)
    assert [p.probability for p in hotspot.top_points] == [0.5, 0.3, 0.2]
    assert 51.45 <= hotspot.lat <= 51.55


def test_multimodal_europe_vs_asia_split():
    gps = np.array(
        [[51.50, -0.10], [51.55, -0.15], [35.68, 139.70], [35.72, 139.78]]
    )
    weights = np.array([0.4, 0.3, 0.2, 0.1])
    got = geoclip.cluster_hotspots(gps, weights, radius_km=100)
    assert len(got) == 2
    assert got[0].probability == pytest.approx(0.7)
    assert got[1].probability == pytest.approx(0.3)
    assert got[0].lon < 0 < got[1].lon
    assert sum(h.probability for h in got) == pytest.approx(weights.sum())
    assert [h.count for h in got] == [2, 2]


def test_cluster_empty_and_top_k_limit():
    assert geoclip.cluster_hotspots(np.empty((0, 2)), np.empty(0)) == ()
    gps = np.array([[51.5, -0.1], [35.7, 139.7], [40.7, -74.0]])
    weights = np.array([0.5, 0.3, 0.2])
    assert len(geoclip.cluster_hotspots(gps, weights, top_k=2)) == 2


@pytest.mark.parametrize(
    "gps,weights,radius,top_k",
    [
        (np.array([[1.0, 2.0]]), np.array([0.5, 0.5]), 100, 5),
        (np.array([[np.nan, 2.0]]), np.array([0.5]), 100, 5),
        (np.array([[1.0, 2.0]]), np.array([-0.5]), 100, 5),
        (np.array([[91.0, 2.0]]), np.array([0.5]), 100, 5),
        (np.array([[1.0, 2.0]]), np.array([0.5]), 0, 5),
        (np.array([[1.0, 2.0]]), np.array([0.5]), 100, 0),
    ],
)
def test_cluster_rejects_bad_input(gps, weights, radius, top_k):
    with pytest.raises(ValueError):
        geoclip.cluster_hotspots(gps, weights, radius_km=radius, top_k=top_k)


def test_parse_worker_output_roundtrip_and_noise():
    text = "warning line\n" + json.dumps(_payload())
    got = geoclip.parse_worker_output(text)
    assert got.image == "x.jpg"
    assert got.predictions[0].lat == 51.5
    assert got.hotspots[0].bbox == (51.4, -0.2, 51.6, 0.0)
    doc = got.to_dict()
    assert doc["latency_s"] == 1.23
    assert doc["hotspots"][0]["top_points"][0]["lon"] == -0.1


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        json.dumps([]),
        json.dumps(_payload(predictions=[])),
        json.dumps(_payload(predictions=[{"lat": "x", "lon": 0, "probability": 1}])),
        json.dumps(_payload(hotspots=[{"lat": 1, "lon": 2, "probability": 1}])),
    ],
)
def test_parse_worker_output_rejects_malformed(text):
    with pytest.raises((ValueError, TypeError)):
        geoclip.parse_worker_output(text)


def _image(tmp_path):
    src = tmp_path / "img.png"
    src.write_bytes(b"x")
    return src


def _exe(tmp_path):
    exe = tmp_path / "python"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    return exe


def test_predict_subprocess_bridge(tmp_path, monkeypatch):
    src = _image(tmp_path)
    monkeypatch.setattr(geoclip, "_local_stack", lambda: False)
    monkeypatch.setattr(geoclip, "AIDET_PYTHON", _exe(tmp_path))

    def fake_run(cmd, **kwargs):
        assert cmd[1:3] == ["-m", "geo_rails.geoclip"]
        assert cmd[-3] == "--worker"
        assert kwargs["timeout"] == 12
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        return subprocess.CompletedProcess(cmd, 0, json.dumps(_payload()), "")

    monkeypatch.setattr(geoclip.subprocess, "run", fake_run)
    got = geoclip.predict_geoclip(src, top_k=1, timeout=12, force_subprocess=True)
    assert got.backend == "aidet-subprocess"
    assert got.image == "x.jpg"
    assert len(got.predictions) == 1


def test_predict_subprocess_failures(tmp_path, monkeypatch):
    src = _image(tmp_path)
    monkeypatch.setattr(geoclip, "_local_stack", lambda: False)
    monkeypatch.setattr(geoclip, "AIDET_PYTHON", _exe(tmp_path))

    def timeout(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(geoclip.subprocess, "run", timeout)
    with pytest.raises(TimeoutError):
        geoclip.predict_geoclip(src, timeout=1)

    monkeypatch.setattr(
        geoclip.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 2, "", "boom"),
    )
    with pytest.raises(RuntimeError, match="boom"):
        geoclip.predict_geoclip(src, timeout=1)


def test_predict_input_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(geoclip, "_local_stack", lambda: True)
    with pytest.raises(FileNotFoundError):
        geoclip.predict_geoclip(tmp_path / "missing.png")
    src = _image(tmp_path)
    with pytest.raises(ValueError):
        geoclip.predict_geoclip(src, top_k=0)
    with pytest.raises(ValueError):
        geoclip.predict_geoclip(src, radius_km=0)


def test_ensure_weights_skips_existing_files(tmp_path, monkeypatch):
    for name in geoclip.ASSETS:
        (tmp_path / name).write_bytes(b"data")

    def no_network(*_a, **_k):
        raise AssertionError("network used when cache is complete")

    monkeypatch.setattr(
        _geoclip_assets, "requests", type("R", (), {"get": no_network})
    )
    assert geoclip.ensure_weights(tmp_path) == tmp_path


def test_ensure_weights_offline_error_is_clear(tmp_path, monkeypatch):
    def offline(*_a, **_k):
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(_geoclip_assets.requests, "get", offline)
    with pytest.raises(RuntimeError, match="offline"):
        geoclip.ensure_weights(tmp_path)
    assert list(tmp_path.glob("*.part")) == []


def test_ensure_weights_download_is_atomic(tmp_path, monkeypatch):
    calls = []

    class Reply:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def iter_content(self, chunk_size):
            yield b"partial"
            yield b"-complete"

    def get(url, **kwargs):
        calls.append((url, kwargs["timeout"]))
        return Reply()

    monkeypatch.setattr(_geoclip_assets.requests, "get", get)
    root = geoclip.ensure_weights(tmp_path, timeout=7)
    assert len(calls) == len(geoclip.ASSETS)
    assert {t for _, t in calls} == {7}
    assert all((root / name).read_bytes() == b"partial-complete" for name in geoclip.ASSETS)
    assert list(root.glob("*.part")) == []


def test_ensure_weights_http_error_leaves_no_partial(tmp_path, monkeypatch):
    class Reply:
        status_code = 503

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    monkeypatch.setattr(_geoclip_assets.requests, "get", lambda *_a, **_k: Reply())
    with pytest.raises(RuntimeError, match="HTTP 503"):
        geoclip.ensure_weights(tmp_path)
    assert list(tmp_path.glob("*.part")) == []


def test_ensure_weights_rejects_empty_download(tmp_path, monkeypatch):
    class Reply:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def iter_content(self, chunk_size):
            return iter(())

    monkeypatch.setattr(_geoclip_assets.requests, "get", lambda *_a, **_k: Reply())
    with pytest.raises(RuntimeError, match="was empty"):
        geoclip.ensure_weights(tmp_path)
    assert not list(tmp_path.iterdir())


def test_load_gallery_rejects_malformed_csv(tmp_path, monkeypatch):
    (tmp_path / "coordinates_100K.csv").write_text("LAT,LON\n1,2,3\n")
    monkeypatch.setattr(_geoclip_assets, "ensure_weights", lambda _p: tmp_path)
    with pytest.raises(ValueError):
        geoclip.load_gallery(tmp_path)


@pytest.mark.skipif(not AIDET.is_file(), reason="aidet venv not installed")
def test_rff_and_location_encoder_shape_determinism():
    script = """
import json
import torch
from geo_rails._geoclip_torch import COMPONENTS as C
torch.set_num_threads(1)
torch.manual_seed(7)
rff = C["RFF"](2.0)
v = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
with torch.inference_mode():
    a = rff(v)
    b = rff(v)
torch.manual_seed(11)
loc = C["LocationEncoder"]()
x = torch.tensor([[51.5, -0.1], [35.7, 139.7]])
with torch.inference_mode():
    f = loc(x)
    f2 = loc(x)
print(json.dumps({
    "rff_shape": list(a.shape),
    "rff_det": bool(torch.equal(a, b)),
    "loc_shape": list(f.shape),
    "loc_det": bool(torch.equal(f, f2)),
    "keys": sorted({k.split(".")[0] for k in loc.state_dict()}),
}))
"""
    env = os.environ | {"PYTHONPATH": str(ROOT)}
    proc = subprocess.run(
        [str(AIDET), "-c", script],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    doc = json.loads(proc.stdout.strip().splitlines()[-1])
    assert doc["rff_shape"] == [2, 512]
    assert doc["rff_det"] is True
    assert doc["loc_shape"] == [2, 512]
    assert doc["loc_det"] is True
    assert doc["keys"] == ["LocEnc0", "LocEnc1", "LocEnc2"]


def test_cached_npy_fast_path_avoids_torch(tmp_path, monkeypatch):
    coords = np.array([[51.5, -0.1], [35.7, 139.7], [40.7, -74.0]])
    (tmp_path / "coordinates_100K.csv").write_text(
        "LAT,LON\n" + "\n".join(f"{lat},{lon}" for lat, lon in coords)
    )
    gallery = np.eye(3, geoclip.GALLERY_SIZE, dtype=np.float32)
    np.save(tmp_path / geoclip.GALLERY_CACHE, gallery)
    np.save(tmp_path / geoclip.LOGIT_SCALE_CACHE, np.array([20.0]))
    src = _image(tmp_path)
    image = np.zeros((1, geoclip.GALLERY_SIZE), dtype=np.float32)
    image[0, 0] = 1.0
    np.save(geoclip.image_features_path(src, tmp_path), image)
    monkeypatch.setattr(_geoclip_assets, "ensure_weights", lambda _p: tmp_path)

    got = geoclip._cached_inference(src, 2, 100, tmp_path)
    assert got is not None and got.backend == "cached-npy"
    assert got.predictions[0].lat == pytest.approx(51.5)
    assert got.hotspots[0].probability > 0.99

    for bad in (0.0, np.nan, np.inf, np.finfo(np.float32).max):
        image[0, 0] = bad
        np.save(geoclip.image_features_path(src, tmp_path), image)
        assert geoclip._cached_inference(src, 2, 100, tmp_path) is None
    image[0, 0] = 1.0
    np.save(geoclip.image_features_path(src, tmp_path), image)
    gallery[2] = 0
    np.save(tmp_path / geoclip.GALLERY_CACHE, gallery)
    assert geoclip._cached_inference(src, 2, 100, tmp_path) is None
    (tmp_path / geoclip.GALLERY_CACHE).write_bytes(b"truncated")
    assert geoclip._cached_inference(src, 2, 100, tmp_path) is None

    (tmp_path / geoclip.GALLERY_CACHE).unlink()
    assert geoclip._cached_inference(src, 2, 100, tmp_path) is None
