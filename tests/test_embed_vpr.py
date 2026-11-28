import json
from pathlib import Path

import numpy as np
import pytest

from geo_rails import embed_vpr


def _payload(vectors, backend="megaloc"):
    return json.dumps({"backend": backend, "vectors": vectors})


def test_parse_normalises_rows_and_orders_by_input():
    paths = ["a.png", "b.png"]
    got, backend = embed_vpr.parse_worker_output(
        _payload({"b.png": [3, 4], "a.png": [0, 5]}), paths
    )
    assert backend == "megaloc"
    assert got.shape == (2, 2)
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0)
    assert got[0][1] == pytest.approx(1.0)


@pytest.mark.parametrize("payload", [
    "",
    "{bad",
    json.dumps([]),
    json.dumps({"vectors": {}}),
    _payload({"a.png": []}),
    _payload({"a.png": ["x"]}),
    _payload({"a.png": [float("nan")]}),
    _payload({"a.png": [0, 0]}),
    _payload({"a.png": [1, 2], "b.png": [1]}),
])
def test_parse_rejects_malformed_worker_output(payload):
    with pytest.raises(embed_vpr.VprError):
        embed_vpr.parse_worker_output(payload, ["a.png", "b.png"])


def test_auto_falls_back_to_dinov2_when_megaloc_unavailable(tmp_path, monkeypatch):
    images = [tmp_path / "a.png", tmp_path / "b.png"]
    for image in images:
        image.write_bytes(b"x")
    calls = []

    def mega(paths, exe, root, timeout):
        calls.append("megaloc")
        raise embed_vpr.VprError("github offline")

    def dino(paths, exe, timeout):
        calls.append("dinov2")
        return np.ones((2, 4)) / 2.0, "dinov2"

    monkeypatch.setattr(embed_vpr, "AIDET_PYTHON", Path("/bin/true"))
    monkeypatch.setattr(embed_vpr, "_run_megaloc", mega)
    monkeypatch.setattr(embed_vpr, "_run_dino", dino)
    result = embed_vpr.embed_vpr(images)
    assert calls == ["megaloc", "dinov2"]
    assert result.backend_used == "dinov2"
    assert result.vectors.shape == (2, 4)
    assert result.paths == tuple(map(str, images))
    assert result.to_dict()["dim"] == 4


def test_forced_backend_does_not_silently_fallback(tmp_path, monkeypatch):
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    monkeypatch.setattr(embed_vpr, "AIDET_PYTHON", Path("/bin/true"))
    monkeypatch.setattr(
        embed_vpr, "_run_megaloc",
        lambda *a: (_ for _ in ()).throw(embed_vpr.VprError("offline")),
    )
    monkeypatch.setattr(embed_vpr, "_run_dino", lambda *a: (np.ones((1, 2)), "dinov2"))
    with pytest.raises(embed_vpr.VprError):
        embed_vpr.embed_vpr([image], backend="megaloc")


def test_all_backends_fail_reports_both(tmp_path, monkeypatch):
    image = tmp_path / "a.png"
    image.write_bytes(b"x")
    monkeypatch.setattr(embed_vpr, "AIDET_PYTHON", Path("/bin/true"))
    monkeypatch.setattr(embed_vpr, "ensure_weights", lambda *_a, **_k: tmp_path)
    monkeypatch.setattr(
        embed_vpr, "_run_megaloc",
        lambda *a: (_ for _ in ()).throw(embed_vpr.VprError("mega")),
    )
    monkeypatch.setattr(
        embed_vpr, "_run_dino",
        lambda *a: (_ for _ in ()).throw(embed_vpr.VprError("dino")),
    )
    with pytest.raises(embed_vpr.VprError) as err:
        embed_vpr.embed_vpr([image])
    assert "megaloc" in str(err.value) and "dinov2" in str(err.value)


def test_embed_vpr_rejects_empty_missing_and_bad_backend(tmp_path):
    with pytest.raises(ValueError):
        embed_vpr.embed_vpr([])
    with pytest.raises(ValueError):
        embed_vpr.embed_vpr([tmp_path / "x.png"], backend="clip")
    with pytest.raises(FileNotFoundError):
        embed_vpr.embed_vpr([tmp_path / "missing.png"])


def test_ensure_weights_uses_env_override_and_downloads_atomically(tmp_path, monkeypatch):
    monkeypatch.setenv("GEO_RAILS_VPR_DIR", str(tmp_path))
    assert embed_vpr.cache_dir() == tmp_path
    calls = []

    def fetch(name, url, dest, root, timeout):
        calls.append((name, timeout))
        dest.write_bytes(b"x")

    monkeypatch.setattr(embed_vpr, "_fetch", fetch)
    root = embed_vpr.ensure_weights(timeout=7)
    assert root == tmp_path
    assert {name for name, _ in calls} == set(embed_vpr.MEGALOC_FILES)
    assert all(timeout == 7 for _, timeout in calls)


def test_megaconfig_from_file_validates(tmp_path):
    good = tmp_path / "c.json"
    good.write_text(json.dumps({"feat_dim": 8448, "num_clusters": 64,
                                "cluster_dim": 256, "token_dim": 256, "mlp_dim": 512}))
    assert embed_vpr.MegaConfig.from_file(good).feat_dim == 8448
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"feat_dim": "big"}))
    with pytest.raises(embed_vpr.VprError):
        embed_vpr.MegaConfig.from_file(bad)
