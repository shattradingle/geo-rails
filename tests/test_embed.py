import subprocess
import sys

import pytest

from geo_rails import embed


def test_parse_module_report():
    text = 'noise\n{"torch": "2.15", "cv2": null}'
    got = embed.parse_module_report(text)
    assert [m.name for m in got] == list(embed.MODULES)
    assert next(m for m in got if m.name == "torch").version == "2.15"
    assert next(m for m in got if m.name == "cv2").version is None


@pytest.mark.parametrize("stdout", ["", "not json", "[]"])
def test_parse_module_report_bad(stdout):
    with pytest.raises((ValueError, TypeError)):
        embed.parse_module_report(stdout)


def test_check_modules_real_interpreter():
    got = embed.check_modules(sys.executable)
    assert len(got) == len(embed.MODULES)


def test_check_modules_timeout(monkeypatch):
    def fake_run(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(embed.subprocess, "run", fake_run)
    with pytest.raises(TimeoutError):
        embed.check_modules("python")


def test_scan_cache(tmp_path):
    repo = tmp_path / "models--geolocal--StreetCLIP"
    (repo / "snapshots").mkdir(parents=True)
    (repo / "snapshots" / "blob").write_bytes(b"x" * 10)
    (tmp_path / "models--gpt2").mkdir()
    (tmp_path / "models--gpt2" / "b").write_bytes(b"y" * 4)
    got = embed.scan_cache(tmp_path)
    assert [r.repo for r in got] == ["geolocal/StreetCLIP", "gpt2"]
    assert got[0].size_bytes == 10


def test_scan_cache_missing_root(tmp_path):
    assert embed.scan_cache(tmp_path / "none") == []


def test_size_from_headers():
    assert embed._size_from_headers({"content-length": "12"}) == 12
    assert embed._size_from_headers({"x-linked-size": "99"}) == 99
    assert embed._size_from_headers({"content-length": "junk"}) is None


def test_estimate_seconds():
    assert embed.estimate_seconds(100, 10) == 10
    with pytest.raises(ValueError):
        embed.estimate_seconds(0, 10)


def test_predictions_from_payload_good():
    got = embed.predictions_from_payload(
        {"predictions": [{"label": "London", "score": 0.9}]}
    )
    assert got[0].label == "London" and got[0].score == 0.9


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"predictions": []},
        {"predictions": [{"label": "", "score": 0.5}]},
        {"predictions": [{"label": "x", "score": True}]},
        {"predictions": [{"label": "x", "score": 1.5}]},
        {"predictions": [{"label": "x", "score": "0.5"}]},
    ],
)
def test_predictions_from_payload_rejects_malformed(payload):
    with pytest.raises((TypeError, ValueError)):
        embed.predictions_from_payload(payload)


def test_parse_worker_output_noise_and_empty():
    text = 'warning\n{"predictions": [{"label": "Riga", "score": 0.4}]}'
    assert embed.parse_worker_output(text)[0].label == "Riga"
    with pytest.raises(ValueError):
        embed.parse_worker_output("")
    with pytest.raises(ValueError):
        embed.parse_worker_output("not json")


def _image(tmp_path):
    src = tmp_path / "img.png"
    src.write_bytes(b"x")
    return src


def _exe(tmp_path):
    exe = tmp_path / "python"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    return exe


def test_predict_region_subprocess_bridge(tmp_path, monkeypatch):
    src = _image(tmp_path)
    monkeypatch.setattr(embed, "_local_stack", lambda: False)
    monkeypatch.setattr(embed, "AIDET_PYTHON", _exe(tmp_path))

    def fake_run(cmd, **kwargs):
        assert cmd[1:] == ["-m", "geo_rails.streetclip", str(src), "A", "B"]
        assert kwargs["timeout"] == 12
        return subprocess.CompletedProcess(
            cmd,
            0,
            '{"predictions": [{"label": "A", "score": 0.7}, {"label": "B", "score": 0.3}]}',
            "",
        )

    monkeypatch.setattr(embed.subprocess, "run", fake_run)
    got = embed.predict_region(src, ["A", "B"], 1, timeout=12, force_subprocess=True)
    assert got.backend == "aidet-subprocess"
    assert [p.label for p in got.predictions] == ["A"]


def test_predict_region_subprocess_failures(tmp_path, monkeypatch):
    src = _image(tmp_path)
    monkeypatch.setattr(embed, "_local_stack", lambda: False)
    monkeypatch.setattr(embed, "AIDET_PYTHON", _exe(tmp_path))

    def timeout(*_a, **_k):
        raise subprocess.TimeoutExpired(cmd="x", timeout=1)

    monkeypatch.setattr(embed.subprocess, "run", timeout)
    with pytest.raises(TimeoutError):
        embed.predict_region(src, ["A"], timeout=1)

    monkeypatch.setattr(
        embed.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 2, "", "boom"),
    )
    with pytest.raises(RuntimeError):
        embed.predict_region(src, ["A"], timeout=1)


def test_predict_region_input_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(embed, "_local_stack", lambda: True)
    with pytest.raises(FileNotFoundError):
        embed.predict_region(tmp_path / "missing.png", ["A"])
    src = _image(tmp_path)
    with pytest.raises(ValueError):
        embed.predict_region(src, [], 5, force_subprocess=True)
    with pytest.raises(ValueError):
        embed.predict_region(src, ["A"], 0, force_subprocess=True)
