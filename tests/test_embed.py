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
    def fake_run(*a, **kw):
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
