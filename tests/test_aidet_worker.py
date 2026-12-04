"""Protocol and fallback tests for the warm aidet daemon."""

from __future__ import annotations

import json
import socket
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from geo_rails import _aidet_client as client
from geo_rails import _aidet_worker as worker


def _start_server(path: Path, idle: float = 5.0) -> threading.Thread:
    thread = threading.Thread(
        target=worker.serve, args=(path, idle), daemon=True
    )
    thread.start()
    deadline = time.monotonic() + 3.0
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    assert path.exists(), "worker socket never appeared"
    return thread


def test_ping_roundtrip_and_private_socket(tmp_path: Path,
                                           monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "aidet.sock"
    monkeypatch.setenv("GEO_AIDET_SOCKET_PATH", str(path))
    monkeypatch.delenv("GEO_DISABLE_AIDET_WORKER", raising=False)
    _start_server(path)
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600
    assert client.call_aidet("ping", {}, timeout=2.0) == {"pong": True}


def test_malformed_request_returns_structured_error(tmp_path: Path) -> None:
    path = tmp_path / "aidet.sock"
    _start_server(path)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(2.0)
        sock.connect(str(path))
        sock.sendall(b'{"op": "no_such_op"}\n')
        response = json.loads(sock.makefile("rb").readline())
    assert response["ok"] is False
    assert "unknown op" in response["error"]


def test_idle_exit_unlinks_socket(tmp_path: Path) -> None:
    path = tmp_path / "idle.sock"
    thread = _start_server(path, idle=0.2)
    thread.join(timeout=3.0)
    assert not thread.is_alive()
    assert not path.exists()


def test_disable_env_returns_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEO_DISABLE_AIDET_WORKER", "1")
    assert client.call_aidet("ping", {}) is None


def test_spawn_failure_returns_none(tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEO_AIDET_SOCKET_PATH", str(tmp_path / "missing.sock"))
    monkeypatch.setenv("GEO_AIDET_PYTHON", str(tmp_path / "nope"))
    monkeypatch.setenv("GEO_AIDET_SPAWN_WAIT", "0.1")
    monkeypatch.delenv("GEO_DISABLE_AIDET_WORKER", raising=False)
    assert client.call_aidet("ping", {}, timeout=0.1) is None


def test_client_spawns_worker_and_bridges(tmp_path: Path,
                                          monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "spawned.sock"
    monkeypatch.setenv("GEO_AIDET_SOCKET_PATH", str(path))
    monkeypatch.setenv("GEO_AIDET_PYTHON", sys.executable)
    monkeypatch.setenv("GEO_AIDET_SPAWN_WAIT", "4")
    monkeypatch.setenv("GEO_AIDET_IDLE", "0.6")
    monkeypatch.delenv("GEO_DISABLE_AIDET_WORKER", raising=False)
    assert client.call_aidet("ping", {}, timeout=3.0) == {"pong": True}
    deadline = time.monotonic() + 3.0
    while path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not path.exists()


def test_lru_keeps_two_models() -> None:
    cache = worker.ModelCache(max_models=2, rss_limit=10, rss_getter=lambda: 0)
    cache.get("a", lambda: 1)
    cache.get("b", lambda: 2)
    assert cache.get("a", lambda: 99) == 1  # hit, not rebuilt
    cache.get("c", lambda: 3)
    assert cache.names() == ["a", "c"]


def test_rss_guard_evicts_before_loading() -> None:
    memory = [0]
    cache = worker.ModelCache(
        max_models=5, rss_limit=100, rss_getter=lambda: memory[0]
    )
    cache.get("a", lambda: 1)
    cache.get("b", lambda: 2)
    memory[0] = 200
    cache.get("c", lambda: 3)
    assert cache.names() == ["c"]


def test_unknown_op_is_loud() -> None:
    with pytest.raises(ValueError, match="unknown op"):
        worker.dispatch("nope", {})


def test_stalled_client_times_out_and_keeps_daemon_alive(tmp_path: Path,
                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "timeout.sock"
    monkeypatch.setattr(worker, "REQUEST_TIMEOUT_S", 0.1)
    _start_server(path, idle=3.0)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stalled:
        stalled.connect(str(path))
        stalled.sendall(b'{"op": "ping"')  # missing newline, stalls
        time.sleep(0.25)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as healthy:
        healthy.settimeout(2.0)
        healthy.connect(str(path))
        healthy.sendall(b'{"op": "ping"}\n')
        response = json.loads(healthy.makefile("rb").readline())
    assert response == {"ok": True, "result": {"pong": True}}


def test_spot_snap_rejects_null_island_non_numeric_and_path_mismatch(tmp_path: Path) -> None:
    from geo_rails import _spot_snap

    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.jpg"
    img1.write_bytes(b"1")
    img2.write_bytes(b"2")
    assert _spot_snap._parse_snap_row({"status": "ok", "path": str(img1)}) is None
    assert _spot_snap._parse_snap_row({"status": "ok", "path": str(img1), "lat": "n/a", "lon": 0.1}) is None

    v1 = _spot_snap.SnapView(path=str(img1.resolve()), lat=51.5, lon=-0.1, heading=0.0, panoid=None)
    v2 = _spot_snap.SnapView(path=str(img2.resolve()), lat=52.5, lon=-1.1, heading=0.0, panoid=None)
    winner = _spot_snap._rank_views(
        img1, [v1, v2], 5.0,
        lambda *_a, **_kw: [{"path": str(tmp_path / "other.jpg"), "inliers": 40, "decision": "LOCK"}],
    )
    assert winner is None
