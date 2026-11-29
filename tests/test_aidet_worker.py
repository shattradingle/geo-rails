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
