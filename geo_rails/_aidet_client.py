"""Fast path to the warm aidet daemon, with a clean fallback to one-shot workers.

The daemon keeps heavy PyTorch weights resident between detective turns. Every
transport problem returns ``None`` so callers can run their existing subprocess
path unchanged.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from ._geoclip_assets import AIDET_PYTHON, resolve_worker_python

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPAWN_WAIT_S = 8.0
_PROBE_TIMEOUT_S = 0.2


def _runtime_dir() -> Path:
    base = Path(os.environ.get("XDG_RUNTIME_DIR") or (Path.home() / ".cache" / "geo_rails"))
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    return base


def socket_path(uid: int | None = None) -> Path:
    """Unix socket shared by the worker and every zero-venv caller."""
    override = os.environ.get("GEO_AIDET_SOCKET_PATH")
    if override:
        return Path(override)
    who = os.getuid() if uid is None else uid
    return _runtime_dir() / f"geo_rails_aidet_{who}.sock"


def _disabled() -> bool:
    return os.environ.get("GEO_DISABLE_AIDET_WORKER") == "1"


def _python_exe() -> Path:
    if "GEO_AIDET_PYTHON" in os.environ:
        return Path(os.environ["GEO_AIDET_PYTHON"])
    return resolve_worker_python() if os.environ.get("GEO_RAILS_WORKER_PYTHON") else Path(AIDET_PYTHON)


def _spawn_wait() -> float:
    try:
        return float(os.environ.get("GEO_AIDET_SPAWN_WAIT", DEFAULT_SPAWN_WAIT_S))
    except ValueError:
        return DEFAULT_SPAWN_WAIT_S


def _probe(path: Path) -> bool:
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(_PROBE_TIMEOUT_S)
            sock.connect(str(path))
    except OSError:
        return False
    return True


def _spawn(path: Path) -> bool:
    exe = _python_exe()
    if not exe.is_file():
        return False
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    log = path.with_suffix(".log")
    env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
    try:
        with log.open("ab") as out:
            subprocess.Popen(  # noqa: S603 - fixed argv, no shell
                [str(exe), "-m", "geo_rails._aidet_worker"],
                cwd=ROOT,
                env=env,
                stdout=out,
                stderr=out,
                start_new_session=True,
                close_fds=True,
            )
    except OSError:
        return False
    deadline = time.monotonic() + _spawn_wait()
    while time.monotonic() < deadline:
        if _probe(path):
            return True
        time.sleep(0.05)
    return False


def _roundtrip(path: Path, op: str, payload: dict[str, Any], timeout: float) -> Any:
    request = json.dumps({"op": op, "payload": payload}) + "\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        sock.connect(str(path))
        sock.sendall(request.encode("utf-8"))
        with sock.makefile("rb") as reader:
            line = reader.readline()
    if not line:
        raise ConnectionError("aidet worker closed without a response")
    response = json.loads(line)
    if not isinstance(response, dict):
        raise TypeError("aidet response is not an object")
    if not response.get("ok"):
        raise ConnectionError(str(response.get("error") or "aidet worker error"))
    return response.get("result")


def call_aidet(
    op: str, payload: dict[str, Any], timeout: float = 120.0
) -> dict[str, Any] | None:
    """Run ``op`` on the warm worker, or return None for the subprocess fallback."""
    if _disabled() or not isinstance(payload, dict):
        return None
    path = socket_path()
    if not _probe(path) and not _spawn(path):
        return None
    try:
        result = _roundtrip(path, op, payload, timeout)
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return result if isinstance(result, dict) else None
