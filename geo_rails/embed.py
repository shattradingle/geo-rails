"""Check embedding/caption stacks: installed modules, cached weights, pull size + speed."""

from __future__ import annotations

import json
import os
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import requests

MODULES = (
    "torch",
    "transformers",
    "open_clip",
    "geoclip",
    "timm",
    "cv2",
    "whisper",
    "faster_whisper",
)

_PROBE = f"""
import importlib, json
out = {{}}
for name in {list(MODULES)!r}:
    try:
        mod = importlib.import_module(name)
        out[name] = str(getattr(mod, "__version__", "ok"))
    except ImportError:
        out[name] = None
print(json.dumps(out))
"""


@dataclass(frozen=True)
class ModuleStatus:
    name: str
    version: str | None


@dataclass(frozen=True)
class CachedRepo:
    repo: str
    size_bytes: int


@dataclass(frozen=True)
class RemoteAsset:
    url: str
    ok: bool
    size_bytes: int | None
    error: str | None


def parse_module_report(stdout: str) -> list[ModuleStatus]:
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("module probe printed nothing")
    try:
        raw = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"module probe not JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise TypeError("module probe is not an object")
    return [ModuleStatus(name, raw.get(name)) for name in MODULES]


def check_modules(
    python_exe: str | os.PathLike[str], timeout: float = 90.0
) -> list[ModuleStatus]:
    try:
        proc = subprocess.run(
            [str(python_exe), "-c", _PROBE],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"module probe exceeded {timeout}s") from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"module probe rc={proc.returncode}: {proc.stderr.strip()[-200:]}"
        )
    return parse_module_report(proc.stdout)


def scan_cache(root: Path) -> list[CachedRepo]:
    repos: list[CachedRepo] = []
    if not root.is_dir():
        return repos
    for entry in root.iterdir():
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        size = sum(f.stat().st_size for f in entry.rglob("*") if f.is_file())
        repos.append(
            CachedRepo(entry.name.removeprefix("models--").replace("--", "/"), size)
        )
    return sorted(repos, key=lambda r: r.size_bytes, reverse=True)


def _size_from_headers(headers: dict[str, str]) -> int | None:
    for key in ("content-length", "x-linked-size"):
        value = headers.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return None


def head_size(url: str, timeout: float = 30.0) -> RemoteAsset:
    try:
        resp = requests.head(url, allow_redirects=True, timeout=(5, timeout))
    except requests.RequestException as exc:
        return RemoteAsset(url, False, None, type(exc).__name__)
    if resp.status_code >= 400:
        return RemoteAsset(url, False, None, f"HTTP {resp.status_code}")
    return RemoteAsset(url, True, _size_from_headers(resp.headers), None)


def speed_probe(
    url: str, nbytes: int = 10 * 1024 * 1024, timeout: float = 60.0
) -> float:
    started = time.monotonic()
    with requests.get(
        url,
        headers={"Range": f"bytes=0-{nbytes - 1}"},
        stream=True,
        timeout=(5, timeout),
    ) as resp:
        if resp.status_code not in (200, 206):
            raise RuntimeError(f"speed probe HTTP {resp.status_code}")
        got = 0
        for chunk in resp.iter_content(chunk_size=1 << 20):
            got += len(chunk)
            if got >= nbytes:
                break
    elapsed = max(time.monotonic() - started, 1e-6)
    return got / elapsed


def estimate_seconds(size_bytes: int, bytes_per_s: float) -> float:
    if size_bytes <= 0 or bytes_per_s <= 0:
        raise ValueError("size and speed must be positive")
    return size_bytes / bytes_per_s


def report(
    python_exe: str, cache_root: Path, assets: Iterable[str]
) -> dict[str, object]:
    mods = check_modules(python_exe)
    cached = scan_cache(cache_root)
    probed = [head_size(u) for u in assets]
    return {
        "python": python_exe,
        "modules": {m.name: m.version for m in mods if m.version},
        "missing": [m.name for m in mods if not m.version],
        "cached": [{"repo": c.repo, "bytes": c.size_bytes} for c in cached],
        "assets": [
            {"url": a.url, "ok": a.ok, "bytes": a.size_bytes, "error": a.error}
            for a in probed
        ],
    }


ASSETS = {
    "streetclip_weights": "https://huggingface.co/geolocal/StreetCLIP/resolve/main/pytorch_model.bin",
    "streetclip_config": "https://huggingface.co/geolocal/StreetCLIP/resolve/main/config.json",
    "clip_l14_weights": "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/model.safetensors",
    "geoclip_wheel": "https://files.pythonhosted.org/packages/py3/g/geoclip/geoclip-1.3.0-py3-none-any.whl",
}


if __name__ == "__main__":
    res = report(
        "/home/user/.venvs/zero/bin/python",
        Path.home() / ".cache/huggingface/hub",
        ASSETS.values(),
    )
    print(json.dumps(res, indent=2))
