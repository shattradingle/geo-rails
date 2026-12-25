"""Check embedding/caption stacks: installed modules, cached weights, pull size + speed."""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import requests

from . import _aidet_client, streetclip
from ._geoclip_assets import AIDET_PYTHON as AIDET_PYTHON
from ._offstreet_safe import is_safe_public_url, safe_get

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
    if not is_safe_public_url(url):
        return RemoteAsset(url, False, None, "unsafe_url")
    try:
        current = url
        for _ in range(6):
            if not is_safe_public_url(current):
                return RemoteAsset(url, False, None, "unsafe_url")
            resp = requests.head(current, allow_redirects=False, timeout=(5, timeout))
            loc = resp.headers.get("Location") or resp.headers.get("location")
            if resp.status_code in (301, 302, 303, 307, 308) and loc:
                from urllib.parse import urljoin
                current = urljoin(current, loc.strip())
                continue
            if resp.status_code >= 400:
                return RemoteAsset(url, False, None, f"HTTP {resp.status_code}")
            return RemoteAsset(url, True, _size_from_headers(resp.headers), None)
        return RemoteAsset(url, False, None, "too_many_redirects")
    except requests.RequestException as exc:
        return RemoteAsset(url, False, None, type(exc).__name__)


def speed_probe(
    url: str, nbytes: int = 10 * 1024 * 1024, timeout: float = 60.0
) -> float:
    started = time.monotonic()
    with requests.Session() as http:
        _, raw = safe_get(
            http, url, headers={"Range": f"bytes=0-{nbytes - 1}"},
            timeout=max(5.0, timeout), max_bytes=nbytes,
        )
    if not raw:
        raise RuntimeError("speed probe returned empty or oversized payload")
    elapsed = max(time.monotonic() - started, 1e-6)
    return len(raw) / elapsed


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


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RegionResult:
    image: str
    model: str
    backend: str
    latency_s: float
    predictions: tuple[streetclip.RegionScore, ...]


def _local_stack() -> bool:
    return all(
        importlib.util.find_spec(name) is not None
        for name in ("torch", "transformers", "PIL")
    )


def predictions_from_payload(payload: object) -> tuple[streetclip.RegionScore, ...]:
    """Parse the worker boundary; reject malformed scores instead of guessing."""
    if not isinstance(payload, dict):
        raise TypeError("streetclip payload is not an object")
    raw = payload.get("predictions")
    if not isinstance(raw, list) or not raw:
        raise ValueError("streetclip payload has no predictions")
    scores: list[streetclip.RegionScore] = []
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("prediction is not an object")
        label, value = item.get("label"), item.get("score")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("prediction label is empty")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"prediction score is not numeric: {value!r}")
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"prediction score out of range: {value!r}")
        scores.append(streetclip.RegionScore(label, float(value)))
    return tuple(scores)


def parse_worker_output(stdout: str) -> tuple[streetclip.RegionScore, ...]:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("streetclip worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"streetclip worker output not JSON: {exc}") from exc
    return predictions_from_payload(payload)


def predict_region(
    image_path: str | os.PathLike[str],
    labels: tuple[str, ...] | list[str] | None = None,
    top_k: int = 5,
    model: str = streetclip.MODEL,
    *,
    timeout: float = 900.0,
    python_exe: str | os.PathLike[str] | None = None,
    force_subprocess: bool = False,
) -> RegionResult:
    chosen = tuple(streetclip.DEFAULT_LABELS if labels is None else labels)
    streetclip.build_prompts(chosen)  # fail on empty/duplicate labels before I/O
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"image missing: {image_path}")

    if not force_subprocess and python_exe is None:
        started = time.monotonic()
        worker_out = _aidet_client.call_aidet(
            "streetclip",
            {"image": str(image_path), "labels": list(chosen), "top_k": top_k, "model": model},
            timeout=timeout,
        )
        if worker_out is not None:
            preds = predictions_from_payload(worker_out)[:top_k]
            return RegionResult(
                str(image_path), model, "aidet-worker",
                round(time.monotonic() - started, 2), preds,
            )

    if force_subprocess or not _local_stack():
        exe = Path(python_exe or AIDET_PYTHON)
        if not exe.is_file():
            raise FileNotFoundError(f"aidet interpreter missing: {exe}")
        cmd = [str(exe), "-m", "geo_rails.streetclip", str(image_path), *chosen]
        env = os.environ | {"PYTHONPATH": str(ROOT), "HF_HUB_OFFLINE": "1"}
        started = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=ROOT,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"streetclip worker exceeded {timeout}s") from exc
        if proc.returncode != 0:
            tail = proc.stderr.strip()[-300:]
            raise RuntimeError(f"streetclip worker rc={proc.returncode}: {tail}")
        preds = parse_worker_output(proc.stdout)[:top_k]
        return RegionResult(
            str(image_path),
            model,
            "aidet-subprocess",
            round(time.monotonic() - started, 2),
            preds,
        )

    result = streetclip.predict(image_path, chosen, model, top_k)
    return RegionResult(
        str(image_path),
        model,
        "in-process",
        round(result.latency_s, 2),
        result.predictions,
    )


ASSETS = {
    "streetclip_weights": "https://huggingface.co/geolocal/StreetCLIP/resolve/main/pytorch_model.bin",
    "streetclip_config": "https://huggingface.co/geolocal/StreetCLIP/resolve/main/config.json",
    "clip_l14_weights": "https://huggingface.co/openai/clip-vit-large-patch14/resolve/main/model.safetensors",
    "geoclip_wheel": "https://files.pythonhosted.org/packages/py3/g/geoclip/geoclip-1.3.0-py3-none-any.whl",
}


if __name__ == "__main__":
    import sys

    res = report(
        sys.executable,
        Path.home() / ".cache/huggingface/hub",
        ASSETS.values(),
    )
    print(json.dumps(res, indent=2))
