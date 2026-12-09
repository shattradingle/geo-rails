"""Impure vision-LLM edges: HTTP transport, API keys, and image encoding.

Kept separate from chain/parse logic so the transport stays small and testable
and the session module never exceeds the file-size rail.
"""

from __future__ import annotations

import base64
import io
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import requests
from PIL import Image

if TYPE_CHECKING:
    from ._detective_llm import Provider

DEFAULT_TIMEOUT = 120.0
MAX_IMAGE_SIDE = 896
IMAGE_JPEG_QUALITY = 80
REASONING_MAX_TOKENS = 320
FREE_LLM_PROVIDER = "freellmapi"
FREE_LLM_TIMEOUT_CAP = 10.0
COOLDOWN_SECONDS = 600.0


def _default_cooldown_path() -> Path:
    base = Path(os.environ.get("XDG_RUNTIME_DIR") or (Path.home() / ".cache" / "geo_rails"))
    return base / f"llm_cooldown_{os.getuid()}.json"


class LlmError(RuntimeError):
    """Every model in the chain failed or returned unusable JSON."""


@dataclass(frozen=True)
class LlmCooldown:
    """Model slug -> epoch seconds until which that slug is skipped."""

    until: dict[str, float]


def cooldown_path() -> Path:
    override = os.environ.get("GEO_LLM_COOLDOWN_PATH")
    return Path(override) if override else _default_cooldown_path()


def read_cooldown(path: Path | None = None) -> LlmCooldown:
    # A missing or corrupt cache is not a failure: the next call simply probes.
    try:
        raw = json.loads((path or cooldown_path()).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return LlmCooldown({})
    if not isinstance(raw, dict):
        return LlmCooldown({})
    until: dict[str, float] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, (int, float)) \
                and not isinstance(value, bool):
            until[key] = float(value)
    return LlmCooldown(until)


def write_cooldown(state: LlmCooldown, path: Path | None = None) -> None:
    target = path or cooldown_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{target.stem}.", suffix=".json",
                               dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state.until, handle)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def cooled_down(model_id: str, *, now: float | None = None,
                path: Path | None = None) -> bool:
    until = read_cooldown(path).until.get(model_id)
    return until is not None and until > (time.time() if now is None else now)


def record_failure(model_id: str, *, now: float | None = None,
                   path: Path | None = None) -> None:
    stamp = time.time() if now is None else now
    until = dict(read_cooldown(path).until)
    until = {key: value for key, value in until.items() if value > stamp}
    until[model_id] = stamp + COOLDOWN_SECONDS
    write_cooldown(LlmCooldown(until), path)


def _record_if_free(model_id: str, status: int | None = None) -> None:
    if model_id.partition("/")[0] != FREE_LLM_PROVIDER:
        return
    if status is not None and status != 429 and status < 500:
        return
    record_failure(model_id)


def effective_timeout(model_id: str, timeout: float) -> float:
    """The local free router hangs when its upstream is dead; don't wait 60s."""
    if model_id.partition("/")[0] == FREE_LLM_PROVIDER:
        return min(timeout, FREE_LLM_TIMEOUT_CAP)
    return timeout


def _uses_reasoning(provider_name: str, model: str) -> bool:
    # GLM flash spends 60-75s on unbounded reasoning; 320 tokens returns ~1s.
    return provider_name == "openrouter" and "glm" in model


def _request_body(
    provider_name: str, model: str, messages: list[dict[str, Any]]
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.1,
    }
    if _uses_reasoning(provider_name, model):
        body["reasoning"] = {"max_tokens": REASONING_MAX_TOKENS}
    return body


def _read_key(provider: Provider) -> str | None:
    for name in provider.env_keys:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    for raw_path in provider.key_files:
        path = raw_path.expanduser()
        if path.is_file():
            value = path.read_text(encoding="utf-8").strip()
            if value:
                return value
    return None


def _post(provider: Any, body: dict[str, Any], headers: dict[str, str],
          timeout: float) -> requests.Response:
    try:
        return requests.post(provider.base_url, json=body, headers=headers,
                             timeout=timeout)
    except requests.RequestException as exc:
        raise LlmError(f"{provider.name} request failed: {exc}") from exc


def http_chat(
    settings: Any, model_id: str, messages: list[dict[str, Any]], timeout: float
) -> dict[str, Any]:
    provider = settings.provider_for(model_id)
    model = model_id.partition("/")[2]
    headers = {"Content-Type": "application/json", **provider.headers}
    key = _read_key(provider)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    timeout = effective_timeout(model_id, timeout)
    body = _request_body(provider.name, model, messages)
    try:
        response = _post(provider, body, headers, timeout)
        # Some endpoints reject the reasoning field outright; one retry preserves
        # the fast GLM path elsewhere without burning the turn.
        if response.status_code == 400 and "reasoning" in response.text.lower():
            body = dict(body)
            body.pop("reasoning", None)
            response = _post(provider, body, headers, timeout)
    except LlmError:
        _record_if_free(model_id)
        raise
    if response.status_code != 200:
        _record_if_free(model_id, response.status_code)
        snippet = response.text[:180].replace("\n", " ")
        raise LlmError(f"{provider.name} HTTP {response.status_code}: {snippet}")
    try:
        doc = response.json()
    except (ValueError, TypeError) as exc:
        raise LlmError(f"{provider.name} returned non-JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise LlmError(f"{provider.name} returned a non-object")
    return doc


def image_data_url(
    path: str | os.PathLike[str], max_side: int = MAX_IMAGE_SIDE
) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    with Image.open(source) as raw:
        image = raw.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=IMAGE_JPEG_QUALITY)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
