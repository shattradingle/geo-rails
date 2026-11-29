"""Impure vision-LLM edges: HTTP transport, API keys, and image encoding.

Kept separate from chain/parse logic so the transport stays small and testable
and the session module never exceeds the file-size rail.
"""

from __future__ import annotations

import base64
import io
import os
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


class LlmError(RuntimeError):
    """Every model in the chain failed or returned unusable JSON."""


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
    response = _post(provider, body, headers, timeout)
    # Some endpoints reject the reasoning field outright; one retry preserves
    # the fast GLM path elsewhere without burning the turn.
    if response.status_code == 400 and "reasoning" in response.text.lower():
        body = dict(body)
        body.pop("reasoning", None)
        response = _post(provider, body, headers, timeout)
    if response.status_code != 200:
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
