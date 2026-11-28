"""Vision-LLM transport for the detective loop.

The file is split so every impure edge (roles, keys, HTTP, image encoding) is
testable by injection.  A model reply is only accepted after strict JSON parsing;
markdown fences and stray prose are repaired once per model before fallback.
"""

from __future__ import annotations

import base64
import io
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests
from PIL import Image

DEFAULT_ROLES_PATH = Path.home() / ".myday/llm_roles.json"
FREE_MODELS = ("freellmapi/gemini-3.8-flash", "freellmapi/glm-5.3-flash")
DEFAULT_TIMEOUT = 120.0
MAX_IMAGE_SIDE = 1024
REPAIR_PROMPT = "Return ONLY the corrected JSON object. No prose, no fences."


class LlmError(RuntimeError):
    """Every model in the chain failed or returned unusable JSON."""


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    env_keys: tuple[str, ...]
    key_files: tuple[Path, ...]
    headers: dict[str, str]
    rates: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class LlmSettings:
    providers: dict[str, Provider]
    roles: dict[str, tuple[str, ...]]
    path: Path

    def provider_for(self, model_id: str) -> Provider:
        provider_name, _, model = model_id.partition("/")
        provider = self.providers.get(provider_name)
        if provider is None or not model:
            raise LlmError(f"unknown provider in model id: {model_id!r}")
        return provider

    def rates_for(self, model_id: str) -> tuple[float, float]:
        provider = self.provider_for(model_id)
        model = model_id.partition("/")[2]
        return provider.rates.get(model, (0.0, 0.0))


@dataclass(frozen=True)
class LlmReply:
    content: str
    model_used: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    est_cost_usd: float = 0.0


@dataclass
class LlmSession:
    """One detective run's chain, cumulative usage, and injectable transport."""

    settings: LlmSettings
    model_role: str | None = None
    free_first: bool = True
    timeout: float = DEFAULT_TIMEOUT
    llm_fn: Callable[..., Any] | None = None
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    est_cost_usd: float = 0.0
    model_used: str | None = None
    errors: list[str] = field(default_factory=list)
    failed_models: set[str] = field(default_factory=set)

    def chain(self) -> list[str]:
        return resolve_chain(self.settings, self.model_role, self.free_first)

    def ask_json(self, messages: Sequence[Mapping[str, Any]], images: Sequence[str] = ()) -> dict[str, Any]:
        """Try the chain in order; each model gets one JSON-repair attempt."""
        prepared = attach_images(messages, images)
        chain = self.chain()
        # A dead model stays dead for the rest of this run: retrying a timed-out
        # free model on every turn cost ~55s per turn in live tests.
        if set(chain) <= self.failed_models:
            self.failed_models.clear()
        failures: list[str] = []
        for model_id in chain:
            if model_id in self.failed_models:
                continue
            try:
                payload = self._one_model(model_id, prepared)
            except (LlmError, OSError, TimeoutError, ValueError, TypeError) as exc:
                self.failed_models.add(model_id)
                failures.append(f"{model_id}: {exc}")
                self.errors.append(failures[-1])
                continue
            self.model_used = model_id
            return payload
        raise LlmError("all models failed: " + " | ".join(failures[-4:]))

    def _one_model(self, model_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        raw = self._invoke(model_id, messages)
        try:
            return extract_json(raw)
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            repaired = [*messages, {"role": "assistant", "content": raw},
                        {"role": "user", "content": REPAIR_PROMPT}]
            raw2 = self._invoke(model_id, repaired)
            try:
                return extract_json(raw2)
            except (ValueError, json.JSONDecodeError) as exc2:
                raise LlmError(f"unparseable JSON: {exc}; repair: {exc2}") from exc2

    def _invoke(self, model_id: str, messages: list[dict[str, Any]]) -> str:
        reply = self._transport(model_id, messages)
        content = _reply_content(reply)
        prompt_tokens, completion_tokens = _reply_usage(reply)
        in_rate, out_rate = self.settings.rates_for(model_id)
        self.turns += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.est_cost_usd += (
            prompt_tokens / 1_000_000 * in_rate + completion_tokens / 1_000_000 * out_rate
        )
        return content

    def _transport(self, model_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if self.llm_fn is not None:
            try:
                raw = self.llm_fn(messages, timeout=self.timeout)
            except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
                raise LlmError(f"injected llm failed: {exc}") from exc
            return _coerce_reply(raw)
        return http_chat(self.settings, model_id, messages, self.timeout)


def _coerce_reply(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        return {"choices": [{"message": {"content": raw}}]}
    raise TypeError(f"llm_fn returned {type(raw).__name__}, expected str or dict")


def _reply_content(reply: Mapping[str, Any]) -> str:
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LlmError("reply has no choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise LlmError("reply choice has no message")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = [b.get("text", "") for b in content if isinstance(b, dict)]
        return "".join(texts)
    raise LlmError("reply content is not text")


def _reply_usage(reply: Mapping[str, Any]) -> tuple[int, int]:
    usage = reply.get("usage")
    if not isinstance(usage, dict):
        return 0, 0
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    return int(prompt or 0), int(completion or 0)


def extract_json(text: str) -> dict[str, Any]:
    """Strip fences/prose and require one JSON object; never invent fields."""
    body = text.strip()
    if body.startswith("```"):
        first_newline = body.find("\n")
        body = body[first_newline + 1 :] if first_newline >= 0 else body
        if body.rstrip().endswith("```"):
            body = body.rstrip()[:-3]
    start, end = body.find("{"), body.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("reply contains no JSON object")
    doc = json.loads(body[start : end + 1])
    if not isinstance(doc, dict):
        raise TypeError("JSON root must be an object")
    return doc


def attach_images(
    messages: Sequence[Mapping[str, Any]], images: Sequence[str]
) -> list[dict[str, Any]]:
    """Attach data-URL blocks to the last user turn only (compact context)."""
    prepared = [dict(message) for message in messages]
    urls = [image_data_url(path) for path in images]
    if not urls:
        return prepared
    for index in range(len(prepared) - 1, -1, -1):
        if prepared[index].get("role") != "user":
            continue
        text = prepared[index].get("content", "")
        blocks: list[dict[str, Any]] = [{"type": "text", "text": str(text)}]
        blocks.extend(
            {"type": "image_url", "image_url": {"url": url}} for url in urls
        )
        prepared[index]["content"] = blocks
        break
    return prepared


def image_data_url(path: str | os.PathLike[str], max_side: int = MAX_IMAGE_SIDE) -> str:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"image missing: {source}")
    with Image.open(source) as raw:
        image = raw.convert("RGB")
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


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


def http_chat(
    settings: LlmSettings, model_id: str, messages: list[dict[str, Any]], timeout: float
) -> dict[str, Any]:
    provider = settings.provider_for(model_id)
    model = model_id.partition("/")[2]
    headers = {"Content-Type": "application/json", **provider.headers}
    key = _read_key(provider)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    body = {"model": model, "messages": messages, "temperature": 0.1}
    try:
        response = requests.post(provider.base_url, json=body, headers=headers, timeout=timeout)
    except requests.RequestException as exc:
        raise LlmError(f"{provider.name} request failed: {exc}") from exc
    if response.status_code != 200:
        snippet = response.text[:180].replace("\n", " ")
        raise LlmError(f"{provider.name} HTTP {response.status_code}: {snippet}")
    try:
        doc = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise LlmError(f"{provider.name} returned non-JSON: {exc}") from exc
    if not isinstance(doc, dict):
        raise LlmError(f"{provider.name} returned a non-object")
    return doc


def load_roles(path: str | os.PathLike[str] | None = None) -> LlmSettings:
    """Strict boundary parse of llm_roles.json; bad rows fail loudly."""
    roles_path = Path(path or os.environ.get("GEO_LLM_ROLES_PATH", DEFAULT_ROLES_PATH)).expanduser()
    if not roles_path.is_file():
        raise FileNotFoundError(f"llm roles missing: {roles_path}")
    raw = json.loads(roles_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("providers"), dict):
        raise TypeError("llm roles must contain a providers object")
    providers = {
        str(name): _provider_from(str(name), row)
        for name, row in raw["providers"].items()
    }
    raw_roles = raw.get("roles", {})
    if not isinstance(raw_roles, dict):
        raise TypeError("roles must be an object")
    roles: dict[str, tuple[str, ...]] = {}
    for name, models in raw_roles.items():
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError(f"role {name!r} must be a list of model ids")
        roles[str(name)] = tuple(models)
    return LlmSettings(providers, roles, roles_path)


def _provider_from(name: str, row: Any) -> Provider:
    if not isinstance(row, dict):
        raise TypeError(f"provider {name!r} must be an object")
    base_url = row.get("base_url")
    if not isinstance(base_url, str) or not base_url.startswith(("http://", "https://")):
        raise ValueError(f"provider {name!r} has no http base_url")
    env_keys = row.get("env_keys", [])
    key_files = row.get("key_files", [])
    headers = row.get("headers", {})
    raw_models = row.get("models", {})
    if not isinstance(env_keys, list) or not all(isinstance(k, str) for k in env_keys):
        raise ValueError(f"provider {name!r} env_keys must be strings")
    if not isinstance(key_files, list) or not all(isinstance(k, str) for k in key_files):
        raise ValueError(f"provider {name!r} key_files must be strings")
    if not isinstance(headers, dict):
        raise TypeError(f"provider {name!r} headers must be an object")
    if not isinstance(raw_models, dict):
        raise TypeError(f"provider {name!r} models must be an object")
    rates: dict[str, tuple[float, float]] = {}
    for model, pair in raw_models.items():
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"rate for {name}/{model} must be [in, out]")
        rates[str(model)] = (float(pair[0]), float(pair[1]))
    return Provider(
        name, base_url, tuple(env_keys), tuple(Path(p) for p in key_files),
        {str(k): str(v) for k, v in headers.items()}, rates,
    )


def resolve_chain(
    settings: LlmSettings, model_role: str | None = None, free_first: bool = True
) -> list[str]:
    """Free models first by default; an explicit role advances its own models."""
    role_name = model_role or "vision"
    role_models = settings.roles.get(role_name)
    if role_models is None:
        raise ValueError(f"unknown model role: {role_name!r}")
    free = list(FREE_MODELS)
    paid = [model for model in role_models if model not in FREE_MODELS]
    ordered = [*free, *paid] if free_first else [*paid, *free]
    seen: set[str] = set()
    chain: list[str] = []
    for model_id in ordered:
        if model_id not in seen:
            seen.add(model_id)
            chain.append(model_id)
    return chain
