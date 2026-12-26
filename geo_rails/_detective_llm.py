"""Vision-LLM transport for the detective loop.

The file is split so every impure edge (roles, keys, HTTP, image encoding) is
testable by injection.  A model reply is only accepted after strict JSON parsing;
markdown fences and stray prose are repaired once per model before fallback.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from ._detective_llm_io import (
    DEFAULT_TIMEOUT,
    MAX_IMAGE_SIDE,
    LlmError,
    cooled_down,
    effective_timeout,
    http_chat,
    image_data_url,
)

__all__ = [
    "BudgetExceededError", "CallBudget", "DEFAULT_TIMEOUT", "FREE_MODELS",
    "MAX_IMAGE_SIDE", "LlmError", "LlmSession", "LlmSettings", "Provider",
    "attach_images", "effective_timeout", "extract_json", "http_chat",
    "image_data_url", "load_roles", "requests", "resolve_chain",
]


class BudgetExceededError(LlmError):
    """Raised before making a provider call once the run budget is exhausted."""


class CallBudget:
    """Thread-safe shared provider call and cost budget across a benchmark run."""

    def __init__(
        self, max_calls: int | None = None, max_cost_usd: float | None = None,
    ) -> None:
        if max_calls is not None and max_calls < 0:
            raise ValueError("max_calls must be >= 0")
        if max_cost_usd is not None and max_cost_usd < 0.0:
            raise ValueError("max_cost_usd must be >= 0")
        self.max_calls = max_calls
        self.max_cost_usd = max_cost_usd
        self.calls_used = 0
        self.cost_used_usd = 0.0
        self.exhausted_reason = ""
        self._lock = threading.Lock()

    def reserve_call(self) -> None:
        with self._lock:
            if self.max_calls is not None and self.calls_used >= self.max_calls:
                self.exhausted_reason = (
                    f"provider call budget exhausted ({self.calls_used}/{self.max_calls})"
                )
                raise BudgetExceededError(self.exhausted_reason)
            if self.max_cost_usd is not None and self.cost_used_usd >= self.max_cost_usd:
                self.exhausted_reason = (
                    f"provider cost budget exhausted (${self.cost_used_usd:.6f}/${self.max_cost_usd:.6f})"
                )
                raise BudgetExceededError(self.exhausted_reason)
            self.calls_used += 1

    def record_cost(self, cost_usd: float) -> None:
        if cost_usd <= 0.0:
            return
        with self._lock:
            self.cost_used_usd += cost_usd

    @property
    def exhausted(self) -> bool:
        with self._lock:
            if self.exhausted_reason:
                return True
            if self.max_calls is not None and self.calls_used >= self.max_calls:
                return True
            return bool(
                self.max_cost_usd is not None and self.cost_used_usd >= self.max_cost_usd
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "max_calls": self.max_calls,
                "calls_used": self.calls_used,
                "max_cost_usd": self.max_cost_usd,
                "cost_used_usd": round(self.cost_used_usd, 6),
                "exhausted": bool(
                    self.exhausted_reason
                    or (self.max_calls is not None and self.calls_used >= self.max_calls)
                    or (self.max_cost_usd is not None and self.cost_used_usd >= self.max_cost_usd)
                ),
                "exhausted_reason": self.exhausted_reason,
            }

DEFAULT_ROLES_PATH = Path.home() / ".config/geo_rails/llm_roles.json"
COMPACT_IMAGE_SIDE = 512
FREE_MODELS = ("freellmapi/gemini-3.8-flash", "freellmapi/glm-5.3-flash")
# Measured fastest/most accurate first; the last two were live-tested at ~1.2s.
PRIORITY_PAID = (
    "openrouter/z-ai/glm-5.3-flash",
    "openrouter/qwen/qwen3.8-flash",
    "openrouter/xiaomi/mimo-v2.6-flash",
)
REPAIR_PROMPT = "Return ONLY the corrected JSON object. No prose, no fences."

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


@dataclass
class LlmSession:
    """One detective run's chain, cumulative usage, and injectable transport."""

    settings: LlmSettings
    model_role: str | None = None
    free_first: bool = True
    timeout: float = DEFAULT_TIMEOUT
    llm_fn: Callable[..., Any] | None = None
    call_budget: CallBudget | None = None
    strict_routing: bool = False
    turns: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    est_cost_usd: float = 0.0
    model_used: str | None = None
    errors: list[str] = field(default_factory=list)
    failed_models: set[str] = field(default_factory=set)
    call_log: list[dict[str, Any]] = field(default_factory=list)
    budget_exhausted: bool = False

    def chain(self) -> list[str]:
        return resolve_chain(
            self.settings, self.model_role, self.free_first, strict=self.strict_routing,
        )

    def switch_role(self, model_role: str, *, free_first: bool = False) -> None:
        """Switch to a stronger role mid-run while preserving token/cost totals."""
        resolve_chain(self.settings, model_role, free_first, strict=self.strict_routing)
        self.model_role = model_role
        self.free_first = free_first

    def _skip_cooled(self, chain: list[str]) -> list[str]:
        # A rate-limited router stays skipped for 10 min so Turn 0 pays 0.00s;
        # but if every free model is cooling we still probe rather than fail.
        fresh = [
            model for model in chain
            if not (
                model.partition("/")[0] == "freellmapi" and cooled_down(model)
            )
        ]
        return fresh or chain

    def _try_model(
        self, model_id: str, prepared: list[dict[str, Any]],
        messages: Sequence[Mapping[str, Any]], images: Sequence[str],
    ) -> dict[str, Any]:
        try:
            return self._one_model(model_id, prepared)
        except BudgetExceededError:
            raise
        except (LlmError, OSError, TimeoutError, ValueError, TypeError) as exc:
            if not (images and _is_payload_too_large(exc)):
                raise
            compact = attach_images(messages, _compact_images(images), max_side=COMPACT_IMAGE_SIDE)
            return self._one_model(model_id, compact)

    def ask_json(self, messages: Sequence[Mapping[str, Any]], images: Sequence[str] = ()) -> dict[str, Any]:
        """Try the chain in order; each model gets one JSON-repair attempt."""
        prepared = attach_images(messages, images)
        chain = self._skip_cooled(self.chain())
        # A dead model stays dead for the rest of this run: retrying a timed-out
        # free model on every turn cost ~55s per turn in live tests.
        if set(chain) <= self.failed_models:
            self.failed_models.clear()
        failures: list[str] = []
        for model_id in chain:
            if model_id in self.failed_models:
                continue
            try:
                payload = self._try_model(model_id, prepared, messages, images)
            except BudgetExceededError as exc:
                self.budget_exhausted = True
                self.errors.append(f"{model_id}: {exc}")
                raise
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
        if self.call_budget is not None:
            self.call_budget.reserve_call()
        t0 = time.perf_counter()
        try:
            reply = self._transport(model_id, messages)
            content = _reply_content(reply)
        except (LlmError, OSError, TimeoutError, ValueError, TypeError) as exc:
            self.call_log.append({
                "model_id": model_id,
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "est_cost_usd": 0.0,
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
            raise
        elapsed_s = round(time.perf_counter() - t0, 4)
        prompt_tokens, completion_tokens = _reply_usage(reply)
        in_rate, out_rate = self.settings.rates_for(model_id)
        call_cost = (
            prompt_tokens / 1_000_000 * in_rate + completion_tokens / 1_000_000 * out_rate
        )
        self.turns += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.est_cost_usd += call_cost
        if self.call_budget is not None:
            self.call_budget.record_cost(call_cost)
        self.call_log.append({
            "model_id": model_id,
            "elapsed_s": elapsed_s,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "est_cost_usd": round(call_cost, 6),
            "ok": True,
            "error": "",
        })
        return content

    def _transport(self, model_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        timeout = effective_timeout(model_id, self.timeout)
        if self.llm_fn is not None:
            try:
                raw = self.llm_fn(messages, timeout=timeout)
            except (RuntimeError, TimeoutError, OSError, ValueError) as exc:
                raise LlmError(f"injected llm failed: {exc}") from exc
            return _coerce_reply(raw)
        return http_chat(self.settings, model_id, messages, timeout)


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


def _is_payload_too_large(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "http 413" in msg or "request is too large" in msg or "payload too large" in msg


def _compact_images(images: Sequence[str]) -> list[str]:
    if len(images) <= 2:
        return list(images)
    return [images[0], images[-1]]


def attach_images(
    messages: Sequence[Mapping[str, Any]],
    images: Sequence[str],
    *,
    max_side: int = MAX_IMAGE_SIDE,
) -> list[dict[str, Any]]:
    """Attach data-URL blocks to the last user turn only (compact context)."""
    prepared = [dict(message) for message in messages]
    urls = [image_data_url(path, max_side=max_side) for path in images]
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
    settings: LlmSettings, model_role: str | None = None, free_first: bool = True,
    *, strict: bool = False,
) -> list[str]:
    """Free models first by default; strict=True keeps only explicit role models."""
    role_name = model_role or "vision"
    role_models = settings.roles.get(role_name)
    if role_models is None:
        raise ValueError(f"unknown model role: {role_name!r}")
    if strict:
        chain: list[str] = []
        seen: set[str] = set()
        for model_id in role_models:
            settings.provider_for(model_id)
            if model_id not in seen:
                seen.add(model_id)
                chain.append(model_id)
        if not chain:
            raise ValueError(f"strict role {role_name!r} has no configured models")
        return chain
    free = list(FREE_MODELS)
    paid = [model for model in role_models if model not in FREE_MODELS]
    if role_name == "vision":
        # Stable priority sort keeps the measured order while unknown extras trail.
        rank = {model: index for index, model in enumerate(PRIORITY_PAID)}
        paid.sort(key=lambda model: rank.get(model, len(PRIORITY_PAID)))
    ordered = [*free, *paid] if free_first else [*paid, *free]
    seen: set[str] = set()
    chain: list[str] = []
    for model_id in ordered:
        if model_id not in seen:
            seen.add(model_id)
            chain.append(model_id)
    return chain
