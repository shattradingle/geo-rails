"""Red-first regression tests for HTTP 413 payload-too-large compact image retry."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from geo_rails._detective_llm import LlmError, LlmSession, LlmSettings, Provider


def _make_jpg(path: Path, size: tuple[int, int] = (1200, 900)) -> str:
    img = Image.new("RGB", size, (120, 140, 160))
    img.save(path, format="JPEG", quality=90)
    return str(path)


def _settings() -> LlmSettings:
    provider = Provider("freellmapi_local", "http://127.0.0.1:3001", (), (), {}, {})
    return LlmSettings(
        {"freellmapi_local": provider},
        {"vision-high": ("freellmapi_local/qwen3.8-27b", "freellmapi_local/gemma-4-31b-it")},
        Path("<test>"),
    )


def _decode_image_dims(messages: list[dict[str, Any]]) -> list[tuple[int, int]]:
    dims: list[tuple[int, int]] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "image_url":
                continue
            url = str((block.get("image_url") or {}).get("url") or "")
            _, _, b64 = url.partition(",")
            with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
                dims.append(im.size)
    return dims


def test_http_413_retries_same_model_with_compact_images(tmp_path: Path) -> None:
    imgs = [_make_jpg(tmp_path / f"img_{i}.jpg") for i in range(3)]
    calls: list[tuple[str, list[tuple[int, int]]]] = []

    def fake_invoke(self: LlmSession, model_id: str, messages: list[dict[str, Any]]) -> str:
        dims = _decode_image_dims(messages)
        calls.append((model_id, dims))
        if len(calls) == 1:
            raise LlmError(
                'freellmapi_local HTTP 413: {"error":{"message":"The request is too large for every routed candidate"}}'
            )
        return json.dumps({"action": "finish", "args": {"candidate_id": None, "proposed_tier": "ABSTAIN", "summary": "ok"}})

    session = LlmSession(_settings(), model_role="vision-high", free_first=False, strict_routing=True)
    session._invoke = fake_invoke.__get__(session, LlmSession)  # type: ignore[method-assign]

    payload = session.ask_json(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "turn"}],
        images=imgs,
    )
    assert payload["action"] == "finish"
    assert session.model_used == "freellmapi_local/qwen3.8-27b"
    assert "freellmapi_local/qwen3.8-27b" not in session.failed_models
    assert len(calls) == 2
    assert calls[0][0] == "freellmapi_local/qwen3.8-27b"
    assert calls[1][0] == "freellmapi_local/qwen3.8-27b"
    # First attempt sent all 3 images at 896px; retry compacted to <=2 images at <=512px.
    assert len(calls[0][1]) == 3 and max(calls[0][1][0]) == 896
    assert len(calls[1][1]) <= 2 and max(max(w, h) for w, h in calls[1][1]) <= 512


def test_non_413_error_falls_back_immediately_without_compact_retry(tmp_path: Path) -> None:
    imgs = [_make_jpg(tmp_path / "q.jpg")]
    seen_models: list[str] = []

    def fake_invoke(self: LlmSession, model_id: str, messages: list[dict[str, Any]]) -> str:
        seen_models.append(model_id)
        if model_id.endswith("qwen3.8-27b"):
            raise LlmError("freellmapi_local HTTP 429: rate limited")
        return json.dumps({"action": "finish", "args": {"candidate_id": None, "proposed_tier": "ABSTAIN", "summary": "ok"}})

    session = LlmSession(_settings(), model_role="vision-high", free_first=False, strict_routing=True)
    session._invoke = fake_invoke.__get__(session, LlmSession)  # type: ignore[method-assign]

    payload = session.ask_json(
        [{"role": "system", "content": "sys"}, {"role": "user", "content": "turn"}],
        images=imgs,
    )
    assert payload["action"] == "finish"
    assert seen_models == ["freellmapi_local/qwen3.8-27b", "freellmapi_local/gemma-4-31b-it"]
    assert "freellmapi_local/qwen3.8-27b" in session.failed_models
