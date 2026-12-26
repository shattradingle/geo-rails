"""Regression tests for propagating caller LLM settings to spot_snap stage2 VLM."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from geo_rails import _spot_snap_stage2 as stage2
from geo_rails import detective
from geo_rails._detective_llm import LlmSettings, Provider


def _custom_settings() -> LlmSettings:
    provider = Provider(
        "freellmapi_local",
        "http://127.0.0.1:3001/v1/chat/completions",
        (),
        (),
        {},
        {"gemini-3.5-flash-lite": (0.0, 0.0)},
    )
    return LlmSettings(
        {"freellmapi_local": provider},
        {"vision": ("freellmapi_local/gemini-3.5-flash-lite",)},
        Path("/tmp/custom_roles.json"),
    )


def test_stage2_default_vlm_uses_caller_settings_without_default_file(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setenv("GEO_LLM_ROLES_PATH", str(tmp_path / "does_not_exist.json"))
    seen: dict[str, Any] = {}

    class _FakeSession:
        def __init__(
            self,
            settings: Any,
            role: str | None = None,
            free_first: bool = True,
            *,
            timeout: float = 45.0,
            call_budget: Any = None,
            strict_routing: bool = False,
        ) -> None:
            seen["settings"] = settings
            seen["role"] = role
            seen["free_first"] = free_first
            seen["timeout"] = timeout
            seen["call_budget"] = call_budget
            seen["strict_routing"] = strict_routing

        def ask_json(self, messages: list[dict[str, Any]], *, images: list[str]) -> dict[str, Any]:
            seen["images"] = images
            return {"best_index": 0}

    monkeypatch.setattr("geo_rails._detective_llm.LlmSession", _FakeSession)
    custom = _custom_settings()
    budget = object()
    reply = stage2.default_vlm(
        tmp_path / "q.jpg",
        [str(tmp_path / "v0.jpg")],
        12.5,
        settings=custom,
        free_first=False,
        call_budget=budget,
        strict_routing=True,
    )
    assert reply == {"best_index": 0}
    assert seen["settings"] is custom
    assert seen["free_first"] is False
    assert seen["call_budget"] is budget
    assert seen["strict_routing"] is True
    assert seen["timeout"] == 12.5


def test_detective_verify_proposal_forwards_vlm_fn_to_spot_snap(
    tmp_path: Path, monkeypatch: Any
) -> None:
    captured: dict[str, Any] = {}

    def _fake_snap(board: Any, trace: Any, ctx: Any, proposed_id: Any, tier: Any, **kwargs: Any) -> dict[str, Any]:
        captured["vlm_fn"] = kwargs.get("vlm_fn")
        return {"ran": False, "snapped": False, "reason": "stub"}

    monkeypatch.setattr(detective, "verify_unmatched_or_top_pin", lambda *a, **kw: False)
    monkeypatch.setattr(detective, "verify_rival_control", lambda *a, **kw: False)
    monkeypatch.setattr(detective, "maybe_spot_snap", _fake_snap)

    sentinel = lambda q, v, t: {"best_index": -1}  # noqa: E731
    res = detective._verify_proposal(None, [], None, None, "h01", "RING", vlm_fn=sentinel)
    assert res["reason"] == "stub"
    assert captured["vlm_fn"] is sentinel
