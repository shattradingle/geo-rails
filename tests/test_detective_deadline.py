"""Regression tests proving stalled intake/batch/loop calls respect deadlines."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _detective_deadline as dl
from geo_rails import _detective_intake as intake_mod
from geo_rails import detective as det
from geo_rails._detective_media import MediaInfo
from geo_rails.board import Board


def test_resolve_query_deadline_s(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEO_RAILS_QUERY_DEADLINE_S", raising=False)
    assert dl.resolve_query_deadline_s() == dl.DEFAULT_QUERY_DEADLINE_S
    monkeypatch.setenv("GEO_RAILS_QUERY_DEADLINE_S", "45.5")
    assert dl.resolve_query_deadline_s() == 45.5
    monkeypatch.setenv("GEO_RAILS_QUERY_DEADLINE_S", "0")
    assert dl.resolve_query_deadline_s() is None
    assert dl.resolve_query_deadline_s(12.0) == 12.0
    with pytest.raises(ValueError):
        dl.resolve_query_deadline_s(float("nan"))
    with pytest.raises(TypeError):
        dl.resolve_query_deadline_s(True)  # type: ignore[arg-type]


def test_turn0_intake_returns_cleanly_when_worker_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    img = tmp_path / "q.png"
    Image.new("RGB", (32, 32), (20, 40, 60)).save(img)
    release = threading.Event()

    def stalled(_ctx: det.ToolContext) -> dict:
        release.wait(2.0)
        return {"ok": True}

    monkeypatch.setattr(intake_mod, "_mask_worker", lambda _ctx: {"ok": False})
    monkeypatch.setattr(intake_mod, "_ocr_worker", lambda _ctx, _box=None: {"ok": True, "empty": True, "lines": []})
    monkeypatch.setattr(intake_mod, "_cues_worker", stalled)
    monkeypatch.setattr(intake_mod, "_plonk_worker", lambda _ctx: {"ok": False})
    monkeypatch.setattr(intake_mod, "_geoclip_worker", lambda _ctx: {"ok": False})
    monkeypatch.setattr(intake_mod, "_meta_worker", lambda _ctx: {"ok": False})
    monkeypatch.delenv("GEO_RAILS_REFERENCE_INDEX", raising=False)

    ctx = det.ToolContext(img, tmp_path, Board(tmp_path / "board.json"), auto_reverse=False)
    media = MediaInfo("image", str(img), 32, 32)
    started = time.monotonic()
    try:
        report = intake_mod.run_turn0_intake(
            media, ctx.board, ctx, auto_reverse=False, deadline=time.monotonic() + 0.15
        )
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert elapsed < 1.0
    assert report["cues"]["ok"] is False
    assert "TimeoutError" in report["cues"]["error"]


def test_execute_batch_returns_cleanly_when_tool_hangs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def dispatch(name: str, _args: dict, _ctx: det.ToolContext) -> det.ToolResult:
        if name == "street":
            release.wait(2.0)
        return det.ToolResult(name, True, {"ok": True})

    monkeypatch.setattr(det, "dispatch", dispatch)
    ctx = det.ToolContext(tmp_path / "q.png", tmp_path, Board(tmp_path / "board.json"))
    batch = [det.Action("", "street", {}), det.Action("", "match", {"candidate_id": "h01"})]
    started = time.monotonic()
    try:
        results = det._execute(batch, ctx, deadline=time.monotonic() + 0.15)
        elapsed = time.monotonic() - started
    finally:
        release.set()

    assert elapsed < 1.0
    assert not any(r.ok for r in results)
    assert "TimeoutError" in results[0].to_dict()["error"]
    assert "TimeoutError" in results[1].to_dict()["error"]


def test_investigate_clamps_llm_timeout_and_stops_on_expired_deadline(tmp_path: Path) -> None:
    img = tmp_path / "q.png"
    Image.new("RGB", (32, 32), (80, 90, 100)).save(img)
    seen_timeouts: list[float] = []

    def slow_llm(_messages: list[dict], timeout: float = 60.0) -> str:
        seen_timeouts.append(timeout)
        time.sleep(0.25)
        return '{"action":"nominatim","args":{"query":"London"}}'

    payload = det.investigate(
        str(img),
        str(tmp_path / "out"),
        max_steps=5,
        llm_fn=slow_llm,
        auto_intake=False,
        spot_snap=False,
        g3_tiebreak=False,
        deadline_s=0.15,
    )
    assert seen_timeouts and seen_timeouts[0] <= 0.2
    assert payload["error"] == "query_deadline_exceeded"
    assert payload["timeout_no_finish"] is True
    assert payload["tier"] == "ABSTAIN"
