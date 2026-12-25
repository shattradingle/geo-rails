"""Boundary tests for the zero-shot scorer: warm daemon first, subprocess second."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from geo_rails import _aidet_worker as worker
from geo_rails import _zeroshot as zs


def _image(tmp_path: Path) -> Path:
    path = tmp_path / "probe.png"
    path.write_bytes(b"not-a-real-png")
    return path


def _proc(stdout: str, code: int = 0, stderr: str = "") -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess([], code, stdout, stderr)


def test_validate_scores_rejects_short_long_and_non_finite():
    assert zs.validate_scores([0.25, 0.75], 2) == (0.25, 0.75)
    assert zs.validate_scores([1, 0], 2) == (1.0, 0.0)
    for bad in ([0.5], [0.5, 0.2, 0.3], "0.5", None, {0: 0.5}):
        with pytest.raises(zs.ZeroShotError):
            zs.validate_scores(bad, 2)
    for bad in ([True, 0.4], ["0.4", 0.6], [float("nan"), 0.5], [1.2, -0.1]):
        with pytest.raises(zs.ZeroShotError):
            zs.validate_scores(bad, 2)


def test_parse_scores_uses_last_line_and_rejects_garbage():
    assert zs.parse_scores('[0.2, 0.8]', 2) == (0.2, 0.8)
    assert zs.parse_scores("loading weights\n[0.2, 0.8]\n", 2) == (0.2, 0.8)
    with pytest.raises(zs.ZeroShotError, match="printed nothing"):
        zs.parse_scores("  \n", 2)
    with pytest.raises(zs.ZeroShotError, match="not JSON"):
        zs.parse_scores("Traceback", 2)


def test_normalize_prompts_strips_and_rejects_empty_or_huge():
    assert zs.normalize_prompts([" a street ", "b"]) == ("a street", "b")
    with pytest.raises(ValueError):
        zs.normalize_prompts([])
    with pytest.raises(ValueError):
        zs.normalize_prompts(["good", "   "])
    with pytest.raises(ValueError, match="at most"):
        zs.normalize_prompts(["x"] * (zs.MAX_PROMPTS + 1))


def test_payload_allowlists_model_and_parses_typed_request(tmp_path: Path):
    image = _image(tmp_path)
    request = zs.ScoreRequest.from_payload(
        {"image": str(image), "prompts": [" a b "]}
    )
    assert request.model == zs.MODEL
    assert request.prompts == ("a b",)
    assert request.to_payload()["model"] == zs.MODEL
    for bad in (
        {"image": str(image), "prompts": ["a"], "model": "openai/clip-vit-base-patch32"},
        {"image": str(image), "prompts": ["a"], "model": 7},
        {"image": "", "prompts": ["a"]},
        {"image": str(image), "prompts": "a"},
        {"image": str(image), "prompts": ["a", 3]},
    ):
        with pytest.raises(ValueError):
            zs.ScoreRequest.from_payload(bad)


def test_worker_scores_rejects_foreign_model_before_loading(tmp_path: Path) -> None:
    class Cache:
        def __init__(self) -> None:
            self.loads = 0

        def get(self, name: str, builder: object) -> object:
            self.loads += 1
            return builder()  # type: ignore[operator]

    cache = Cache()
    payload = {"image": str(_image(tmp_path)), "prompts": ["a"], "model": "other/clip"}
    with pytest.raises(ValueError, match="model must be"):
        zs.worker_scores(cache, payload)
    assert cache.loads == 0
    with pytest.raises(FileNotFoundError):
        zs.worker_scores(cache, {"image": str(tmp_path / "gone.png"), "prompts": ["a"]})


def test_op_is_registered_in_the_daemon() -> None:
    with pytest.raises(ValueError, match="model must be"):
        worker.dispatch("streetclip_scores", {"image": "x", "prompts": ["a"], "model": "other"})


def test_warm_daemon_answers_without_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(zs, "call_aidet", lambda *a, **kw: {"scores": [0.4, 0.6]})
    monkeypatch.setattr(
        zs.subprocess, "run", lambda *a, **kw: pytest.fail("subprocess ran")
    )
    got = zs.score_prompts(_image(tmp_path), ["a", "b"])
    assert got == (0.4, 0.6)


def test_warm_outage_falls_back_to_one_shot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess:
        calls.append(argv)
        return _proc("[0.1, 0.9]\n")

    monkeypatch.setattr(zs, "call_aidet", lambda *a, **kw: None)
    monkeypatch.setattr(zs, "AIDET_PYTHON", Path(__file__))
    monkeypatch.setattr(zs.subprocess, "run", fake_run)
    assert zs.score_prompts(_image(tmp_path), ["a", "b"]) == (0.1, 0.9)
    assert len(calls) == 1


def test_warm_malformed_vector_is_loud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(zs, "call_aidet", lambda *a, **kw: {"scores": [0.5]})
    monkeypatch.setattr(
        zs.subprocess, "run", lambda *a, **kw: pytest.fail("silent fallback")
    )
    with pytest.raises(zs.ZeroShotError):
        zs.score_prompts(_image(tmp_path), ["a", "b"])


def test_worker_error_and_timeout_are_typed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    image = _image(tmp_path)
    monkeypatch.setattr(zs, "call_aidet", lambda *a, **kw: None)
    monkeypatch.setattr(zs, "AIDET_PYTHON", Path(__file__))
    monkeypatch.setattr(
        zs.subprocess, "run", lambda *a, **kw: _proc("", 3, "CUDA out of memory")
    )
    with pytest.raises(zs.ZeroShotError, match="CUDA out of memory"):
        zs.score_prompts(image, ["a"])

    def boom(*args: object, **kwargs: object) -> subprocess.CompletedProcess:
        raise subprocess.TimeoutExpired(cmd="python", timeout=1.0)

    monkeypatch.setattr(zs.subprocess, "run", boom)
    with pytest.raises(TimeoutError):
        zs.score_prompts(image, ["a"], timeout=1.0)


def test_explicit_interpreter_skips_the_daemon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe = tmp_path / "python"
    exe.write_text("")
    monkeypatch.setattr(zs, "call_aidet", lambda *a, **kw: pytest.fail("warm path used"))
    monkeypatch.setattr(zs.subprocess, "run", lambda *a, **kw: _proc("[0.5, 0.5]"))
    assert zs.score_prompts(_image(tmp_path), ["a", "b"], python_exe=exe) == (0.5, 0.5)


def test_main_reports_usage_and_errors(tmp_path: Path, capsys, monkeypatch) -> None:
    assert zs.main([]) == 2
    assert "usage" in capsys.readouterr().err

    monkeypatch.setattr(zs, "call_aidet", lambda *a, **kw: None)
    monkeypatch.setattr(zs, "AIDET_PYTHON", Path(__file__))
    monkeypatch.setattr(zs.subprocess, "run", lambda *a, **kw: _proc("[0.5]"))
    assert zs.main([str(_image(tmp_path)), "a"]) == 0
    assert json.loads(capsys.readouterr().out) == {"scores": [0.5]}
