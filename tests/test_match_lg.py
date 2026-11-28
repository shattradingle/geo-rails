import json
import subprocess
from pathlib import Path

import pytest

from geo_rails import match_lg


def test_parse_payload_roundtrip():
    payload = {
        "feature": "superpoint",
        "results": [
            {"path": "a.png", "matches": 30, "inliers": 22, "error": None},
            {"path": "b.png", "matches": 0, "inliers": 0, "error": "OSError: x"},
        ],
    }
    hits = match_lg.parse_payload(json.dumps(payload))
    assert [(h.path, h.matches, h.inliers) for h in hits] == [
        ("a.png", 30, 22),
        ("b.png", 0, 0),
    ]
    assert hits[1].error


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "{not json",
        json.dumps([]),
        json.dumps({"results": []}),
        json.dumps({"results": [{"path": "", "matches": 1, "inliers": 1}]}),
        json.dumps({"results": [{"path": "a", "matches": True, "inliers": 1}]}),
        json.dumps({"results": [{"path": "a", "matches": 1, "inliers": 2}]}),
        json.dumps({"results": [{"path": "a", "matches": 1, "inliers": -1}]}),
        json.dumps(
            {"results": [{"path": "a", "matches": 1, "inliers": 1, "error": 2}]}
        ),
    ],
)
def test_parse_payload_rejects_malformed(stdout):
    with pytest.raises(match_lg.LightGlueError):
        match_lg.parse_payload(stdout)


def test_match_lightglue_batches_candidates(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    target.write_bytes(b"x")
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    seen = {}

    def run(cmd, **_kwargs):
        seen["cmd"] = cmd
        payload = {
            "results": [
                {"path": str(first), "matches": 12, "inliers": 9, "error": None},
                {"path": str(second), "matches": 0, "inliers": 0, "error": None},
            ]
        }
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr(match_lg.subprocess, "run", run)
    hits = match_lg.match_lightglue(target, [first, second], python_exe=Path(__file__))
    assert [h.inliers for h in hits] == [9, 0]
    assert seen["cmd"].count("--worker") == 1
    assert str(first) in seen["cmd"] and str(second) in seen["cmd"]


def test_match_lightglue_passes_timeout(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    target.write_bytes(b"x")
    seen = {}

    def run(cmd, **kwargs):
        seen.update(kwargs)
        return subprocess.CompletedProcess(
            cmd,
            0,
            json.dumps(
                {"results": [{"path": "a", "matches": 1, "inliers": 1, "error": None}]}
            ),
            "",
        )

    monkeypatch.setattr(match_lg.subprocess, "run", run)
    match_lg.match_lightglue(target, [target], timeout=7.5, python_exe=Path(__file__))
    assert seen["timeout"] == 7.5


def test_match_lightglue_rejects_bad_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        match_lg.match_lightglue(tmp_path / "missing.png", [tmp_path / "a.png"])
    target = tmp_path / "t.png"
    target.write_bytes(b"x")
    with pytest.raises(ValueError):
        match_lg.match_lightglue(target, [])
    with pytest.raises(match_lg.LightGlueError):
        match_lg.match_lightglue(target, [target], feature="nope")
    with pytest.raises(match_lg.LightGlueError):
        match_lg.match_lightglue(
            target, [target], python_exe=tmp_path / "missing-python"
        )


def test_match_lightglue_reports_worker_failure(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    target.write_bytes(b"x")

    def timeout(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(match_lg.subprocess, "run", timeout)
    with pytest.raises(match_lg.LightGlueError, match="exceeded"):
        match_lg.match_lightglue(target, [target], python_exe=Path(__file__))

    def failed(cmd, **_kwargs):
        return subprocess.CompletedProcess(cmd, 3, "", "model crashed")

    monkeypatch.setattr(match_lg.subprocess, "run", failed)
    with pytest.raises(match_lg.LightGlueError, match="rc=3"):
        match_lg.match_lightglue(target, [target], python_exe=Path(__file__))
