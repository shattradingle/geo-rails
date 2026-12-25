"""Adversarial tests for geo-rails self-improvement lab and zero-malware weight guard."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _safe_weights as sw
from geo_rails.board import Board
from geo_rails.lab_budget import (
    BudgetExceededError,
    SprintBudget,
    search_safe_hf_models,
)
from geo_rails.lab_score import compare_scores, precision_ok, rainbolt_index
from scripts import auto_improve, pull_exam, replay_lab


def _make_safetensors_bytes(tensor_name: str = "w", values: bytes = b"\x00" * 16) -> bytes:
    header = json.dumps({
        "__metadata__": {"format": "pt"},
        tensor_name: {"dtype": "F32", "shape": [4], "data_offsets": [0, len(values)]},
    }).encode("utf-8")
    return struct.pack("<Q", len(header)) + header + values


def test_rainbolt_index_and_precision_veto() -> None:
    v11 = {"under_100m_pct": 14.0, "under_1km_pct": 50.0, "under_25km_pct": 70.0, "confirmed_pct": 10.0, "confirmed_precision_pct": 60.0}
    v14b = {"under_100m_pct": 30.0, "under_1km_pct": 46.0, "under_25km_pct": 60.0, "confirmed_pct": 22.0, "confirmed_precision_pct": 90.91}
    assert rainbolt_index(v11) == 41.6
    assert rainbolt_index(v14b) == 43.8
    assert precision_ok(v11) is False
    assert precision_ok(v14b) is True

    vetoed = compare_scores(v11, {**v14b, "confirmed_precision_pct": 85.0})
    assert vetoed.accepted is False
    assert "precision veto" in vetoed.reason

    accepted = compare_scores(v11, v14b)
    assert accepted.accepted is True


def test_lab_rejects_unmeasured_invalid_and_rounded_up_precision():
    gain = {"under_100m_pct": 50.0, "confirmed_pct": 10.0, "confirmed_precision_pct": 90.0}
    for invalid in (
        {"confirmed_pct": 0.0},
        {"confirmed_precision_pct": None},
        {"confirmed_precision_pct": float("inf")},
        {"confirmed_count": 0, "confirmed_within_100m_count": 0},
        {"confirmed_count": 3009, "confirmed_within_100m_count": 2708},
    ):
        verdict = compare_scores({}, {**gain, **invalid})
        assert not verdict.accepted and not verdict.precision_ok
    assert precision_ok({**gain, "confirmed_count": 10, "confirmed_within_100m_count": 9})


def test_safe_weights_blocks_disguised_pickles_bombs_and_oob_tensors(tmp_path: Path) -> None:
    pkl = tmp_path / "evil.safetensors"
    pkl.write_bytes(b"\x80\x04\x95\x10\x00\x00\x00\x00posix\nsystem")
    with pytest.raises(sw.UnsafeWeightError, match="pickle/zip"):
        sw.verify_safetensors(pkl)

    zip_ckpt = tmp_path / "zip.safetensors"
    zip_ckpt.write_bytes(b"PK\x03\x04" + b"\x00" * 32)
    with pytest.raises(sw.UnsafeWeightError, match="pickle/zip"):
        sw.verify_safetensors(zip_ckpt)

    oob = tmp_path / "oob.safetensors"
    hdr = json.dumps({"w": {"dtype": "F32", "shape": [10], "data_offsets": [0, 9999]}}).encode()
    oob.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 16)
    with pytest.raises(sw.UnsafeWeightError, match="exceed"):
        sw.verify_safetensors(oob)

    good = tmp_path / "clean.safetensors"
    good.write_bytes(_make_safetensors_bytes())
    parsed = sw.verify_safetensors(good)
    assert "w" in parsed


def test_safe_hf_pull_rejects_custom_code_sha_mismatch_and_oversize(tmp_path: Path) -> None:
    raw_weights = _make_safetensors_bytes()
    good_sha = hashlib.sha256(raw_weights).hexdigest()

    class FakeResp:
        def __init__(self, status: int, body: bytes | dict, content_iter: bool = False):
            self.status_code = status
            self._body = body
            self._iter = content_iter

        def json(self):
            return self._body

        def iter_content(self, chunk_size: int = 1024):
            yield self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    class FakeSession:
        def __init__(self, api_payload: dict, file_bytes: bytes = raw_weights):
            self.api_payload = api_payload
            self.file_bytes = file_bytes

        def get(self, url: str, **_kw):
            if "/api/models/" in url:
                return FakeResp(200, self.api_payload)
            if url.endswith("config.json"):
                return FakeResp(200, b'{"architectures": ["CLIPModel"]}', True)
            return FakeResp(200, self.file_bytes, True)

    with pytest.raises(sw.UnsafeWeightError, match="auto_map"):
        sw.inspect_hf_repo("evil/model", session=FakeSession({"config": {"auto_map": {"AutoModel": "m.M"}}, "siblings": [{"rfilename": "model.safetensors", "size": 100}]}))

    with pytest.raises(sw.UnsafeWeightError, match="executable/pickle"):
        sw.inspect_hf_repo("evil/py", session=FakeSession({"siblings": [{"rfilename": "modeling_custom.py", "size": 100}, {"rfilename": "model.safetensors", "size": 100}]}))

    with pytest.raises(sw.UnsafeWeightError, match="exceeds limit"):
        sw.inspect_hf_repo("big/model", session=FakeSession({"siblings": [{"rfilename": "model.safetensors", "size": sw.MAX_MODEL_BYTES + 1}]}))

    with pytest.raises(sw.UnsafeWeightError, match="SHA256 mismatch"):
        sw.pull_safe_hf_repo(
            "bad/sha", tmp_path,
            session=FakeSession({"siblings": [{"rfilename": "model.safetensors", "lfs": {"size": len(raw_weights), "sha256": "0" * 64}}]}),
        )

    out_dir = sw.pull_safe_hf_repo(
        "good/model", tmp_path,
        session=FakeSession({"siblings": [
            {"rfilename": "config.json", "size": 30},
            {"rfilename": "model.safetensors", "lfs": {"size": len(raw_weights), "sha256": good_sha}},
        ]}),
    )
    assert (out_dir / "model.safetensors").is_file()


def test_search_safe_hf_models_filters_unsafe_repos() -> None:
    class FakeResp:
        def __init__(self, status: int, body):
            self.status_code = status
            self._body = body

        def json(self):
            return self._body

    class FakeSession:
        def get(self, url: str, params=None, **_kw):
            if isinstance(params, dict) and "search" in params:
                return FakeResp(200, [
                    {"id": "good/geo", "downloads": 500},
                    {"id": "bad/pkl", "downloads": 9999},
                ])
            if "good/geo" in url:
                return FakeResp(200, {"siblings": [{"rfilename": "model.safetensors", "size": 1024}]})
            return FakeResp(200, {"siblings": [{"rfilename": "pytorch_model.bin", "size": 1024}]})

    found = search_safe_hf_models(("geoclip",), session=FakeSession())
    assert [row["repo_id"] for row in found] == ["good/geo"]


def test_audit_patch_safety_catches_malware_vectors() -> None:
    bad_diff = "\n".join([
        "+++ b/geo_rails/evil.py",
        "+model = AutoModel.from_pretrained(repo, trust_remote_code=True)",
        "+data = torch.load('ckpt.pt', map_location='cpu')",
        "+obj = pickle.loads(raw)",
    ])
    findings = sw.audit_patch_safety(bad_diff)
    assert len(findings) == 3
    assert sw.audit_patch_safety("+++ b/geo_rails/ok.py\n+x = 1\n") == []
    locked = sw.audit_patch_safety("+++ b/scripts/eval_blind.py\n+x = 1\n")
    assert len(locked) == 1 and "locked harness" in locked[0]
    deleted = sw.audit_patch_safety("--- a/geo_rails/lab_score.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-x=1\n")
    assert len(deleted) == 1 and "locked harness" in deleted[0]
    shell_call = sw.audit_patch_safety("+++ b/geo_rails/evil2.py\n+os.system('id')\n+ctypes.CDLL('x')\n")
    assert len(shell_call) == 2
    assert sw.audit_patch_safety("+++ b/geo_rails/_aidet_worker.py\n+vision = model.eval()\n") == []
    assert len(sw.audit_patch_safety("+++ b/geo_rails/evil3.py\n+eval('1+1')\n")) == 1


def test_pull_exam_strips_exif_and_enforces_separation(tmp_path: Path) -> None:
    src = tmp_path / "with_exif.jpg"
    img = Image.new("RGB", (64, 64), (50, 90, 140))
    exif = Image.Exif()
    exif[271] = "SecretCam"
    img.save(src, format="JPEG", exif=exif)

    stripped = tmp_path / "clean.jpg"
    pull_exam.strip_exif_jpeg(src, stripped)
    with Image.open(stripped) as reloaded:
        assert len(reloaded.getexif()) == 0

    assert pull_exam.too_close(51.500, -0.100, [(51.510, -0.100)]) is True
    assert pull_exam.too_close(51.500, -0.100, [(52.500, -0.100)]) is False


def test_replay_lab_evaluates_saved_runs_at_zero_cost(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "p01", "image": "p01.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"]}) + "\n")
    run_dir = tmp_path / "runs" / "p01"
    run_dir.mkdir(parents=True)
    board = Board(run_dir / "board.json")
    board.add_candidate("h01", "exact hit", 51.5, -0.1)
    board.save()
    (run_dir / "investigate.json").write_text(json.dumps({
        "tier": "RING",
        "final": {"candidate_id": "p99", "lat": 40.0, "lon": 10.0},
        "steps": 5,
        "est_cost_usd": 0.05,
        "trace": [{"step": 0, "action": "nominatim", "ok": True, "result": {"candidates": [{"candidate_id": "h01", "lat": 51.5, "lon": -0.1}]}}],
    }))
    out = replay_lab.replay_runs(manifest, tmp_path / "runs", live_snap=False)
    assert out["ok"] is True
    assert out["before_metrics"]["rainbolt_index"] == 0.0
    assert out["after_metrics"]["rainbolt_index"] == 100.0
    assert out["verdict"]["delta"] == 100.0


def test_sprint_budget_hard_cap() -> None:
    budget = SprintBudget(max_usd=5.0)
    budget.record("slice_5", 4.6)
    with pytest.raises(BudgetExceededError):
        budget.ensure_can_spend(0.5, "slice_10")
    with pytest.raises(BudgetExceededError):
        budget.record("overflow", 0.5)


def test_worktree_tournament_reverts_unsafe_and_keeps_winner(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "geo_rails").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "scripts").mkdir()
    (repo / "geo_rails/__init__.py").write_text("SCORE = 0\n")
    (repo / "scripts/noop.py").write_text("X = 0\n")
    (repo / "tests/test_v14_upgrades.py").write_text("def test_ok():\n    assert True\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@localhost"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(json.dumps({"id": "b01", "image": "b01.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"]}) + "\n")
    base_report = tmp_path / "base.json"
    base_report.write_text(json.dumps({
        "metrics": {"under_100m_pct": 20.0, "under_1km_pct": 40.0, "under_25km_pct": 60.0, "confirmed_pct": 10.0, "confirmed_precision_pct": 100.0},
        "predictions": [{"id": "b01", "lat": 40.0, "lon": 10.0, "tier": "RING"}],
    }))
    hyps = tmp_path / "hyps.json"
    hyps.write_text(json.dumps(["evil untracked pickle", "good fix"]))

    edit_script = tmp_path / "edit.py"
    edit_script.write_text(
        "import pathlib, sys\n"
        "wt, hyp = pathlib.Path(sys.argv[1]), sys.argv[2]\n"
        "if 'evil' in hyp:\n"
        "    (wt / 'geo_rails/backdoor.py').write_text('import pickle; x = pickle.loads(b\"\")\\n')\n"
        "else:\n"
        "    (wt / 'geo_rails/__init__.py').write_text('SCORE = 1\\n')\n"
    )
    eval_script = tmp_path / "eval.py"
    eval_script.write_text(
        "import json\n"
        "print(json.dumps({'metrics': {'n': 1, 'mean_cost_usd': 0.1, 'under_100m_pct': 60.0, 'under_1km_pct': 70.0, 'under_25km_pct': 80.0, 'confirmed_pct': 40.0, 'confirmed_precision_pct': 100.0}}))\n"
    )

    out = auto_improve.run_tournament(
        repo, base_report, manifest, hypotheses_path=hyps, branches=2, slice_limit=1,
        max_usd=1.0,
        edit_cmd=f"{sys.executable} {edit_script} {{worktree}} {{hypothesis}}",
        eval_cmd=f"{sys.executable} {eval_script}",
    )
    assert out["merged"] is not None, json.dumps(out["outcomes"])
    assert out["merged"]["hypothesis"] == "good fix"
    assert len(out["outcomes"]) == 2
    assert out["outcomes"][0]["kept"] is False
    assert "safety gate" in out["outcomes"][0]["reason"]
    assert "SCORE = 1" in (repo / "geo_rails/__init__.py").read_text()
    assert "evil untracked pickle" in (repo / "DEAD_ENDS.md").read_text()
    assert "KEPT" in (repo / "LAB_LOG.md").read_text()


def test_multi_round_loop_unseen_gate_and_budget_stop(tmp_path: Path) -> None:
    from geo_rails.lab_loop import run_multi_round_loop

    repo = tmp_path / "repo"
    (repo / "geo_rails").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "tests").mkdir()
    (repo / "geo_rails/__init__.py").write_text("SCORE = 0\n")
    (repo / "scripts/noop.py").write_text("X = 0\n")
    (repo / "tests/test_v14_upgrades.py").write_text("def test_ok():\n    assert True\n")
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@localhost"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)

    manifest = tmp_path / "m.jsonl"
    manifest.write_text(json.dumps({"id": "b01", "image": "b.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"]}) + "\n")
    unseen_man = tmp_path / "u.jsonl"
    unseen_man.write_text(manifest.read_text())
    base_rep = tmp_path / "base.json"
    base_rep.write_text(json.dumps({"metrics": {"under_100m_pct": 20.0, "under_1km_pct": 40.0, "under_25km_pct": 60.0, "confirmed_pct": 10.0, "confirmed_precision_pct": 100.0}, "predictions": []}))
    unseen_rep = tmp_path / "unseen_base.json"
    unseen_rep.write_text(json.dumps({"metrics": {"under_100m_pct": 40.0, "under_1km_pct": 50.0, "under_25km_pct": 60.0, "confirmed_pct": 20.0, "confirmed_precision_pct": 100.0}}))

    hyps = tmp_path / "h.json"
    hyps.write_text(json.dumps(["overfit_slice_only", "overfit_slice_only_2"]))
    ed = tmp_path / "ed.py"
    ed.write_text("import pathlib, sys\np = pathlib.Path(sys.argv[1]) / 'geo_rails/__init__.py'\np.write_text(p.read_text() + '# touch\\n')\n")
    ev_slice = tmp_path / "ev_s.py"
    ev_slice.write_text("import json; print(json.dumps({'metrics': {'n': 1, 'mean_cost_usd': 0.15, 'under_100m_pct': 60.0, 'under_1km_pct': 60.0, 'under_25km_pct': 70.0, 'confirmed_pct': 30.0, 'confirmed_precision_pct': 100.0}}))\n")
    ev_unseen = tmp_path / "ev_u.py"
    ev_unseen.write_text("import json; print(json.dumps({'metrics': {'n': 1, 'mean_cost_usd': 0.15, 'under_100m_pct': 10.0, 'under_1km_pct': 20.0, 'under_25km_pct': 30.0, 'confirmed_pct': 10.0, 'confirmed_precision_pct': 100.0}}))\n")

    out = run_multi_round_loop(
        repo, base_rep, manifest, auto_improve.run_tournament,
        rounds=5, stop_after_no_gain=2, max_usd=5.0, slice_limit=1,
        unseen_baseline_path=unseen_rep, unseen_manifest=unseen_man, unseen_limit=1,
        hypotheses_path=hyps, branches=1,
        edit_cmd=f"{sys.executable} {ed} {{worktree}}",
        eval_cmd=f"{sys.executable} {ev_slice}",
        unseen_eval_cmd=f"{sys.executable} {ev_unseen}",
    )
    assert out["rounds_completed"] == 2
    assert "no_gain_limit" in out["stop_reason"]
    assert "unseen gate rejected" in (repo / "DEAD_ENDS.md").read_text()
