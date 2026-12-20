"""G3 coordinate-to-image scoring: boundary validation, op wiring, gate tie-break.

The torch maths is exercised in the aidet venv (the zero venv has no torch), so
that one test shells out; everything else stays in-process.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from geo_rails import _aidet_geoclip_ops, _geoclip_types, geoclip
from geo_rails._detective_gate import enforce_proof_gate
from geo_rails.board import Board

ROOT = Path(__file__).resolve().parents[1]
AIDET = Path.home() / ".venvs/aidet/bin/python"


def _query(tmp_path: Path) -> Path:
    image = tmp_path / "query.jpg"
    image.write_bytes((ROOT / "tests" / "test_geoclip.py").read_bytes()[:32])
    return image


@pytest.mark.parametrize("bad", [
    "51.5,-0.1",
    51.5,
    None,
    [(51.5,)],
    [(51.5, -0.1, 3)],
    [(51.5, "-0.1")],
    [(True, -0.1)],
    [(float("nan"), -0.1)],
    [(91.0, 0.0)],
    [(-90.5, 0.0)],
    [(0.0, 181.0)],
    [(0.0, -180.5)],
])
def test_coord_pairs_rejects_bad_boundaries(bad) -> None:
    with pytest.raises((TypeError, ValueError)):
        _geoclip_types.coord_pairs(bad)


def test_coord_pairs_accepts_poles_and_dateline() -> None:
    got = _geoclip_types.coord_pairs([(90.0, 180.0), (-90.0, -180.0), [0, 0]])
    assert got == ((90.0, 180.0), (-90.0, -180.0), (0.0, 0.0))
    assert _geoclip_types.coord_pairs([]) == ()


@pytest.mark.parametrize("payload,expected", [
    ({}, 1),
    ({"scores": "0.5"}, 1),
    ({"scores": [0.5]}, 2),
    ({"scores": [0.5, float("nan")]}, 2),
])
def test_parse_score_payload_rejects_malformed(payload, expected) -> None:
    with pytest.raises((TypeError, ValueError)):
        _geoclip_types.parse_score_payload(payload, expected)


def test_parse_score_payload_roundtrip() -> None:
    assert _geoclip_types.parse_score_payload({"scores": [1, -0.25]}, 2) == [1.0, -0.25]


def test_score_coords_returns_none_when_the_daemon_is_disabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEO_DISABLE_AIDET_WORKER", "1")
    store = tmp_path / "geoclip"
    monkeypatch.setenv("GEO_RAILS_GEOCLIP_DIR", str(store))
    assert geoclip.score_coords(_query(tmp_path), [(51.5, -0.1)]) is None
    assert not store.exists()  # no weight wrangling for a disabled daemon


def test_score_coords_passes_scores_through(tmp_path: Path, monkeypatch) -> None:
    calls: list[dict] = []

    def fake_call(op, payload, timeout=60.0):
        calls.append({"op": op, "payload": payload, "timeout": timeout})
        return {"scores": [0.71, -0.2]}

    monkeypatch.setattr(geoclip, "call_aidet", fake_call)
    got = geoclip.score_coords(_query(tmp_path), [(51.5, -0.1), (35.7, 139.7)], timeout=5.0)
    assert got == [0.71, -0.2]
    assert calls[0]["op"] == "geoclip_score"
    assert calls[0]["payload"]["coords"] == [[51.5, -0.1], [35.7, 139.7]]
    assert calls[0]["timeout"] == 5.0


def test_score_coords_validates_before_talking_to_the_daemon(
    tmp_path: Path, monkeypatch
) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("daemon must not be contacted")

    monkeypatch.setattr(geoclip, "call_aidet", boom)
    with pytest.raises(ValueError):
        geoclip.score_coords(_query(tmp_path), [(120.0, 0.0)])
    with pytest.raises(ValueError):
        geoclip.score_coords(_query(tmp_path), [(1.0, 2.0)], timeout=0.0)
    with pytest.raises(FileNotFoundError):
        geoclip.score_coords(tmp_path / "nope.jpg", [(1.0, 2.0)])
    assert geoclip.score_coords(_query(tmp_path), []) == []


def test_score_coords_rejects_a_malformed_worker_reply(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(geoclip, "call_aidet", lambda *a, **k: {"scores": [0.1]})
    with pytest.raises(ValueError):
        geoclip.score_coords(_query(tmp_path), [(1.0, 2.0), (3.0, 4.0)])


def test_worker_geoclip_score_op_scores_parsed_coords(monkeypatch) -> None:
    seen: dict[str, object] = {}

    monkeypatch.setattr(_aidet_geoclip_ops, "model_for", lambda cache_dir: "stub-model")

    def fake_score(image, coords, root, model):
        seen.update({"image": image, "coords": coords, "root": root, "model": model})
        return [0.4 for _ in coords]

    monkeypatch.setattr(_aidet_geoclip_ops, "score_coords", fake_score)
    from geo_rails._aidet_worker import dispatch

    payload = {"image": "q.jpg", "cache_dir": "/tmp/gc", "coords": [[51.5, -0.1], [48.8, 2.3]]}
    got = dispatch("geoclip_score", payload)
    assert got == {"backend": "aidet-geoclip-score", "scores": [0.4, 0.4]}
    assert seen["coords"] == ((51.5, -0.1), (48.8, 2.3))
    assert seen["model"] == "stub-model"
    assert dispatch("geoclip_score", {**payload, "coords": []})["scores"] == []
    with pytest.raises(ValueError):
        dispatch("geoclip_score", {**payload, "coords": [[95.0, 0.0]]})


@pytest.mark.skipif(not AIDET.is_file(), reason="aidet venv not installed")
def test_score_coords_local_cosine_cache_and_invalid_features() -> None:
    script = """
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from geo_rails import _geoclip_torch as gt


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Parameter(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]), requires_grad=False
        )

    def forward(self, location):
        return self.table[location[:, 0].long()]


class Model:
    location_encoder = Encoder()


class ImageEncoder:
    def preprocess(self, image):
        return torch.ones(1, 512)

    def __call__(self, pixels):
        return pixels


with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    photo = root / "x.jpg"
    Image.new("RGB", (8, 8)).save(photo)
    cache = gt.image_features_path(photo, root)
    np.save(cache, np.full((1, 512), np.nan, dtype=np.float32))
    model = Model()
    model.image_encoder = ImageEncoder()
    assert gt._image_features(model, photo, root).eq(1).all()
    assert (np.load(cache) == 1).all()
    model.location_encoder = lambda batch: torch.zeros(len(batch), 512)
    try:
        gt.gallery_features(model, np.ones((2, 2)), root)
    except ValueError as error:
        assert "invalid GeoCLIP gallery" in str(error)
        assert not (root / gt.GALLERY_CACHE).exists()
    else:
        raise AssertionError("cached invalid gallery")


gt._image_features = lambda model, path, root: torch.tensor([[1.0, 0.0]])
scores = gt.score_coords_local("x.jpg", [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], Path("/tmp"),
                              model=Model())
for value in (0., float("nan"), float("inf"), 1e30):
    Model.location_encoder.table[0, 0] = value
    try:
        gt.score_coords_local("x.jpg", [(1., 0.), (0., 0.)], Path("/tmp"), model=Model())
    except ValueError as error:
        assert "invalid GeoCLIP coordinate" in str(error)
    else:
        raise AssertionError("invalid vector produced a score")
print(json.dumps({"scores": scores, "empty": gt.score_coords_local("x.jpg", [], Path("/tmp"))}))
"""
    proc = subprocess.run(
        [str(AIDET), "-c", script], cwd=ROOT,
        env=os.environ | {"PYTHONPATH": str(ROOT)},
        capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-800:]
    doc = json.loads(proc.stdout.strip().splitlines()[-1])
    assert doc["scores"] == [1.0, 0.0, -1.0]
    assert doc["empty"] == []


def _tied_board(tmp_path: Path) -> Board:
    """Two candidates identical in every deterministic term, so only G3 differs."""
    board = Board(tmp_path / "board_g3.json")
    for cand_id in ("h01", "h02"):
        board.add_candidate(cand_id, f"wall guess {cand_id}", 51.5, -0.1)
        board.record_evidence(cand_id, "agent", 1.0, "vlm.png", "bare vlm guess")
    return board


def test_gate_is_unchanged_without_g3_scores(tmp_path: Path) -> None:
    board = _tied_board(tmp_path)
    assert enforce_proof_gate(board, [], None, "RING")["candidate_id"] == "h01"
    assert enforce_proof_gate(board, [], None, "RING", g3_scores={})["candidate_id"] == "h01"


def test_g3_breaks_an_exact_tie(tmp_path: Path) -> None:
    board = _tied_board(tmp_path)
    scores = {"h01": 0.21, "h02": 0.63}
    gate = enforce_proof_gate(board, [], None, "RING", g3_scores=scores)
    assert gate["candidate_id"] == "h02"
    # G3 only moves the pick: the tier still comes from the deterministic gate.
    assert gate["tier"] == "ABSTAIN"


def test_g3_never_outranks_geometry_or_a_confirmed_pin(tmp_path: Path) -> None:
    board = _tied_board(tmp_path)
    board.record_evidence("h01", "match_inliers", 40.0, "a.png", "match decision strong")
    board.confirm_candidate("h01")
    gate = enforce_proof_gate(board, [], None, "RING", g3_scores={"h01": -0.4, "h02": 0.95})
    assert gate["candidate_id"] == "h01"


def test_g3_ignores_non_numeric_and_out_of_order_scores(tmp_path: Path) -> None:
    board = _tied_board(tmp_path)
    scores = {"h01": float("nan"), "h02": "1.0"}
    assert enforce_proof_gate(board, [], None, "RING", g3_scores=scores)["candidate_id"] == "h01"
    assert enforce_proof_gate(
        board, [], None, "RING", g3_scores={"unknown": 0.9}
    )["candidate_id"] == "h01"
