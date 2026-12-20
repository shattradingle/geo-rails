import json
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from geo_rails import reference_index as index
from geo_rails._detective_gate import enforce_proof_gate
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


def test_catalog_retrieval(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i}.png" for i in range(6)]
    for i, path in enumerate(paths):
        Image.new("RGB", (24, 24), (i, 0, 0)).save(path)
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text("\n".join(json.dumps(dict(
        image=path.name, lat=lat, lon=1, source="synthetic"
    )) for path, lat in zip(paths[:5], [1, 2, 2.00001, 3, 4], strict=True)))
    db = tmp_path / "catalog.db"
    def encode(paths, backend):
        return SimpleNamespace(backend_used=backend, vectors=np.array([
            [1, int(index.Path(p).stem)] for p in paths
        ]))
    monkeypatch.setattr(index, "embed_vpr", encode)
    assert index.build(catalog, db) == 5
    with pytest.raises(FileExistsError):
        index.build(catalog, db)
    paths[3].write_bytes(paths[5].read_bytes())
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(db))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.2")
    ctx = ToolContext(paths[0], tmp_path, Board(tmp_path / "b.json"))
    result = index.retrieve(ctx)
    assert result["min_similarity"] == 0.2
    assert [h["lat"] for h in result["hits"]] == [2, 4]
    index.register(ctx, result)
    assert ctx.candidate_views["p01"] == [str(paths[1])]
    assert ctx.view_coords[str(paths[1])] == (2, 1)
    assert "sim=" in ctx.board.candidates["p01"].label
    assert "sim=" in ctx.board.candidates["p01"].evidence[0]["note"]
    assert enforce_proof_gate(ctx.board, [], "p01", "CONFIRMED")["tier"] == "ABSTAIN"

    # String paths work and default threshold filters weak hits (<0.25)
    monkeypatch.delenv("GEO_RAILS_REFERENCE_MIN_SIM", raising=False)
    filtered = index.search(str(db), str(paths[0]))
    assert [h["lat"] for h in filtered] == [2]
    raw = index._filtered_hits(db, paths[0], index._encode([str(paths[0])])[0], 20, -1.0)
    assert [h for score, h in raw if score >= index.DEFAULT_MIN_SIMILARITY] == filtered
    assert [h["lat"] for _, h in raw] == [2, 4]
    assert index.search(db, paths[0], min_similarity=0.8) == []
    with pytest.raises(ValueError, match="min_similarity"):
        index.search(db, paths[0], min_similarity=1.5)
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "bad")
    with pytest.raises(ValueError, match="GEO_RAILS_REFERENCE_MIN_SIM"):
        index.retrieve(ctx)

    # register() also skips hits below min_similarity if passed directly
    ctx2 = ToolContext(paths[0], tmp_path, Board(tmp_path / "b2.json"))
    index.register(ctx2, {
        "ok": True,
        "min_similarity": 0.25,
        "hits": [{"path": str(paths[1]), "lat": 2, "lon": 1, "source": "s", "similarity": 0.12}],
    })
    assert ctx2.board.candidates == {}


def test_invalid_catalog_never_published(tmp_path):
    catalog = tmp_path / "catalog.jsonl"
    db = tmp_path / "index"
    catalog.write_text(json.dumps(dict(image="a", lat=91, lon=1, source="example")))
    with pytest.raises(ValueError, match="coordinates"):
        index.build(catalog, db)
    assert not db.exists()


def test_hybrid_rank_filters_before_diversifying_and_registers_as_prior(tmp_path, monkeypatch):
    from geo_rails._detective_prompt import _rail_lines

    query = tmp_path / "0.png"
    coords = [0, 1, 1.01, 2, 3, 4, 5, 6, 7]
    catalog = tmp_path / "catalog"
    db = tmp_path / "db"
    rows = []
    for i, lat in enumerate(coords):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
        rows.append(json.dumps(dict(image=path.name, lat=lat, lon=0, source="synthetic")))
    catalog.write_text("\n".join(rows))
    monkeypatch.setattr(index, "_encode", lambda paths: np.array([
        [1, 0] if index.Path(p).stem in {"0", "7"} else [0, 1] for p in paths
    ], dtype="<f4"))
    index.build(catalog, db)
    (tmp_path / "8.png").write_bytes(b"changed")
    monkeypatch.setattr(index, "detect_same_image", lambda q, p: {
        "same_image_match": index.Path(p).stem == "3"
    })
    monkeypatch.setenv("GEO_RAILS_REFERENCE_INDEX", str(db))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_HYBRID", "1")
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.25")
    ctx = ToolContext(query, tmp_path, Board(tmp_path / "b.json"))

    def geo(path, points, timeout):
        assert path == query
        assert points == [(lat, 0) for lat in coords]
        return [1, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, -1, 1]

    monkeypatch.setattr(index.geoclip, "score_coords", geo)
    result = index.retrieve(ctx)
    assert [h["lat"] for h in result["hits"]] == [6, 1, 3, 4, 5]
    raw = index._filtered_hits(db, query, index._encode([query])[0], 20, 0.25, hybrid=True)
    assert [h for _, h in raw[:5]] == result["hits"]
    assert [h["lat"] for _, h in raw[5:]] == [1.01]
    index.register(ctx, result)
    assert ctx.board.candidates["p01"].probability_share == 1
    assert ctx.board.candidates["p02"].probability_share == 0.05
    assert enforce_proof_gate(ctx.board, [], "p02", "CONFIRMED")["tier"] == "ABSTAIN"
    assert "GeoCLIP area prior" in _rail_lines({"retrieval": result})[1]
    for invalid in ([], [float("nan")] * len(rows), [1.5] * len(rows), None):
        monkeypatch.setattr(index.geoclip, "score_coords", lambda *a, out=invalid, **kw: out)
        with pytest.raises((ValueError, RuntimeError)):
            index.retrieve(ctx)
