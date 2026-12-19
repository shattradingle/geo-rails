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
    ctx = ToolContext(paths[0], tmp_path, Board(tmp_path / "b.json"))
    result = index.retrieve(ctx)
    assert [h["lat"] for h in result["hits"]] == [2, 4]
    index.register(ctx, result)
    assert ctx.candidate_views["p01"] == [str(paths[1])]
    assert ctx.view_coords[str(paths[1])] == (2, 1)
    assert enforce_proof_gate(ctx.board, [], "p01", "CONFIRMED")["tier"] == "ABSTAIN"


def test_invalid_catalog_never_published(tmp_path):
    catalog = tmp_path / "catalog.jsonl"
    db = tmp_path / "index"
    catalog.write_text(json.dumps(dict(image="a", lat=91, lon=1, source="example")))
    with pytest.raises(ValueError, match="coordinates"):
        index.build(catalog, db)
    assert not db.exists()
