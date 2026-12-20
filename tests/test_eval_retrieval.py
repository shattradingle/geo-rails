import json
import sqlite3
from contextlib import closing

import pytest
from PIL import Image

from scripts import eval_retrieval as bench


def test_recall_uses_full_manifest_and_correct_rank_cutoffs(tmp_path):
    index = tmp_path / "index"
    with closing(sqlite3.connect(index)) as db, db:
        db.execute("CREATE TABLE megaloc_v1(lat,lon)")
        db.execute("INSERT INTO megaloc_v1 VALUES (0,0)")
    manifest = tmp_path / "manifest"
    manifest.write_text("\n".join(
        json.dumps(dict(id=k, image=k, gt_lat=lat, gt_lon=0, tags=["sample"]))
        for k, lat in [("a", 0), ("b", 20)]
    ))
    near, far = dict(lat=0, lon=0), dict(lat=1, lon=0)
    results = {
        "a": dict(image=tmp_path / "a", live=[far] * 5, ungated=[far] * 19 + [near]),
        "b": dict(image=tmp_path / "b", live=[], ungated=[]),
    }
    summary = bench.score(results, index, manifest)
    assert summary["cases"] == 2 and summary["status"] == "UNVERIFIED"
    assert summary["catalog_within_m"]["1000"] == 1
    assert summary["live"] == dict(empty=1, hits_at_5_25km=0, hits_at_20_1km=0)
    assert summary["ungated"] == dict(empty=1, hits_at_5_25km=0, hits_at_20_1km=1)
    with pytest.raises(ValueError, match="full manifest"):
        bench.score({"a": results["a"]}, index, manifest)
    with pytest.raises(ValueError, match="full manifest"):
        bench.score({**results, "unexpected": {}}, index, manifest)
    results["a"]["image"] = tmp_path / "b"
    with pytest.raises(ValueError, match="image does not match"):
        bench.score(results, index, manifest)


def test_retrieve_uses_raw_threshold_and_rejects_metadata(tmp_path, monkeypatch):
    path = tmp_path / "image.jpg"
    img = Image.new("RGB", (32, 32))
    img.save(path)
    inputs = tmp_path / "inputs"
    inputs.write_text(json.dumps(dict(id="q", image=path.name)))
    seen = []

    def encode(paths):
        seen.extend(paths)
        return [1]

    monkeypatch.setattr(bench.reference_index, "_encode", encode)
    monkeypatch.setattr(bench.reference_index, "_filtered_hits", lambda *args: [
        (0.25, {"similarity": 0.25}), (0.249999, {"similarity": 0.25}),
    ])
    result = bench.retrieve(inputs, tmp_path / "db", 0.25)
    assert len(result["q"]["ungated"]) == 2
    assert len(result["q"]["live"]) == 1
    assert seen == [str(path)]
    exif = Image.Exif()
    exif[270] = "metadata"
    img.save(path, exif=exif)
    with pytest.raises(ValueError, match="EXIF"):
        bench.retrieve(inputs, tmp_path / "db", 0.25)
    assert seen == [str(path)]
