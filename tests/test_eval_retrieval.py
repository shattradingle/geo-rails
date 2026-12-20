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


def test_hybrid_recall_uses_live_rank_with_both_cutoffs(tmp_path, monkeypatch):
    index = tmp_path / "db"
    with closing(sqlite3.connect(index)) as db, db:
        db.execute("CREATE TABLE megaloc_v1(lat,lon)")
        db.execute("INSERT INTO megaloc_v1 VALUES (0,0)")
    Image.new("RGB", (8, 8)).save(tmp_path / "q.png")
    manifest = tmp_path / "manifest"
    inputs = tmp_path / "inputs"
    row = dict(id="a", image="q.png")
    inputs.write_text(json.dumps(row))
    manifest.write_text(json.dumps(dict(**row, gt_lat=0, gt_lon=0, tags=["sample"])))
    monkeypatch.setattr(bench.reference_index, "_encode", lambda paths: [1])

    def filtered(db, query, vector, limit, threshold, *, hybrid):
        assert hybrid and limit == 20 and threshold == 0.25
        return [(0.1, dict(lat=1, lon=0))] * 19 + [(0.1, dict(lat=0, lon=0))]

    monkeypatch.setattr(bench.reference_index, "_filtered_hits", filtered)
    result = bench.retrieve(inputs, index, 0.25, hybrid=True)
    stats = bench.score(result, index, manifest)
    assert stats["hybrid"] == dict(empty=0, hits_at_5_25km=0, hits_at_20_1km=1)
    assert "live" not in stats


@pytest.mark.parametrize("hybrid", [True, False])
def test_capture_and_replay_bind_rankings_to_inputs(tmp_path, monkeypatch, hybrid):
    query, ref = tmp_path / "query.png", tmp_path / "ref.png"
    Image.new("RGB", (8, 8)).save(query)
    Image.new("RGB", (8, 8), "white").save(ref)
    inputs, index, saved = (tmp_path / name for name in ("inputs", "index", "saved"))
    inputs.write_text(json.dumps(dict(id="q", image=query.name)))
    with closing(sqlite3.connect(index)) as db, db:
        db.execute("CREATE TABLE megaloc_v1(digest, lat, lon)")
        db.execute("INSERT INTO megaloc_v1 VALUES (?,10,20)", (bench.sha256_file(ref),))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.25")
    monkeypatch.setattr(bench.reference_index, "_encode", lambda paths: [1])
    hit = dict(path=str(ref), similarity=0.249999, geo_similarity=0.3 if hybrid else None)
    monkeypatch.setattr(bench.reference_index, "_filtered_hits", lambda *a, **kw: [(hit["similarity"], hit)])
    receipt = bench.capture(inputs, index, saved, hybrid=hybrid)
    assert receipt == dict(status="UNVERIFIED", cases=1, capture_sha256=bench.sha256_file(saved))
    raw = saved.read_text()
    assert str(tmp_path) not in raw and "lat" not in raw and "lon" not in raw
    with pytest.raises(FileExistsError):
        bench.capture(inputs, index, saved, hybrid=hybrid)
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.1")
    threshold, results = bench.replay(inputs, index, saved)
    assert threshold == 0.25
    assert results["q"]["hybrid" if hybrid else "ungated"] == [dict(lat=10, lon=20)]
    if not hybrid:
        assert results["q"]["live"] == []
    for mutation, message in [
        (lambda d: d.update(status="VERIFIED"), "status"),
        (lambda d: d.update(cases=[]), "once in order"),
        (lambda d: d.update(index_sha256="changed"), "index or inputs"),
        (lambda d: d["cases"][0]["ranked"].append(d["cases"][0]["ranked"][0]), "reference list"),
        (lambda d: d["cases"][0]["ranked"][0].update(sha256="unknown"), "reference list"),
        (lambda d: d["cases"][0]["ranked"][0].update(visual=float("nan")), "visual score"),
        (lambda d: d["cases"][0]["ranked"][0].update(geo=False), "geographic score"),
    ]:
        doc = json.loads(raw)
        mutation(doc)
        saved.write_text(json.dumps(doc))
        with pytest.raises(ValueError, match=message):
            bench.replay(inputs, index, saved)
    saved.write_text(raw)
    Image.new("RGB", (8, 8), "red").save(query)
    with pytest.raises(ValueError, match="query mismatch"):
        bench.replay(inputs, index, saved)
