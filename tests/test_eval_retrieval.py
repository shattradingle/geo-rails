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
    assert stats["stageable"] == dict(views=20, hits_within_1km=1, hits_within_250m=1)
    # A near reference after ten distinct distant seeds cannot be staged.
    result["a"]["hybrid"] = [dict(lat=i, lon=0) for i in range(1, 11)] + [dict(lat=0, lon=0)]
    stats = bench.score(result, index, manifest)
    assert stats["hybrid"]["hits_at_20_1km"] == 1
    assert stats["stageable"] == dict(views=10, hits_within_1km=0, hits_within_250m=0)


@pytest.mark.parametrize("hybrid", [True, False])
def test_capture_and_replay_bind_rankings_to_inputs(tmp_path, monkeypatch, hybrid):
    query, ref = tmp_path / "query.png", tmp_path / "ref.png"
    Image.new("RGB", (8, 8)).save(query)
    Image.new("RGB", (8, 8), "white").save(ref)
    inputs, index, saved = (tmp_path / name for name in ("inputs", "index", "saved"))
    inputs.write_text(json.dumps(dict(id="q", image=query.name)))
    with closing(sqlite3.connect(index)) as db, db:
        db.execute("CREATE TABLE megaloc_v1(digest, lat, lon, path)")
        db.execute("INSERT INTO megaloc_v1 VALUES (?,10,20,?)", (bench.sha256_file(ref), str(ref)))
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
        (lambda d: d.update(places_sha256="changed"), "places settings"),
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
    original = ref.read_bytes()
    ref.write_bytes(query.read_bytes())
    with pytest.raises(ValueError, match="unsafe reference"):
        bench.replay(inputs, index, saved)
    ref.write_bytes(original)
    Image.new("RGB", (8, 8), "red").save(query)
    with pytest.raises(ValueError, match="query mismatch"):
        bench.replay(inputs, index, saved)


def test_capture_rejects_query_replaced_during_encoding(tmp_path, monkeypatch):
    inputs, db, saved, query = (tmp_path / n for n in ("inputs", "db", "saved", "q.png"))
    inputs.write_text(json.dumps(dict(id="q", image=query.name)))
    db.touch()
    Image.new("RGB", (8, 8)).save(query)

    def encode(paths):
        Image.new("RGB", (8, 8), "red").save(query)
        return [1]

    monkeypatch.setattr(bench.reference_index, "_encode", encode)
    monkeypatch.setattr(bench.reference_index, "_filtered_hits", lambda *args: [])
    with pytest.raises(ValueError, match="query changed"):
        bench.capture(inputs, db, saved, hybrid=False)
    assert not saved.exists()


def test_replay_rejects_reencoded_query_as_reference(tmp_path, monkeypatch):
    inputs, db, saved = (tmp_path / n for n in ("inputs", "db", "saved"))
    query, ref = tmp_path / "q.png", tmp_path / "r.png"
    pattern = Image.frombytes("L", (9, 8), bytes([15, 241, 160, 65, 210, 22, 125, 36, 227]) * 8)
    pattern.save(query)
    pattern.save(ref, compress_level=0)
    assert query.read_bytes() != ref.read_bytes()
    inputs.write_text(json.dumps(dict(id="q", image=query.name)))
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE megaloc_v1(digest,lat,lon,path)")
        conn.execute("INSERT INTO megaloc_v1 VALUES (?,10,20,?)", (bench.sha256_file(ref), str(ref)))
    monkeypatch.setattr(bench.reference_index, "_encode", lambda paths: [1])
    monkeypatch.setattr(bench.reference_index, "_filtered_hits",
                        lambda *args: [(0.9, dict(path=str(ref), similarity=0.9))])
    bench.capture(inputs, db, saved, hybrid=False)
    with pytest.raises(ValueError, match="unsafe reference"):
        bench.replay(inputs, db, saved)


def test_places_batch_preserves_live_hits_and_pins_asset(tmp_path, monkeypatch):
    index = bench.reference_index
    inputs, db, saved = (tmp_path / name for name in ("inputs", "db", "saved"))
    paths = [tmp_path / f"{i}.png" for i in range(3)]
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE megaloc_v1(digest,lat,lon,path)")
        for i, path in enumerate(paths):
            Image.new("RGB", (8, 8), (i, 0, 0)).save(path)
            conn.execute("INSERT INTO megaloc_v1 VALUES (?,?,0,?)", (bench.sha256_file(path), i, str(path)))
    inputs.write_text("\n".join(json.dumps(dict(id=p.stem, image=p.name)) for p in paths[:2]))
    wheel = tmp_path / "wheel"
    wheel.write_bytes(b"fixture")
    monkeypatch.setattr(bench, "GEONAMES_SHA256", bench.sha256_file(wheel))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_PLACES", str(wheel))
    monkeypatch.setenv("GEO_RAILS_REFERENCE_MIN_SIM", "0.25")
    events = []

    def geo(path, coords):
        assert path in paths[:2] and coords == [(0, 0), (1, 0), (2, 0)]
        events.append("geo")
        return [0.2] * len(coords)

    def visual(index_path, vector):
        assert index_path == db and vector in ("0", "1")
        rows = [(str(p), i, 0, "ref", bench.sha256_file(p)) for i, p in enumerate(paths)]
        return rows, [0.1] * len(rows)

    def rerank(query, ranked, threshold, asset, *, eligible, bonuses):
        assert not bonuses
        assert asset == wheel and not eligible(str(query), bench.sha256_file(query))
        events.append("street")
        return ranked[::-1]

    monkeypatch.setattr(index, "_geo_scores", geo)
    monkeypatch.setattr(index, "_visual_scores", visual)
    monkeypatch.setattr(index, "_encode", lambda batch: [index.Path(p).stem for p in batch])
    monkeypatch.setattr(index._reference_places, "rerank", rerank)
    original = index.ReferenceGuard.accepts
    monkeypatch.setattr(index.ReferenceGuard, "accepts",
                        lambda self, p, sha: p != str(paths[1]) and original(self, p, sha))
    bench.capture(inputs, db, saved, hybrid=True)
    assert events == ["geo", "geo", "street", "street"]
    assert json.loads(saved.read_text())["places_sha256"] == bench.sha256_file(wheel)
    _, replayed = bench.replay(inputs, db, saved)
    for p in paths[:2]:
        live = index._filtered_hits(db, p, p.stem, 20, 0.25, hybrid=True)
        assert replayed[p.stem]["hybrid"] == [dict(lat=h["lat"], lon=h["lon"]) for _, h in live]
    assert replayed["0"]["hybrid"] == [dict(lat=2, lon=0)]
    wheel.write_bytes(b"altered")
    with pytest.raises(ValueError, match="places asset"):
        bench.capture(inputs, db, tmp_path / "next", hybrid=True)


def test_repeated_input_bytes_at_distinct_paths_are_rejected(tmp_path):
    paths = [tmp_path / f"{i}.png" for i in range(2)]
    for path in paths:
        Image.new("RGB", (32, 32)).save(path)
    inputs = tmp_path / "inputs"
    inputs.write_text("\n".join(json.dumps(dict(id=p.stem, image=p.name)) for p in paths))
    with pytest.raises(ValueError, match="repeated blind image"):
        bench._paths(inputs)
