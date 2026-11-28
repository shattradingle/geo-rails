import json

import pytest

from geo_rails import cluster, loop, sweep

BBOX = (51.575, -0.085, 51.595, -0.055)
ANCHOR = cluster.Tag("highway", "residential")
NEAR = [cluster.Nearby(cluster.Tag("natural", "tree"), 30)]


def a_pin(osm_id=1, lat=51.58, lon=-0.07, bearing=0.0):
    return cluster.ClusterPin(
        "way",
        osm_id,
        lat,
        lon,
        bearing,
        (("highway", "residential"),),
        8.0,
        ("natural",),
    )


def a_sweep(label, lat, lon, status="ok"):
    shots = (
        sweep.SweepShot(0, status, f"/tmp/{label}_h0.png", 40.0),
        sweep.SweepShot(90, status, f"/tmp/{label}_h90.png", 30.0),
    )
    return sweep.SweepPin(label, lat, lon, shots)


def patch_stages(monkeypatch, pins=None, sweeps=None, ranking=None):
    reply = cluster.ClusterReply(tuple(pins or []), cluster.PRIMARY, 1.2)
    monkeypatch.setattr(loop.cluster, "fetch_cluster", lambda *a, **k: reply)
    calls = {"points": None, "candidates": None, "all_points": []}

    def capture(points, headings, out_dir, **_kw):
        calls["points"] = points
        calls["all_points"].append(points)
        return (
            sweeps
            if sweeps is not None
            else tuple(a_sweep(label, lat, lon) for label, lat, lon in points)
        )

    def rank(target, paths, **_kw):
        calls["candidates"] = list(paths)
        return (
            ranking
            if ranking is not None
            else [{"path": paths[0], "combined_score": 1}]
        )

    monkeypatch.setattr(loop.sweep, "capture_pins_sweep", capture)
    monkeypatch.setattr(loop.match, "rank_candidates", rank)
    return calls


def test_run_loop_end_to_end(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    target.write_bytes(b"x")
    calls = patch_stages(monkeypatch, pins=[a_pin(1), a_pin(2, 51.581, -0.071)])
    payload = loop.run_loop(
        target, BBOX, ANCHOR, NEAR, 30, 5, (0, 90), tmp_path / "out"
    )
    assert payload["endpoint"] == cluster.PRIMARY
    assert payload["nearby"] == ("natural=tree:30",)
    assert len(payload["clusters"]) == 2
    assert len(payload["captures"]) == 4
    assert payload["ranking"][0]["combined_score"] == 1
    assert calls["points"] and calls["points"][0][0].startswith("c01_")
    saved = json.loads((tmp_path / "out" / "loop.json").read_text())
    assert saved["target"] == str(target)
    assert not list((tmp_path / "out").glob(".*.json"))


def test_run_loop_refine_adds_plus_minus_25m(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    target.write_bytes(b"x")
    calls = patch_stages(monkeypatch, pins=[a_pin(1, 51.58, -0.07, 0.0)])
    loop.run_loop(target, BBOX, ANCHOR, NEAR, 30, 5, (0,), tmp_path, refine=True)
    assert [p[0] for p in calls["all_points"][0]] == ["c01_1"]
    points = calls["points"]
    assert [p[0] for p in points] == ["r01_1_fwd", "r01_1_back"]
    fwd = dict((label, (lat, lon)) for label, lat, lon in points)
    assert fwd["r01_1_fwd"][0] > 51.58
    assert fwd["r01_1_back"][0] < 51.58


def test_refine_expands_post_rank_winner_not_osm_order(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    target.write_bytes(b"x")
    pins = [a_pin(i, 51.58 + i / 1000, -0.07) for i in range(1, 6)]
    ranking = [{"path": "/tmp/c05_5_h0.png", "combined_score": 1}]
    calls = patch_stages(monkeypatch, pins=pins, ranking=ranking)
    loop.run_loop(target, BBOX, ANCHOR, NEAR, 30, 5, (0,), tmp_path, refine=True)
    refined = [p[0] for p in calls["all_points"][1]]
    assert refined == ["r01_5_fwd", "r01_5_back"]
    assert not any(label.startswith(("r01_1", "r02_2", "r03_3")) for label in refined)


def test_auto_mask_skips_missing_yolo_gracefully(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    target.write_bytes(b"x")
    monkeypatch.setattr(loop, "YOLO_ONNX", tmp_path / "missing.onnx")
    patch_stages(monkeypatch, pins=[a_pin()])
    payload = loop.run_loop(target, BBOX, ANCHOR, NEAR, 30, 5, (0,), tmp_path, auto_mask=True)
    assert payload["preprocess"] is None


def test_run_ocr_hook_records_text(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from geo_rails import ocr_anchor

    target = tmp_path / "target.png"
    target.write_bytes(b"x")
    monkeypatch.setattr(
        ocr_anchor, "ocr_image", lambda *a, **k: (SimpleNamespace(text="SEVERAL KETTLES"),)
    )
    patch_stages(monkeypatch, pins=[a_pin()])
    payload = loop.run_loop(target, BBOX, ANCHOR, NEAR, 30, 5, (0,), tmp_path, run_ocr=True)
    assert payload["ocr_text"] == ("SEVERAL KETTLES",)


def test_refine_points_only_top_three():
    pins = tuple(a_pin(i, 51.58 + i / 1000, -0.07) for i in range(1, 6))
    points = loop.refine_points(pins)
    assert len(points) == 6
    assert points[0][0] == "r01_1_fwd" and points[-1][0] == "r03_3_back"


def test_run_loop_rejects_empty_stages(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    target.write_bytes(b"x")
    patch_stages(monkeypatch, pins=[])
    with pytest.raises(loop.LoopError, match="no pins"):
        loop.run_loop(target, BBOX, ANCHOR, NEAR, 30, 5, (0,), tmp_path)

    patch_stages(monkeypatch, pins=[a_pin()], sweeps=(a_sweep("c01_1", 1, 1, "blank"),))
    with pytest.raises(loop.LoopError, match="no Street View"):
        loop.run_loop(target, BBOX, ANCHOR, NEAR, 30, 5, (0,), tmp_path)


def test_run_loop_rejects_bad_input(tmp_path):
    with pytest.raises(loop.LoopError, match="target"):
        loop.run_loop(tmp_path / "missing.png", BBOX, ANCHOR, NEAR)
    target = tmp_path / "t.png"
    target.write_bytes(b"x")
    with pytest.raises(loop.LoopError, match="limit"):
        loop.run_loop(target, BBOX, ANCHOR, NEAR, limit=0)


def test_run_loop_queries_limit_at_most_20(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    target.write_bytes(b"x")
    seen = {}

    def fetch(*args, **kwargs):
        seen["limit"] = args[4]
        return cluster.ClusterReply((a_pin(),), cluster.PRIMARY, 0.1)

    monkeypatch.setattr(loop.cluster, "fetch_cluster", fetch)
    monkeypatch.setattr(
        loop.sweep,
        "capture_pins_sweep",
        lambda points, *_a, **_k: (a_sweep("c01_1", 1, 1),),
    )
    monkeypatch.setattr(loop.match, "rank_candidates", lambda *a, **k: [{"path": "x"}])
    loop.run_loop(target, BBOX, ANCHOR, NEAR, 50, 20, (0,), tmp_path)
    assert seen["limit"] == 20
