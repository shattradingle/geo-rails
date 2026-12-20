import json

import pytest
import requests

from geo_rails import geo_math, overpass, overpass_intersect
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board


def _point(anchor_lat, anchor_lon, bearing, km):
    return geo_math.step_along_bearing(anchor_lat, anchor_lon, bearing, km * 1000)


def _body(points, tag="building"):
    elements = [
        {"type": "node", "id": index + 1, "lat": lat, "lon": lon,
         "tags": {tag: "industrial", "name": f"hit {index + 1}"}}
        for index, (lat, lon) in enumerate(points)
    ]
    return json.dumps({"elements": elements}).encode()


def _fetch_for(body):
    def fetch(_url, _query, _timeout):
        return 200, body, 0.1

    return fetch


def test_build_query_chains_around_sets():
    query = overpass_intersect.build_query(
        54.6, 25.2,
        ["building=industrial|warehouse", "landuse=forest|natural=wood"],
        200.0, 15.0, 25.0,
    )
    assert "[out:json][timeout:25][bbox:" in query
    assert '(nw["building"="industrial"](around:15000,54.6,25.2);' in query
    assert 'nw["building"="warehouse"](around:15000,54.6,25.2);)->.a;' in query
    assert '(nw["landuse"="forest"](around.a:200);' in query
    assert 'nw["natural"="wood"](around.a:200);)->.b;' in query
    assert "nwr.a(around.b:200);" in query
    assert "out center 200;" in query


def test_build_query_three_features_intersects_all():
    query = overpass_intersect.build_query(
        54.6, 25.2,
        ["building=industrial", "landuse=forest", "man_made=tower"],
        150.0, 10.0, 25.0,
    )
    assert 'nw["landuse"="forest"](around.a:150)->.b;' in query
    assert 'nw["man_made"="tower"](around.a:150)->.c;' in query
    assert "nwr.a(around.b:150)(around.c:150);" in query


def test_annulus_filter_keeps_only_inside_ring():
    anchor = (54.6, 25.2)
    points = [
        _point(*anchor, 0.0, 5.0),
        _point(*anchor, 0.0, 11.0),
        _point(*anchor, 0.0, 22.0),
    ]
    result = overpass_intersect.query_spatial_intersection(
        *anchor, ["building=industrial", "landuse=forest"],
        min_km=8.0, max_km=14.0, fetch=_fetch_for(_body(points)),
        mirrors=("http://x",),
    )
    assert result["count"] == 1
    hit = result["hits"][0]
    assert 8.0 <= hit["km"] <= 14.0
    assert hit["km"] == pytest.approx(11.0, abs=0.15)
    assert hit["tags"]["name"] == "hit 2"


def test_bearing_wraps_across_north():
    anchor = (54.6, 25.2)
    near = _point(*anchor, 5.0, 10.0)
    far = _point(*anchor, 90.0, 10.0)
    result = overpass_intersect.query_spatial_intersection(
        *anchor, ["building=industrial", "landuse=forest"],
        bearing_deg=355.0, bearing_tol_deg=20.0, max_km=15.0,
        fetch=_fetch_for(_body([near, far])), mirrors=("http://x",),
    )
    assert result["count"] == 1
    assert result["hits"][0]["bearing_deg"] == pytest.approx(5.0, abs=1.0)


def test_hits_sorted_by_distance_and_limited():
    anchor = (54.6, 25.2)
    points = [_point(*anchor, 0.0, 12.0), _point(*anchor, 0.0, 5.0),
              _point(*anchor, 0.0, 10.0)]
    result = overpass_intersect.query_spatial_intersection(
        *anchor, ["building=industrial", "landuse=forest"],
        max_km=15.0, limit=2, fetch=_fetch_for(_body(points)),
        mirrors=("http://x",),
    )
    assert result["count"] == 2
    assert [hit["km"] for hit in result["hits"]] == pytest.approx([5.0, 10.0])


def test_mirrors_fall_back_after_http_error():
    seen = []

    def fetch(url, _query, _timeout):
        seen.append(url)
        if len(seen) == 1:
            return 504, b"Gateway timeout", 1.0
        return 200, _body([_point(54.6, 25.2, 0.0, 5.0)]), 0.2

    result = overpass_intersect.query_spatial_intersection(
        54.6, 25.2, ["building=industrial", "landuse=forest"],
        fetch=fetch, mirrors=("http://one", "http://two"),
    )
    assert result["count"] == 1
    assert seen == ["http://one", "http://two"]


@pytest.mark.parametrize("partial", [[], [(54.6, 25.2)]])
def test_runtime_error_in_http_200_discards_partial_hits_and_retries(partial):
    bad = {**json.loads(_body(partial)), "remark": "runtime error: Query timed out"}
    good = _body([_point(54.6, 25.2, 0.0, 5.0)])

    def fetch(url, _query, _timeout):
        return 200, json.dumps(bad).encode() if url == "one" else good, 0.1

    result = overpass_intersect.query_spatial_intersection(
        54.6, 25.2, ["building=industrial", "landuse=forest"],
        fetch=fetch, mirrors=("one", "two"),
    )
    assert result["count"] == 1
    assert result["hits"][0]["km"] == pytest.approx(5.0, abs=0.01)
    with pytest.raises(overpass_intersect.IntersectError, match="remark"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, ["building=industrial", "landuse=forest"],
            fetch=fetch, mirrors=("one",),
        )


def test_all_mirrors_fail_raises():
    def fetch(_url, _query, _timeout):
        raise requests.Timeout()

    with pytest.raises(overpass_intersect.IntersectError, match="timeout"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, ["building=industrial", "landuse=forest"],
            timeout=3.0, fetch=fetch, mirrors=("http://one",),
        )


def test_malformed_payload_raises():
    def fetch(_url, _query, _timeout):
        return 200, b"<html>oops</html>", 1.0

    with pytest.raises(overpass_intersect.IntersectError, match="payload"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, ["building=industrial", "landuse=forest"],
            fetch=fetch, mirrors=("http://x",),
        )


@pytest.mark.parametrize(
    "features",
    [[], ["building=industrial"], ["a=b", "c=d", "e=f", "g=h"]],
)
def test_feature_count_is_validated(features):
    with pytest.raises(ValueError, match="features"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, features, fetch=_fetch_for(b"{}"), mirrors=("http://x",)
        )


def test_bad_expression_is_rejected():
    with pytest.raises(ValueError, match="unsafe"):
        overpass_intersect.parse_expression('building=";out;')


def test_detective_dispatch_registers_top_hits(tmp_path, monkeypatch):
    hits = [
        {"lat": 54.6 + index * 0.001, "lon": 25.2, "km": 1.0 + index,
         "bearing_deg": 0.0, "tags": {"name": f"site {index}"}}
        for index in range(5)
    ]
    monkeypatch.setattr(
        overpass_intersect, "query_spatial_intersection",
        lambda *_a, **_k: {"ok": True, "count": 5, "hits": hits, "query": "q"},
    )
    ctx = ToolContext(
        tmp_path / "q.jpg", tmp_path, Board(tmp_path / "board.json"), timeout=5.0
    )
    result = dispatch(
        "overpass_intersect",
        {"anchor_lat": 54.6, "anchor_lon": 25.2,
         "features": ["building=industrial", "landuse=forest"]},
        ctx,
    )
    assert result.ok
    assert len(result.payload["hits"]) == 5
    assert len(result.payload["registered"]) == 3
    assert len(ctx.board.candidates) == 3
    assert {c.label for c in ctx.board.candidates.values()} == {
        "site 0", "site 1", "site 2"
    }


def test_detective_dispatch_no_hits_does_not_register(tmp_path, monkeypatch):
    monkeypatch.setattr(
        overpass_intersect, "query_spatial_intersection",
        lambda *_a, **_k: {"ok": True, "count": 0, "hits": [], "query": "q"},
    )
    ctx = ToolContext(
        tmp_path / "q.jpg", tmp_path, Board(tmp_path / "board.json"), timeout=5.0
    )
    result = dispatch(
        "overpass_intersect",
        {"anchor_lat": 54.6, "anchor_lon": 25.2,
         "features": ["building=industrial", "landuse=forest"]},
        ctx,
    )
    assert result.ok and result.payload["registered"] == []
    assert not ctx.board.candidates


def test_parse_candidates_still_strict_at_boundary():
    with pytest.raises(overpass.OverpassParseError):
        overpass.parse_candidates(b"not-json")


def test_mirror_loop_stops_after_shared_deadline(monkeypatch):
    clock = [0.0]
    seen: list[tuple[str, float]] = []
    monkeypatch.setattr(overpass_intersect.time, "monotonic", lambda: clock[0])

    def fetch(url, _query, timeout):
        seen.append((url, timeout))
        clock[0] += timeout
        raise requests.Timeout()

    with pytest.raises(overpass_intersect.IntersectError, match="skipped"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, ["building=industrial", "landuse=forest"],
            timeout=10.0, fetch=fetch,
            mirrors=("http://m1", "http://m2", "http://m3"),
        )
    assert [u for u, _ in seen] == ["http://m1", "http://m2"]
    assert seen[0][1] == pytest.approx(10.0)
    assert seen[1][1] == pytest.approx(5.0)


def test_detective_dispatch_caps_per_mirror_timeout_at_25s(tmp_path, monkeypatch):
    seen: dict[str, float] = {}

    def fake_query(*_a, **kwargs):
        seen["timeout"] = kwargs["timeout"]
        return {"ok": True, "count": 0, "hits": [], "query": "q"}

    monkeypatch.setattr(overpass_intersect, "query_spatial_intersection", fake_query)
    ctx = ToolContext(
        tmp_path / "q.jpg", tmp_path, Board(tmp_path / "board.json"), timeout=120.0
    )
    result = dispatch(
        "overpass_intersect",
        {"anchor_lat": 54.6, "anchor_lon": 25.2,
         "features": ["building=industrial", "landuse=forest"]},
        ctx,
    )
    assert result.ok
    assert seen["timeout"] == 25.0


def test_http_fetch_clamps_connect_timeout_to_remaining_budget(monkeypatch):
    captured: dict[str, object] = {}

    class _Resp:
        status_code = 200
        content = b'{"elements":[]}'

    def fake_get(url, params, headers, timeout):
        captured["timeout"] = timeout
        return _Resp()

    monkeypatch.setattr(overpass_intersect.requests, "get", fake_get)
    status, body, _ = overpass_intersect.http_fetch("http://x", "q", 1.5)
    assert status == 200 and body == b'{"elements":[]}'
    assert captured["timeout"] == (1.5, 1.5)
