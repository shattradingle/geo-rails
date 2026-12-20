"""Negative Overpass filters: QL shape, injection guard, cap and a fetch roundtrip."""

from __future__ import annotations

import json

import pytest

from geo_rails import _overpass_excl, overpass_intersect
from geo_rails._detective_tools import ToolContext, dispatch
from geo_rails.board import Board

TWO_FEATURES = ["building=industrial", "landuse=forest"]


def _point_json(anchor_lat: float, anchor_lon: float) -> bytes:
    elements = [
        {"type": "node", "id": 1, "lat": anchor_lat + 0.002, "lon": anchor_lon,
         "tags": {"building": "industrial", "name": "kept"}},
    ]
    return json.dumps({"elements": elements}).encode()


def test_exclusion_ql_subtracts_from_the_cand_set() -> None:
    ql = _overpass_excl.build_exclusion_ql(["amenity=school"], 120.0)
    assert ql == (
        '(nw["amenity"="school"](around.cand:120);)->.excluded;'
        '(.cand; - nwr.cand(around.excluded:120);)->.cand;'
    )


def test_exclusion_ql_unions_two_alternatives() -> None:
    ql = _overpass_excl.build_exclusion_ql(
        ["amenity=school|university", "landuse=cemetery"], 50.0)
    assert 'nw["amenity"="school"](around.cand:50);' in ql
    assert 'nw["amenity"="university"](around.cand:50);' in ql
    assert 'nw["landuse"="cemetery"](around.cand:50);' in ql
    assert ql.endswith(")->.excluded;(.cand; - nwr.cand(around.excluded:50);)->.cand;")
    assert ql.count(" - ") == 1


def test_excluded_features_never_overwrite_the_input_set() -> None:
    ql = _overpass_excl.build_exclusion_ql(["amenity=school"], 90, cand_var="excluded")
    assert ql == (
        '(nw["amenity"="school"](around.excluded:90);)->.excluded_alt;'
        '(.excluded; - nwr.excluded(around.excluded_alt:90);)->.excluded;'
    )


def test_exclusion_ql_honours_a_custom_set_name() -> None:
    ql = _overpass_excl.build_exclusion_ql(["amenity=school"], 90.0, cand_var="hits")
    assert ql == (
        '(nw["amenity"="school"](around.hits:90);)->.excluded;'
        '(.hits; - nwr.hits(around.excluded:90);)->.hits;'
    )


def test_empty_exclusion_list_emits_nothing() -> None:
    assert _overpass_excl.build_exclusion_ql([], 200.0) == ""
    assert _overpass_excl.build_exclusion_ql((), 200.0) == ""


def test_exclusion_cap_is_two() -> None:
    with pytest.raises(ValueError, match="at most 2"):
        _overpass_excl.build_exclusion_ql(
            ["amenity=school", "amenity=bar", "amenity=pub"], 100.0)


def test_injection_through_an_exclusion_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsafe"):
        _overpass_excl.build_exclusion_ql(['amenity=");out;'], 100.0)
    with pytest.raises(ValueError, match="unsafe"):
        _overpass_excl.build_exclusion_ql([], 100.0, cand_var='cand;out;')


@pytest.mark.parametrize("bad", [0, -5, float("nan"), float("inf"), "100", None, True])
def test_exclusion_rejects_bad_radius(bad: object) -> None:
    with pytest.raises((TypeError, ValueError)):
        _overpass_excl.build_exclusion_ql(["amenity=school"], bad)  # type: ignore[arg-type]


def test_exclusion_rejects_empty_or_malformed_expression() -> None:
    for bad in ([""], ["  "], ["amenity=school||amenity=pub"]):
        with pytest.raises(ValueError):
            _overpass_excl.build_exclusion_ql(bad, 100.0)
    with pytest.raises(TypeError):
        _overpass_excl.build_exclusion_ql("amenity=school", 100.0)  # type: ignore[arg-type]


def test_build_query_without_exclusions_is_unchanged() -> None:
    query = overpass_intersect.build_query(54.6, 25.2, TWO_FEATURES, 200.0, 15.0, 25.0)
    assert "nwr.a(around.b:200);out center 200;" in query
    assert ".cand" not in query


def test_build_query_materialises_cand_before_subtracting() -> None:
    query = overpass_intersect.build_query(
        54.6, 25.2, TWO_FEATURES, 200.0, 15.0, 25.0,
        exclude=["amenity=school"], exclude_m=80.0,
    )
    assert "nwr.a(around.b:200)->.cand;" in query
    assert '(nw["amenity"="school"](around.cand:80);)->.excluded;' in query
    assert '(.cand; - nwr.cand(around.excluded:80);)->.cand;' in query
    assert query.endswith("nwr.cand;out center 200;")


def test_build_query_defaults_the_exclusion_radius_to_within_m() -> None:
    query = overpass_intersect.build_query(
        54.6, 25.2, TWO_FEATURES, 300.0, 15.0, 25.0, exclude=["amenity=school"])
    assert "(around.cand:300)" in query


def test_query_rejects_too_many_exclusions() -> None:
    with pytest.raises(ValueError, match="at most 2"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, TWO_FEATURES, exclude=["a=b", "c=d", "e=f"],
            fetch=lambda *_a: (200, b"{}", 0.0), mirrors=("http://x",),
        )


def test_query_rejects_a_bad_exclusion_radius() -> None:
    with pytest.raises(ValueError, match="exclude_m"):
        overpass_intersect.query_spatial_intersection(
            54.6, 25.2, TWO_FEATURES, exclude=["amenity=school"], exclude_m=0.0,
            fetch=lambda *_a: (200, b"{}", 0.0), mirrors=("http://x",),
        )


def test_query_roundtrip_sends_the_exclusion_and_filters_hits() -> None:
    sent: list[str] = []

    def fetch(_url: str, query: str, _timeout: float) -> tuple[int, bytes, float]:
        sent.append(query)
        return 200, _point_json(54.6, 25.2), 0.1

    result = overpass_intersect.query_spatial_intersection(
        54.6, 25.2, TWO_FEATURES, exclude=["amenity=school"], exclude_m=75.0,
        timeout=5.0, fetch=fetch, mirrors=("http://x",),
    )
    assert len(sent) == 1
    assert '(nw["amenity"="school"](around.cand:75);)->.excluded;' in sent[0]
    assert '(.cand; - nwr.cand(around.excluded:75);)->.cand;' in sent[0]
    assert result["ok"] is True
    assert result["count"] == 1
    assert result["query"] == sent[0]


def test_query_still_works_when_the_excluded_set_is_empty() -> None:
    result = overpass_intersect.query_spatial_intersection(
        54.6, 25.2, TWO_FEATURES, exclude=["amenity=school"], timeout=5.0,
        fetch=lambda *_a: (200, b'{"elements": []}', 0.0), mirrors=("http://x",),
    )
    assert result == {"ok": True, "count": 0, "hits": [], "query": result["query"]}


def test_dispatch_parses_exclude_and_passes_it_through(tmp_path, monkeypatch) -> None:
    seen: dict[str, object] = {}

    def fake_intersect(*_args: object, **kwargs: object) -> dict[str, object]:
        seen.update(kwargs)
        return {"ok": True, "count": 0, "hits": [], "query": "q"}

    monkeypatch.setattr(
        overpass_intersect, "query_spatial_intersection", fake_intersect)
    ctx = ToolContext(
        tmp_path / "q.jpg", tmp_path, Board(tmp_path / "board.json"), timeout=5.0)
    result = dispatch("overpass_intersect", {
        "anchor_lat": 54.6, "anchor_lon": 25.2, "features": TWO_FEATURES,
        "exclude": ["amenity=school"], "exclude_m": 60.0}, ctx)
    assert result.ok
    assert seen["exclude"] == ("amenity=school",)
    assert seen["exclude_m"] == 60.0


def test_dispatch_rejects_exclusions_over_the_cap(tmp_path) -> None:
    ctx = ToolContext(
        tmp_path / "q.jpg", tmp_path, Board(tmp_path / "board.json"), timeout=5.0)
    result = dispatch("overpass_intersect", {
        "anchor_lat": 54.6, "anchor_lon": 25.2, "features": TWO_FEATURES,
        "exclude": ["amenity=school", "amenity=bar", "amenity=pub"]}, ctx)
    assert not result.ok
    assert "at most 2" in str(result.error)
