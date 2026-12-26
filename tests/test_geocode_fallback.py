"""Red-first regression tests for resilient multi-clause Nominatim + Photon fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from geo_rails import _detective_tools_lookup as lookup
from geo_rails._detective_tools_base import ToolContext
from geo_rails.board import Board


def _ctx(tmp_path: Path) -> ToolContext:
    img = tmp_path / "q.jpg"
    img.write_bytes(b"\xff\xd8\xff\xd9")
    return ToolContext(img, tmp_path / "out", Board(tmp_path / "board.json", reset=True))


def test_relax_queries_drops_only_middle_clauses() -> None:
    from geo_rails._geocode_fallback import relax_nominatim_queries

    assert relax_nominatim_queries("Western Hills Motel, Agave Mexican Restaurant, Arizona") == [
        "Western Hills Motel, Arizona",
    ]
    assert relax_nominatim_queries("101 Minquan Road, Xitun District, Taichung, Taiwan") == [
        "101 Minquan Road, Taichung, Taiwan",
        "101 Minquan Road, Taiwan",
    ]
    # Never drop the city from a 2-part "Street, City" query.
    assert relax_nominatim_queries("Rue de la Pente, Marseille") == []
    assert relax_nominatim_queries("SinglePlace") == []


def test_run_nominatim_recovers_via_middle_clause_relaxation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls: list[str] = []

    def fake_nominatim(query: str, codes: str, limit: int, timeout: float) -> list[lookup.NominatimHit]:
        calls.append(query)
        if query == "Western Hills Motel, Arizona":
            return [lookup.NominatimHit(35.1959, -111.6290, "Western Hills Motel, Flagstaff, AZ", "us")]
        return []

    monkeypatch.setattr(lookup, "nominatim_search", fake_nominatim)
    monkeypatch.setattr(
        "geo_rails._geocode_fallback.photon_search",
        lambda *a, **kw: pytest.fail("photon should not run when relaxed nominatim succeeds"),
    )

    ctx = _ctx(tmp_path)
    res = lookup.run_nominatim(
        {"query": "Western Hills Motel, Agave Mexican Restaurant, Arizona", "countrycodes": "us"},
        ctx,
    )
    assert res.ok is True
    assert calls == [
        "Western Hills Motel, Agave Mexican Restaurant, Arizona",
        "Western Hills Motel, Arizona",
    ]
    assert res.payload["count"] == 1
    assert res.payload["resolved_via"] == "nominatim_relaxed"
    assert res.payload["resolved_query"] == "Western Hills Motel, Arizona"


def test_photon_filter_rejects_generic_only_mismatches_and_accepts_typos_and_cjk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from geo_rails._geocode_fallback import photon_search

    class _Resp:
        def __init__(self, features: list[dict[str, Any]]) -> None:
            self.status_code = 200
            self._features = features

        def json(self) -> dict[str, Any]:
            return {"features": self._features}

    # 1. Generic-only mismatch ("ROVAC fitness equipment park" -> "Aloysia Moore Park Fitness Equipment")
    monkeypatch.setattr(
        "geo_rails._geocode_fallback.requests.get",
        lambda *a, **kw: _Resp([{
            "geometry": {"coordinates": [-117.98, 34.13]},
            "properties": {"name": "Aloysia Moore Park Fitness Equipment", "city": "Duarte", "countrycode": "US"},
        }]),
    )
    assert photon_search("ROVAC fitness equipment park", "us", 5, 5.0) == []

    # 2. Wrong proper noun ("Aizanoi archaeological site, Turkey" -> "Phellos Archaeological Site")
    monkeypatch.setattr(
        "geo_rails._geocode_fallback.requests.get",
        lambda *a, **kw: _Resp([{
            "geometry": {"coordinates": [29.66, 36.24]},
            "properties": {"name": "Phellos Archaeological Site", "city": "Kaş", "countrycode": "TR"},
        }]),
    )
    assert photon_search("Aizanoi archaeological site, Turkey", "tr", 5, 5.0) == []

    # 3. Minor diacritic/typo recovery ("Estrada Fragosoñó 20a, Vigo, Pontevedra" -> "Estrada Fragosiño")
    monkeypatch.setattr(
        "geo_rails._geocode_fallback.requests.get",
        lambda *a, **kw: _Resp([{
            "geometry": {"coordinates": [-8.7127, 42.2113]},
            "properties": {"name": "Estrada Fragosiño", "city": "Vigo", "countrycode": "ES"},
        }]),
    )
    typo_hits = photon_search("Estrada Fragosoñó 20a, Vigo, Pontevedra", "es", 5, 5.0)
    assert len(typo_hits) == 1
    assert typo_hits[0].country_code == "es"

    # 4. Cross-script CJK hit in matching countrycode ("Taichung City Government..." -> 臺中市政府交通局)
    monkeypatch.setattr(
        "geo_rails._geocode_fallback.requests.get",
        lambda *a, **kw: _Resp([{
            "geometry": {"coordinates": [120.6773, 24.1394]},
            "properties": {"name": "臺中市政府交通局", "city": "臺中市", "countrycode": "TW"},
        }]),
    )
    cjk_hits = photon_search("Taichung City Government Transportation Bureau", "tw", 5, 5.0)
    assert len(cjk_hits) == 1
    assert cjk_hits[0].country_code == "tw"
    # Wrong countrycode is strictly rejected
    assert photon_search("Taichung City Government Transportation Bureau", "jp", 5, 5.0) == []


def test_run_nominatim_falls_back_to_photon_without_breaking_direct_hits(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.setattr(lookup, "nominatim_search", lambda *a, **kw: [])
    monkeypatch.setattr(
        "geo_rails._geocode_fallback.photon_search",
        lambda q, codes, limit, timeout: [
            lookup.NominatimHit(24.1394, 120.6773, "臺中市政府交通局, 臺中市, TW", "tw")
        ],
    )
    ctx = _ctx(tmp_path)
    res = lookup.run_nominatim(
        {"query": "Taichung City Government Transportation Bureau", "countrycodes": "tw"},
        ctx,
    )
    assert res.ok is True
    assert res.payload["count"] == 1
    assert res.payload["resolved_via"] == "photon"
    assert len(ctx.board.candidates) == 1
