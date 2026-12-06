"""TDD tests for geo_rails.global_street (regional routing, 7 streetlevel nets, GSV history)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from geo_rails import _solver_support, _spot_snap, global_street, street_api


def _rgb(w: int = 512, h: int = 256, seed: int = 1) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(30, 225, size=(h, w, 3), dtype=np.uint8), mode="RGB")


def test_regional_sources_routes_non_gsv_countries() -> None:
    kr = global_street.regional_sources(37.5665, 126.9780)
    assert kr[:2] == ("naver", "kakao")
    ru = global_street.regional_sources(55.7558, 37.6173)
    assert ru[0] == "yandex"
    cz = global_street.regional_sources(50.0875, 14.4213)
    assert "mapy" in cz[:2]
    ic = global_street.regional_sources(64.1466, -21.9426)
    assert "ja" in ic[:2]
    cn = global_street.regional_sources(39.9042, 116.4074)
    assert cn[0] == "baidu"
    uk = global_street.regional_sources(51.5129, -0.1280)
    assert uk[0] == "gsv" and "lookaround" in uk and "streetside" in uk and "geograph" in uk


def test_fetch_provider_views_equirect_and_cubemap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pano = SimpleNamespace(id="y123", lat=55.7558, lon=37.6173, heading=0.0, date="2024-05")
    fake_mod = SimpleNamespace(
        find_panorama=lambda lat, lon, **kw: fake_pano,
        get_panorama=lambda pano, **kw: _rgb(512, 256, seed=4),
    )
    monkeypatch.setattr(global_street, "_load_provider", lambda name: fake_mod)
    views = global_street.fetch_provider_views(
        "yandex", 55.7558, 37.6173, tmp_path / "ya", headings=(0, 90, 180, 270), radius_m=80.0
    )
    assert len(views) == 4
    assert all(v["source"] == "yandex" and Path(v["path"]).is_file() for v in views)

    # Cubemap provider (streetside returns list of faces)
    ss_pano = SimpleNamespace(id=777, lat=51.5129, lon=-0.1280, heading=0.0, date="2023-01")
    ss_mod = SimpleNamespace(
        find_panoramas=lambda lat, lon, **kw: [ss_pano],
        get_panorama=lambda pano, **kw: [_rgb(256, 256, seed=i + 1) for i in range(6)],
    )
    monkeypatch.setattr(global_street, "_load_provider", lambda name: ss_mod)
    sviews = global_street.fetch_provider_views(
        "streetside", 51.5129, -0.1280, tmp_path / "ss", headings=(0, 90, 180, 270), radius_m=80.0
    )
    assert len(sviews) == 4
    assert all(v["source"] == "streetside" and Path(v["path"]).is_file() for v in sviews)


def test_fetch_gsv_historical_prefers_winter_and_distinct_years(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    h_summer = SimpleNamespace(id="h_2024_jul", lat=51.5129, lon=-0.1280, date=SimpleNamespace(year=2024, month=7))
    h_winter = SimpleNamespace(id="h_2022_jan", lat=51.5129, lon=-0.1280, date=SimpleNamespace(year=2022, month=1))
    h_winter2 = SimpleNamespace(id="h_2019_feb", lat=51.5129, lon=-0.1280, date=SimpleNamespace(year=2019, month=2))
    latest = SimpleNamespace(
        id="latest_2025", lat=51.5129, lon=-0.1280, heading=0.0,
        date=SimpleNamespace(year=2025, month=6), historical=[h_summer, h_winter, h_winter2],
    )
    monkeypatch.setattr(
        global_street, "_load_provider",
        lambda name: SimpleNamespace(find_panorama=lambda lat, lon, **kw: latest),
    )
    fetched_ids: list[str] = []

    def fake_pano_views(sess, meta, out_dir, headings, **kw):
        fetched_ids.append(meta.panoid)
        p = Path(out_dir) / f"gsv_{meta.panoid}_0.jpg"
        p.parent.mkdir(parents=True, exist_ok=True)
        _rgb(120, 90).save(p, format="JPEG")
        return [street_api.StreetView("gsv_hist", str(p), meta.lat, meta.lon, 0.0, meta.panoid, meta.date, 0.0, "ok")]

    monkeypatch.setattr(street_api, "fetch_gsv_pano_views", fake_pano_views)
    views = global_street.fetch_gsv_historical_views(
        51.5129, -0.1280, tmp_path / "hist", max_dates=2, prefer_winter=True
    )
    assert fetched_ids == ["h_2022_jan", "h_2019_feb"]
    assert len(views) == 2
    assert all(v["source"] == "gsv_hist" for v in views)


def test_street_api_auto_and_spot_snap_solver_use_offstreet_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, ...]] = []

    def fake_fetch(lat, lon, out_dir, headings=(0, 90, 180, 270), sources=("gsv",), **kw):
        calls.append(tuple(sources))
        return []

    monkeypatch.setattr(street_api, "fetch_street_views", fake_fetch)
    _spot_snap._default_fetch(51.5129, -0.1280, tmp_path / "snap", (0, 90), 60.0, 1)
    assert "lookaround" in calls[0] and "streetside" in calls[0]

    calls.clear()
    _solver_support._candidate_views(
        {"id": "h01", "lat": 51.5129, "lon": -0.1280}, tmp_path / "sol", (0, 90), []
    )
    assert any("lookaround" in src_list for src_list in calls)
