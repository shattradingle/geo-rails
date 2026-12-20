"""Adversarial regression tests for all 14 off-street security, wiring, and edge-case bugs."""

from __future__ import annotations

import io
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from geo_rails import (
    _detective_prompt,
    _detective_tools,
    _lookaround,
    _offstreet_safe,
    board,
    oblique_venue,
    offstreet,
    planning_photos,
    street_api,
    structural_narrow,
)
from geo_rails._detective_tools_base import ToolContext
from geo_rails._street_errors import StreetApiError


def _jpg(w: int = 320, h: int = 240, seed: int = 3) -> bytes:
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    arr = np.clip(
        np.stack([
            140 + 45 * x + 25 * np.sin(y * 14),
            80 + 30 * y + 20 * np.cos(x * 10),
            65 + 25 * (1 - x) + 0 * y,
        ], axis=-1) + rng.normal(0, 18, size=(h, w, 3)),
        0, 255,
    ).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=90)
    return buf.getvalue()


@dataclass
class _Resp:
    status_code: int = 200
    text: str = ""
    content: bytes = b""
    _json: Any = None
    headers: dict[str, str] | None = None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


class _Sess:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.urls: list[str] = []

    def get(self, url: str, params=None, headers=None, timeout=None, allow_redirects=True):
        self.urls.append(url)
        return self._fn(url, params, headers)

    def post(self, url: str, data=None, headers=None, timeout=None):
        self.urls.append(url)
        return self._fn(url, data, headers)


def test_path_traversal_confined_in_all_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "nested" / "out"
    jpg = _jpg()
    # Look Around traversal + heading collision
    meta = [SimpleNamespace(position=SimpleNamespace(yaw=y), lens_projection=SimpleNamespace(fov_s=1.5, fov_h=1.5, cy=0.0)) for y in (0.0, -1.5, 3.1, 1.5)]
    pano = SimpleNamespace(id="../../evil", lat=51.51, lon=-0.12, heading=0.0, date=None, coverage_type=SimpleNamespace(name="BACKPACK"), camera_metadata=meta)
    la = SimpleNamespace(get_coverage_tile_by_latlon=lambda *a: SimpleNamespace(panos=[pano]), Authenticator=object, get_panorama_face=lambda *a, **kw: jpg)
    monkeypatch.setattr(_lookaround, "_load_lookaround_module", lambda: la)
    views = _lookaround.fetch_lookaround_views(51.51, -0.12, out, headings=(0.1, 0.9), radius_m=50.0)
    assert len(views) == 2
    assert len({v["path"] for v in views}) == 2
    assert all(Path(v["path"]).resolve().is_relative_to(out.resolve()) for v in views)

    # Planning prefix traversal
    pdf = tmp_path / "doc.pdf"
    Image.open(io.BytesIO(jpg)).save(pdf, "PDF")
    saved = planning_photos.extract_pdf_photos(pdf, out, prefix="../../escaped")
    assert saved and all(p.resolve().is_relative_to(out.resolve()) for p in saved)


def test_ssrf_and_unsafe_schemes_blocked(tmp_path: Path) -> None:
    assert _offstreet_safe.is_safe_public_url("file:///etc/passwd") is False
    assert _offstreet_safe.is_safe_public_url("javascript:alert(1)") is False
    assert _offstreet_safe.is_safe_public_url("http://127.0.0.1:8796/x.jpg") is False
    assert _offstreet_safe.is_safe_public_url("http://169.254.169.254/latest/meta-data/") is False
    assert _offstreet_safe.is_safe_public_url("https://s3.geograph.org.uk/a.jpg", allowed_hosts=("geograph.org.uk",)) is True

    with pytest.raises(ValueError):
        planning_photos.discover_document_links("file:///etc/passwd")

    sess = _Sess(lambda u, p, h: _Resp(200, text='<table><tr><td>Photo</td><td><a href="http://127.0.0.1:8796/rear.jpg">View</a></td></tr></table>'))
    docs = planning_photos.discover_document_links("https://pa.council.gov.uk/app/1", session=sess)
    assert docs == []


def test_decompression_bomb_caught_as_street_api_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 200)
    with pytest.raises(StreetApiError):
        _offstreet_safe.decode_image_bytes(_jpg(320, 240))


def test_idox_html_unescape_fragment_and_querystring_jpg(tmp_path: Path) -> None:
    assert planning_photos._idox_docs_url("https://pa.gov.uk/app?keyVal=1#summary") == (
        "https://pa.gov.uk/app?keyVal=1&activeTab=documents"
    )
    html = '<table><tr><td>Existing Photo</td><td><a href="/dl?file=rear.jpg&amp;token=abc">View</a></td></tr></table>'
    jpg = _jpg(360, 280)
    sess = _Sess(lambda u, p, h: _Resp(200, text=html) if "app" in u else _Resp(200, content=jpg))
    docs = planning_photos.discover_document_links("https://pa.council.gov.uk/app/1", session=sess)
    assert docs and "&amp;" not in docs[0]["url"] and "&token=abc" in docs[0]["url"]
    saved = planning_photos._harvest_doc(sess, docs[0], tmp_path, "p0", 4)
    assert len(saved) == 1


def test_pdfimages_timeout_returns_empty_not_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = tmp_path / "slow.pdf"
    pdf.write_bytes(b"%PDF-1.4 dummy")
    monkeypatch.setattr(
        subprocess, "run",
        lambda *a, **kw: (_ for _ in ()).throw(subprocess.TimeoutExpired(["pdfimages"], 20)),
    )
    assert planning_photos.extract_pdf_photos(pdf, tmp_path / "out") == []


def test_nhle_lowercase_grades_bool_entry_and_small_radius() -> None:
    seen_params: list[dict[str, Any]] = []
    seen_urls: list[str] = []

    def fn(u, p, h):
        seen_urls.append(u)
        if isinstance(p, dict):
            seen_params.append(p)
        return _Resp(200, _json={"features": [{"attributes": {"ListEntry": True, "Name": "X", "Grade": "II", "hyperlink": "http://127.0.0.1/x"}, "geometry": {"x": -0.1, "y": 51.5}}]})

    structural_narrow.query_nhle_listed(
        51.5, -0.1, radius_m=0.5, grades=("ii*", "ii"), keywords=("brick",),
        fetch_descriptions=True, session=_Sess(fn),
    )
    assert seen_params[0]["where"] == "Grade IN ('II*','II')"
    assert seen_params[0]["distance"] == "1"
    assert not any("10True" in u or "127.0.0.1" in u for u in seen_urls)


def test_compact_result_keeps_offstreet_fields_and_empty_does_not_pollute_board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comp = _detective_prompt.compact_result({
        "ok": True, "action": "oblique_aerial", "mode": "esri_z19_courtyard",
        "earth_3d_url": "https://earth.google.com/web/@51,0", "errors": {},
        "applications_checked": 3, "pinned_ids": ["h01"],
    })
    for key in ("mode", "earth_3d_url", "errors", "applications_checked", "pinned_ids"):
        assert key in comp

    q = tmp_path / "q.jpg"
    q.write_bytes(_jpg(64, 64))
    ctx = ToolContext(query_image=q, out_dir=tmp_path / "run", board=board.Board(tmp_path / "board.json"))
    monkeypatch.setattr(offstreet, "fetch_offstreet_views", lambda *a, **kw: {"views": [], "errors": {}, "count": 0})
    res = _detective_tools.dispatch("offstreet", {"lat": 51.4779, "lon": -0.005, "sources": ["geograph"]}, ctx)
    assert res.ok is False
    assert ctx.board.candidates == {}

    # Greenwich lon=0.0 preserved
    p = tmp_path / "g.jpg"
    p.write_bytes(_jpg(120, 90))
    monkeypatch.setattr(
        offstreet, "fetch_offstreet_views",
        lambda *a, **kw: {"views": [{"source": "geograph", "path": str(p), "lat": 51.4779, "lon": 0.0, "status": "ok"}], "errors": {}, "count": 1},
    )
    res2 = _detective_tools.dispatch("offstreet", {"lat": 51.4779, "lon": -0.005, "sources": ["geograph"]}, ctx)
    assert res2.ok is True
    assert ctx.view_coords[str(p.resolve())] == (51.4779, 0.0)
    unlocated = tmp_path / "unlocated.jpg"
    unlocated.write_bytes(_jpg(80, 60))
    monkeypatch.setattr(offstreet, "fetch_offstreet_views", lambda *a, **kw: {
        "views": [{"source": "geograph", "path": str(unlocated), "lat": 51.4779, "status": "ok"}],
        "errors": {}, "count": 1,
    })
    res3 = _detective_tools.dispatch("offstreet", {"lat": 51.4779, "lon": -0.005, "sources": ["geograph"]}, ctx)
    assert res3.ok and str(unlocated.resolve()) not in ctx.view_coords


def test_street_api_passes_session_and_lookaround_validates_lens(tmp_path: Path) -> None:
    sess = _Sess(lambda u, p, h: _Resp(200, _json={"items": []}))
    assert street_api.fetch_street_views(51.5, -0.1, tmp_path, sources=("geograph",), session=sess) == []
    assert len(sess.urls) == 1

    with pytest.raises(ValueError):
        _lookaround.fetch_lookaround_views(999.0, 0.0, tmp_path)
    with pytest.raises(ValueError):
        _lookaround.fetch_lookaround_views(51.5, -0.1, tmp_path, fov=0.0)


def test_oblique_bearing_wrap_and_negative_tile_bounds(tmp_path: Path) -> None:
    jpg = _jpg(256, 256)
    sess = _Sess(lambda u, p, h: _Resp(200, content=jpg))
    res = oblique_venue.fetch_oblique_aerial(90.0, -180.0, tmp_path, zoom=19, bearings=(359.9, 0.0, 90, 90), session=sess)
    assert not any("/-1" in u for u in sess.urls)
    assert [v["heading"] for v in res["views"]] == [0.0, 90.0]


def test_starved_review_ssrf_redirects_noncanonical_ips_and_case_insensitive_headers(tmp_path: Path) -> None:
    from requests.structures import CaseInsensitiveDict

    for bad in ("http://127.1:8796/a.jpg", "http://2130706433/a.jpg", "http://0x7f000001/a.jpg"):
        assert _offstreet_safe.is_safe_public_url(bad) is False

    # 302 redirect to metadata IP must be blocked
    redir_sess = _Sess(lambda u, p, h: _Resp(302, headers=CaseInsensitiveDict({"Location": "http://169.254.169.254/latest/meta-data/"})))
    with pytest.raises(ValueError, match="unsafe URL"):
        _offstreet_safe.safe_get(redir_sess, "https://pa.council.gov.uk/app/1")

    # CaseInsensitiveDict Content-Type / Content-Length honored in planning_photos
    assert planning_photos._looks_like_image("https://pa.gov.uk/dl", CaseInsensitiveDict({"content-type": "image/jpeg"}), b"") is True
    big_sess = _Sess(lambda u, p, h: _Resp(200, content=_jpg(), headers=CaseInsensitiveDict({"Content-Length": str(30 * 1024 * 1024)})))
    assert planning_photos._harvest_doc(big_sess, {"url": "https://pa.council.gov.uk/big.pdf"}, tmp_path, "p", 3) == []


def test_starved_review_geograph_collision_lookaround_fallback_and_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from geo_rails import _detective_gate, _detective_guard
    from geo_rails._detective_tools_base import resolve_image

    # Geograph shared 24-char prefix must not overwrite
    jpg = _jpg(320, 240)
    payload = {"items": [
        {"guid": "https://www.geograph.org.uk/photo/1111111", "title": "A", "lat": 51.51, "long": -0.12, "thumb": "https://s3.geograph.org.uk/a_120x120.jpg"},
        {"guid": "https://www.geograph.org.uk/photo/2222222", "title": "B", "lat": 51.5101, "long": -0.12, "thumb": "https://s3.geograph.org.uk/b_120x120.jpg"},
    ]}
    gsess = _Sess(lambda u, p, h: _Resp(200, _json=payload) if "syndicator" in u else _Resp(200, content=jpg))
    gviews = offstreet.fetch_geograph_views(51.51, -0.12, tmp_path / "geo", radius_m=200.0, session=gsess)
    assert len(gviews) == 2 and len({v["path"] for v in gviews}) == 2

    # Look Around camera_metadata=None falls back cleanly in street_api
    bad_pano = SimpleNamespace(id=1, lat=51.51, lon=-0.12, heading=0.0, date=None, coverage_type=None, camera_metadata=None)
    la = SimpleNamespace(get_coverage_tile_by_latlon=lambda *a: SimpleNamespace(panos=[bad_pano]), Authenticator=object, get_panorama_face=lambda *a, **kw: jpg)
    monkeypatch.setattr(_lookaround, "_load_lookaround_module", lambda: la)
    views = street_api.fetch_street_views(51.51, -0.12, tmp_path / "fb", sources=("lookaround", "geograph"), radius_m=200.0, session=gsess)
    assert views and views[0]["source"] == "geograph"

    # resolve_image finds staged offstreet/planning/oblique contact-sheet labels
    q = tmp_path / "q.jpg"
    q.write_bytes(jpg)
    ctx = ToolContext(query_image=q, out_dir=tmp_path / "run", board=board.Board(tmp_path / "board.json"))
    monkeypatch.setattr(
        planning_photos, "fetch_planning_photos",
        lambda lat, lon, out_dir, **kw: {
            "views": [{"source": "planning", "path": str((Path(out_dir) / "p0.jpg").write_bytes(jpg) and (Path(out_dir) / "p0.jpg")), "lat": lat, "lon": lon, "status": "ok"}],
            "count": 1, "applications_checked": 1, "errors": {},
        },
    )
    res = _detective_tools.dispatch("planning_photos", {"lat": 51.51, "lon": -0.12}, ctx)
    assert res.ok is True
    bare = Path(res.payload["view_paths"][0]).name
    assert resolve_image(bare, ctx).is_file()

    # Guard + gate include offstreet/planning_photos
    assert {"offstreet", "planning_photos", "structural_narrow", "oblique_aerial"} <= _detective_guard.VERIFY_RESET
    assert {"offstreet", "planning_photos", "structural_narrow", "oblique_aerial"} <= _detective_gate.RING_TOOLS

