import io
import json
from pathlib import Path

import numpy as np
import pytest
import requests
from PIL import Image

from geo_rails import street_api


class FakeResponse:
    def __init__(self, status=200, text="", content=b"", payload=None):
        self.status_code, self.text, self.content, self.payload = status, text, content, payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self.payload is None:
            raise ValueError("no json payload")
        return self.payload


class FakeSession:
    def __init__(self, handler):
        self.handler, self.calls = handler, []

    def _call(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.handler(method, url, kwargs)

    def get(self, url, **kwargs):
        return self._call("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._call("POST", url, **kwargs)


def image_response(textured=True, size=(640, 480)):
    array = np.full((size[1], size[0], 3), 128, dtype=np.uint8)
    if textured:
        array = np.random.default_rng(3).integers(0, 255, array.shape, dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG")
    return FakeResponse(content=buffer.getvalue())


def gsv_body(panoid="XlVh96-Z9lAI5tKrU2O4Yg", lat=51.5, lon=-0.12, heading=87.5, date=(2023, 7, 1)):
    location = [[None, None, lat, lon], None, [heading]]
    return [None, [None, panoid], None, None, None, [[None, location]], [None] * 7 + [list(date)]]


def gsv_payload(panoid="XlVh96-Z9lAI5tKrU2O4Yg", **kwargs):
    return json.dumps([[0], gsv_body(panoid, **kwargs)])


def pano_feature(photo_id="p1", lat=51.5, lon=-0.12, heading=10, fov=None, width=None, height=None):
    props = {"view:azimuth": heading} if heading is not None else {}
    if fov is not None:
        props["field_of_view"] = fov
    asset = {"href": f"https://example.test/{photo_id}.jpg"}
    if width is not None:
        asset["width"] = width
    if height is not None:
        asset["height"] = height
    return {
        "id": photo_id,
        "geometry": {"type": "Point", "coordinates": [lon, lat]},
        "properties": props,
        "assets": {"sd": asset},
    }


def karta_entry(photo_id="k1", lat=51.5, lon=-0.12, heading=5, path="2020/01/k1.jpg"):
    return {"id": photo_id, "lat": lat, "lng": lon, "heading": heading, "filepathLTh": path}


def test_parse_gsv_jsonp_and_grpc():
    jsonp = f"_xdc_._v2mub5({gsv_payload()});"
    meta = street_api.parse_gsv_metadata(jsonp)
    assert meta.panoid == "XlVh96-Z9lAI5tKrU2O4Yg"
    assert (meta.lat, meta.lon, meta.heading, meta.date) == (51.5, -0.12, 87.5, "2023-07")
    grpc = ")]}'\n" + gsv_payload("SecondPanoid0000000000", date=(2020, 1))
    assert street_api.parse_gsv_metadata(grpc).date == "2020-01"


def test_parse_gsv_no_coverage_and_malformed():
    assert street_api.parse_gsv_metadata("[[5], null]") is None
    with pytest.raises(ValueError):
        street_api.parse_gsv_metadata("")
    with pytest.raises(ValueError):
        street_api.parse_gsv_metadata('[0, {"wrong": true}]')
    with pytest.raises(ValueError):
        street_api.parse_gsv_metadata("not json at all")


def test_parse_panoramax_interior_and_equirect():
    feature = pano_feature("eq", lat=51.51, lon=-0.11, heading=None, fov=360)
    feature["properties"]["pers:interior_orientation"] = {"heading": 42, "field_of_view": 360}
    ratio = pano_feature("ratio", width=800, height=400)
    photos = street_api.parse_panoramax({"features": [feature, {"bad": 1}, pano_feature("flat", width=640, height=480), ratio]})
    assert len(photos) == 3
    assert photos[0].equirect and photos[0].heading == 42
    assert not photos[1].equirect and photos[1].photo_id == "flat"
    assert photos[2].equirect
    with pytest.raises(TypeError):
        street_api.parse_panoramax([])
    assert street_api.parse_panoramax({"features": None}) == []


def test_equirect_to_perspective_yaw_changes_view():
    image = np.zeros((180, 360, 3), dtype=np.uint8)
    image[:, :180] = (30, 60, 90)
    image[:, 180:] = (210, 230, 250)
    forward = street_api.equirect_to_perspective(image, 0)
    back = street_api.equirect_to_perspective(image, 180)
    assert forward.shape == back.shape == (768, 1024, 3)
    assert not np.array_equal(forward, back)
    assert forward.mean() != back.mean()


def test_parse_kartaview_urls_and_skips():
    payload = {
        "result": {
            "data": [
                karta_entry("rel", path="2020/01/a.jpg"),
                karta_entry("full", path="https://cdn.example.test/b.jpg"),
                {"id": "fp", "lat": 51.5, "lng": -0.12, "filepath": "files/photo/c.jpg"},
                {"id": "thumb", "lat": 51.5, "lng": -0.12, "filepathTh": "d.jpg"},
                {"id": "missing", "lat": 51.5, "lng": -0.12},
            ]
        }
    }
    photos = street_api.parse_kartaview(payload)
    assert [p.photo_id for p in photos] == ["rel", "full", "fp", "thumb"]
    assert photos[0].url == "https://storage.openstreetcam.org/files/photo/2020/01/a.jpg"
    assert photos[1].url == "https://cdn.example.test/b.jpg"
    assert photos[2].url == "https://storage.openstreetcam.org/files/photo/c.jpg"
    assert photos[3].url == "https://storage.openstreetcam.org/files/photo/d.jpg"
    with pytest.raises(TypeError):
        street_api.parse_kartaview("nope")
    assert street_api.parse_kartaview({"result": {"data": None}}) == []


def test_fetch_gsv_falls_back_to_grpc_web(tmp_path):
    def handler(method, url, kwargs):
        if method == "POST":
            return FakeResponse(text=gsv_payload())
        if "GeoPhotoService" in url:
            return FakeResponse(status=404)
        return image_response()

    session = FakeSession(handler)
    views = street_api.fetch_gsv_views(session, 51.5, -0.12, tmp_path, [0.0, 90.0], 50)
    assert [v.heading for v in views] == [0.0, 90.0]
    assert all(Path(v.path).is_file() for v in views)
    assert any(call[0] == "POST" for call in session.calls)
    assert all(call[2]["timeout"] > 0 for call in session.calls)


def test_fetch_gsv_rejects_blank_and_has_no_coverage(tmp_path):
    def blank_handler(method, url, kwargs):
        if method == "POST" or "SingleImageSearch" in url:
            return FakeResponse(text=gsv_payload())
        return image_response(textured=False)

    assert street_api.fetch_gsv_views(FakeSession(blank_handler), 51.5, -0.12, tmp_path, [0.0], 50) == []
    no_coverage = FakeSession(lambda method, url, kwargs: FakeResponse(text="[[5], null]"))
    assert street_api.fetch_gsv_views(no_coverage, 51.5, -0.12, tmp_path, [0.0], 50) == []


def test_fetch_panoramax_equirect_crops_each_heading(tmp_path):
    payload = {"features": [pano_feature("eq", fov=360)]}

    def handler(method, url, kwargs):
        return FakeResponse(payload=payload) if "api.panoramax.xyz" in url else image_response()

    views = street_api.fetch_panoramax_views(FakeSession(handler), 51.5, -0.12, tmp_path, [0.0, 90.0], 60)
    assert len(views) == 2
    assert all(v.source == "panoramax" and Path(v.path).is_file() for v in views)


def test_fetch_panoramax_flat_picks_closest_heading(tmp_path):
    payload = {"features": [pano_feature("north", heading=10), pano_feature("south", heading=190)]}
    session = FakeSession(lambda method, url, kwargs: FakeResponse(payload=payload) if "api.panoramax" in url else image_response())
    views = street_api.fetch_panoramax_views(session, 51.5, -0.12, tmp_path, [0.0, 180.0], 60)
    assert [Path(v.path).name for v in views] == ["panoramax_north_0.jpg", "panoramax_south_180.jpg"]


def test_fetch_kartaview_picks_closest_and_dedupes_headings(tmp_path):
    payload = {"result": {"data": [karta_entry("north", heading=5), karta_entry("south", heading=185)]}}
    session = FakeSession(lambda method, url, kwargs: FakeResponse(payload=payload) if "api.kartaview" in url else image_response())
    views = street_api.fetch_kartaview_views(session, 51.5, -0.12, tmp_path, [0.0, 180.0], 60)
    assert len(views) == 2
    assert Path(views[0].path).name == "kartaview_north_0.jpg"
    assert Path(views[1].path).name == "kartaview_south_180.jpg"


def test_fetch_street_views_falls_back_when_primary_fails(tmp_path):
    payload = {"features": [pano_feature("pano", heading=5)]}

    def handler(method, url, kwargs):
        if "api.panoramax" in url:
            return FakeResponse(payload=payload)
        if "example.test" in url:
            return image_response()
        return FakeResponse(status=404)

    result = street_api.fetch_street_views(51.5, -0.12, tmp_path, headings=(0, 90), sources=("gsv", "panoramax"), session=FakeSession(handler))
    assert result and all(item["source"] == "panoramax" for item in result)
    assert set(result[0]) == {"source", "path", "lat", "lon", "heading", "panoid", "date", "distance_m", "status"}


def test_fetch_street_views_raises_when_last_source_fails(tmp_path):
    session = FakeSession(lambda method, url, kwargs: FakeResponse(status=404))
    with pytest.raises(street_api.StreetApiError):
        street_api.fetch_street_views(51.5, -0.12, tmp_path, sources=("gsv",), session=session)


def test_fetch_street_views_heading_dedupe(tmp_path):
    def handler(method, url, kwargs):
        if method == "POST" or "SingleImageSearch" in url:
            return FakeResponse(text=gsv_payload())
        return image_response()

    session = FakeSession(handler)
    result = street_api.fetch_street_views(51.5, -0.12, tmp_path, headings=(0, 360, 0, 90), sources=("gsv",), session=session)
    assert [item["heading"] for item in result] == [0.0, 90.0]
    assert len([c for c in session.calls if "thumbnail" in c[1]]) == 2


def test_invalid_arguments_are_rejected(tmp_path):
    with pytest.raises(ValueError):
        street_api.fetch_street_views(91, 0, tmp_path, session=FakeSession(lambda *a: None))
    with pytest.raises(ValueError):
        street_api.fetch_street_views(51.5, -0.12, tmp_path, headings=(), session=FakeSession(lambda *a: None))
    with pytest.raises(ValueError):
        street_api.fetch_street_views(51.5, -0.12, tmp_path, sources=("nope",), session=FakeSession(lambda *a: None))

def test_coverage_tile_parse_and_ggpht_fallback(tmp_path):
    coverage = [None, [None, [[["pano"]]]]]
    def handler(method, url, kwargs):
        if "photometa" in url:
            return FakeResponse(text=json.dumps(coverage))
        if method == "POST" or "SingleImageSearch" in url:
            return FakeResponse(text=gsv_payload())
        if "streetviewpixels" in url:
            return FakeResponse(status=403)
        if "geo0.ggpht.com" in url:
            return image_response()
        return FakeResponse(status=404)
    session = FakeSession(handler)
    views = street_api.fetch_gsv_views(session, 51.5, -0.12, tmp_path, [0.0], 50)
    assert len(views) == 1 and Path(views[0].path).is_file()
    assert any("geo0.ggpht.com" in call[1] for call in session.calls)


def test_coverage_parser_distinguishes_empty_from_unreadable():
    from geo_rails import _gsv_coverage as cov
    assert cov.parse_coverage(json.dumps([None, None])) is False
    assert cov.parse_coverage(json.dumps([None, [None, [["pano"]]]])) is True
    assert cov.parse_coverage("") is None
    assert cov.parse_coverage("not json") is None
    assert cov.parse_coverage(")]}'\n" + json.dumps([None, None])) is False
    assert cov.tile_xy(51.5, -0.12) == cov.tile_xy(51.5, 360 - 0.12)

