import cv2
import numpy as np
import pytest

from geo_rails import satellite


def tile(seed=0):
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:, :, 0] = np.arange(256, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.arange(256, dtype=np.uint8)[:, None]
    img[:, :, 2] = (seed * 37) % 255
    return img


def encode(img):
    ok, data = cv2.imencode(".png", img)
    assert ok
    return data.tobytes()


def fake_fetch_for_zoom(zoom_ok, bad_zoom=None):
    def fetch(url, _timeout):
        z = int(url.split("/tile/")[1].split("/")[0])
        if bad_zoom is not None and z == bad_zoom:
            raise satellite.SatelliteError("404")
        if z != zoom_ok:
            raise satellite.SatelliteError("wrong zoom")
        return encode(tile(z))

    return fetch


def test_tile_xy_zero_and_london():
    assert satellite.tile_xy(0.0, 0.0, 0) == pytest.approx((0.5, 0.5))
    x, y = satellite.tile_xy(51.585, -0.070, 19)
    assert 0 < x < 2**19 and 0 < y < 2**19


def test_grid_spec_is_3x3_and_clamped():
    _cx, _cy, coords = satellite.grid_spec(0.0, 0.0, 0)
    assert len(coords) == 9
    assert all(0 <= x <= 0 and 0 <= y <= 0 for x, y in coords)


@pytest.mark.parametrize(
    "lat,lon,zoom", [(91.0, 0.0, 19), (0.0, 181.0, 19), (0.0, 0.0, 21)]
)
def test_tile_xy_rejects_bad_input(lat, lon, zoom):
    with pytest.raises(ValueError):
        satellite.tile_xy(lat, lon, zoom)


def test_stitch_writes_clean_and_annotated(tmp_path):
    result = satellite.stitch_satellite(
        51.585, -0.070, tmp_path, heading=45.0, fetch=fake_fetch_for_zoom(19)
    )
    assert (result.width, result.height) == (768, 768)
    assert result.zoom == 19 and result.fallback is False
    assert result.stddev > satellite.MIN_STD
    clean = cv2.imread(result.path)
    marked = cv2.imread(result.annotated_path)
    assert clean.shape == marked.shape == (768, 768, 3)
    assert not np.array_equal(clean, marked)


def test_stitch_falls_back_when_zoom_19_missing(tmp_path):
    result = satellite.stitch_satellite(
        51.585, -0.070, tmp_path, fetch=fake_fetch_for_zoom(18, bad_zoom=19)
    )
    assert result.zoom == 18 and result.fallback is True
    assert result.requested_zoom == 19


def test_stitch_falls_back_when_zoom_19_blank(tmp_path):
    def fetch(url, _timeout):
        z = int(url.split("/tile/")[1].split("/")[0])
        if z == 19:
            return encode(np.full((256, 256, 3), 128, dtype=np.uint8))
        return encode(tile(z))

    result = satellite.stitch_satellite(51.585, -0.070, tmp_path, fetch=fetch)
    assert result.zoom == 18 and result.fallback is True


def test_stitch_reports_uniform_failure(tmp_path):
    def fetch(_url, _timeout):
        raise satellite.SatelliteError("network down")

    with pytest.raises(satellite.SatelliteError, match="network down"):
        satellite.stitch_satellite(51.585, -0.070, tmp_path, fetch=fetch)


def test_annotate_rejects_nonfinite_heading():
    with pytest.raises(ValueError):
        satellite.annotate(tile(1), 51.585, -0.070, 19, float("nan"))


def google_tile_fetch(url, _timeout):
    fields = dict(part.split("=", 1) for part in url.split("&") if "=" in part)
    z, x, y = int(fields["z"]), int(fields["x"]), int(fields["y"])
    assert 0 <= x < 2**z and 0 <= y < 2**z
    return encode(tile(z))


def test_google_tile_url_math():
    url = satellite.tile_url("google", 17, 65432, 43567)
    assert url == "https://mt1.google.com/vt/lyrs=s&x=65432&y=43567&z=17"
    with pytest.raises(ValueError):
        satellite.tile_url("nope", 17, 1, 1)
    with pytest.raises(ValueError):
        satellite.tile_url("google", 17, -1, 1)


def test_stitch_google_provider(tmp_path):
    result = satellite.stitch_satellite(
        51.585, -0.070, tmp_path, provider="google", fetch=google_tile_fetch
    )
    assert result.zoom == 19
    assert (result.width, result.height) == (768, 768)
    assert result.stddev > satellite.MIN_STD
    with pytest.raises(ValueError):
        satellite.stitch_satellite(
            51.585, -0.070, tmp_path, provider="nope", fetch=google_tile_fetch
        )
