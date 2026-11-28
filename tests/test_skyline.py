
import cv2
import numpy as np
import pytest
from PIL import Image

from geo_rails import skyline

SIZE = 256


def _encode(elevations):
    values = np.asarray(elevations, dtype=np.float64) + 32768.0
    red = np.floor(values / 256.0)
    green = np.floor(values) % 256
    blue = np.floor((values - np.floor(values)) * 256.0)
    rgb = np.stack([red, green, blue], axis=-1).clip(0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert ok
    return encoded.tobytes()


def _constant(elevation):
    return _encode(np.full((SIZE, SIZE), elevation))


class _Reply:
    def __init__(self, body, status=200):
        self.content, self.status_code = body, status


class _TileSession:
    def __init__(self, maker, status=200):
        self.maker, self.status, self.calls = maker, status, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        z, x, y = (int(part.removesuffix(".png")) for part in url.split("/terrarium/")[1].split("/")[:3])
        if self.status != 200:
            return _Reply(b"", self.status)
        return _Reply(self.maker(z, x, y), self.status)


def _latlon_tile(z, x, y):
    n = SIZE * 2**z
    px = np.arange(x * SIZE, (x + 1) * SIZE)[None, :]
    py = np.arange(y * SIZE, (y + 1) * SIZE)[:, None]
    lon = px / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(np.pi * (1.0 - 2.0 * py / n))))
    return np.broadcast_to(lat, (SIZE, SIZE)), np.broadcast_to(lon, (SIZE, SIZE))


def _mountain_tile(origin, target_bearing=120.0):
    def make(z, x, y):
        lat, lon = _latlon_tile(z, x, y)
        dlat = np.radians(lat - origin[0])
        dlon = np.radians(lon - origin[1])
        bearing = np.degrees(
            np.arctan2(
                np.sin(dlon) * np.cos(np.radians(lat)),
                np.cos(np.radians(origin[0])) * np.sin(np.radians(lat))
                - np.sin(np.radians(origin[0])) * np.cos(np.radians(lat)) * np.cos(dlon),
            )
        ) % 360.0
        dist = np.hypot(dlat * 6371008.8, dlon * 6371008.8 * np.cos(np.radians(origin[0])))
        off = np.abs((bearing - target_bearing + 180) % 360 - 180)
        height = np.where((dist > 3000) & (dist < 5000) & (off < 5), 100 + 700 * (1 - off / 5), 100)
        return _encode(height)

    return make


def test_terrarium_decode_exact_edges():
    zero = np.zeros((2, 2, 3), dtype=np.uint8)
    assert np.all(skyline.decode_terrarium(zero) == -32768.0)
    assert skyline.decode_terrarium(np.array([[[128, 0, 0]]]))[0, 0] == pytest.approx(0.0)
    assert skyline.decode_terrarium(np.array([[[127, 156, 0]]]))[0, 0] == pytest.approx(-100.0)
    assert skyline.decode_terrarium(np.array([[[162, 144, 0]]]))[0, 0] == pytest.approx(8848.0)
    assert skyline.decode_terrarium(np.array([[[128, 0, 128]]]))[0, 0] == pytest.approx(0.5)
    with pytest.raises(skyline.SkylineError):
        skyline.decode_terrarium(b"not a png")
    with pytest.raises(skyline.SkylineError):
        skyline.decode_terrarium(np.zeros((2, 2)))


def test_fetch_dem_mosaic_is_cached_and_samples_centre(tmp_path):
    session = _TileSession(lambda *_: _constant(250.0))
    first = skyline.fetch_dem_mosaic(51.5074, -0.1278, radius_km=2, zoom=11, cache_dir=tmp_path, session=session)
    calls = len(session.calls)
    assert calls > 0
    assert first.elevations.shape[0] >= SIZE and first.elevations.shape[1] >= SIZE
    assert float(first.sample(np.array([51.5074]), np.array([-0.1278]))[0]) == pytest.approx(250.0, abs=1)
    second = skyline.fetch_dem_mosaic(51.5074, -0.1278, radius_km=2, zoom=11, cache_dir=tmp_path, session=session)
    assert len(session.calls) == calls
    assert float(second.sample(np.array([51.5074]), np.array([-0.1278]))[0]) == pytest.approx(250.0, abs=1)
    assert all(kwargs["timeout"] == 20.0 for _, kwargs in session.calls)
    assert list(tmp_path.glob("terrarium_11_*.png"))


def test_fetch_dem_mosaic_failures_and_bad_arguments(tmp_path):
    failing = _TileSession(lambda *_: _constant(0.0), status=500)
    with pytest.raises(skyline.SkylineError):
        skyline.fetch_dem_mosaic(51.5, -0.1, radius_km=1, cache_dir=tmp_path, session=failing)
    with pytest.raises(skyline.SkylineError):
        skyline.fetch_dem_mosaic(51.5, -0.1, radius_km=1, cache_dir=tmp_path, session=_TileSession(lambda *_: b"junk"))
    with pytest.raises(ValueError):
        skyline.fetch_dem_mosaic(51.5, -0.1, radius_km=0, cache_dir=tmp_path)
    with pytest.raises(ValueError):
        skyline.fetch_dem_mosaic(86, -0.1, radius_km=1, cache_dir=tmp_path)


def test_corrupt_cached_tile_is_refetched(tmp_path):
    session = _TileSession(lambda *_: _constant(12.0))
    skyline.fetch_dem_mosaic(51.5, -0.1, radius_km=1, zoom=11, cache_dir=tmp_path, session=session)
    tile = next(tmp_path.glob("terrarium_11_*.png"))
    tile.write_bytes(b"truncated")
    before = len(session.calls)
    skyline.fetch_dem_mosaic(51.5, -0.1, radius_km=1, zoom=11, cache_dir=tmp_path, session=session)
    assert len(session.calls) > before


def test_raycast_recovers_synthetic_mountain_heading(tmp_path):
    origin = (46.0, 7.0)
    session = _TileSession(_mountain_tile(origin, target_bearing=120.0))
    grid = skyline.fetch_dem_mosaic(*origin, radius_km=8, zoom=11, cache_dir=tmp_path, session=session)
    horizon = skyline.raycast_horizon(grid, *origin, observer_height_m=2, n_az=360, max_dist_km=8)
    assert horizon.shape == (360,)
    peak = int(np.argmax(horizon))
    assert abs((peak - 120 + 180) % 360 - 180) <= 2
    assert horizon[peak] > 8.0
    assert np.median(horizon) < 0.5


def test_raycast_curvature_and_refraction_raise_flat_horizon(tmp_path):
    session = _TileSession(lambda *_: _constant(100.0))
    grid = skyline.fetch_dem_mosaic(0.0, 30.0, radius_km=8, zoom=11, cache_dir=tmp_path, session=session)
    dry = skyline.raycast_horizon(grid, 0.0, 30.0, n_az=16, max_dist_km=8, refraction_k=0.0)
    refracted = skyline.raycast_horizon(grid, 0.0, 30.0, n_az=16, max_dist_km=8, refraction_k=0.13)
    assert np.all(dry < 0) and np.all(refracted < 0)
    assert np.mean(refracted) > np.mean(dry)
    with pytest.raises(skyline.SkylineError):
        skyline.raycast_horizon(grid, 60.0, 30.0, n_az=8, max_dist_km=1)


def test_extract_photo_ridge_follows_synthetic_skyline(tmp_path):
    width, height = 360, 260
    expected = 75 + 38 * np.sin(np.linspace(0, 4 * np.pi, width))
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, :] = (95, 155, 235)
    for x in range(width):
        arr[int(expected[x]) :, x] = (72, 84, 65)
    path = tmp_path / "ridge.png"
    Image.fromarray(arr).save(path)
    ridge = skyline.extract_photo_ridge(str(path), n_samples=120)
    want = np.interp(np.linspace(0, width - 1, 120), np.arange(width), 1 - expected / (height - 1))
    assert ridge.shape == (120,)
    assert ridge.min() >= 0 and ridge.max() <= 1
    assert np.corrcoef(ridge, want)[0, 1] > 0.97


def test_extract_photo_ridge_handles_all_sky_and_errors(tmp_path):
    path = tmp_path / "sky.png"
    Image.fromarray(np.full((120, 160, 3), (100, 160, 240), dtype=np.uint8)).save(path)
    ridge = skyline.extract_photo_ridge(str(path), n_samples=20)
    assert ridge.shape == (20,) and np.all(np.isfinite(ridge))
    with pytest.raises(ValueError):
        skyline.extract_photo_ridge(str(tmp_path / "missing.png"))
    with pytest.raises(ValueError):
        skyline.extract_photo_ridge(str(path), n_samples=1)


def _synthetic_horizon():
    az = np.arange(360.0)
    horizon = np.full(360, 2.0)
    for centre, width, height in ((35, 12, 4), (105, 18, 7), (180, 8, 3), (255, 22, 6), (320, 10, 5)):
        horizon += height * np.exp(-0.5 * ((az - centre) / width) ** 2)
    return horizon


def _ridge_window(horizon, heading, fov, samples=120):
    bearings = heading + np.linspace(-fov / 2, fov / 2, samples)
    return np.interp(bearings % 360, np.arange(360), horizon, period=360)


def test_match_skyline_recovers_exact_heading_and_fov():
    horizon = _synthetic_horizon()
    photo = _ridge_window(horizon, 137.0, 60.0)
    photo = (photo - photo.mean()) * 0.01 + 0.0005 * np.sin(np.arange(photo.size))
    result = skyline.match_skyline(photo, horizon)
    assert result["best_heading_deg"] == pytest.approx(137, abs=2)
    assert result["best_fov_deg"] == 60
    assert result["corr"] > 0.95
    assert result["rms_deg"] < 5
    assert result["score"] > 0.85


def test_match_skyline_detects_narrow_fov_and_penalises_wrong_shape():
    horizon = _synthetic_horizon()
    photo = _ridge_window(horizon, 250.0, 45.0)
    result = skyline.match_skyline(photo, horizon, fov_candidates=(45.0, 60.0, 75.0))
    assert result["best_heading_deg"] == pytest.approx(250, abs=2)
    assert result["best_fov_deg"] == 45
    wrong = skyline.match_skyline(photo[::-1], horizon)
    assert wrong["score"] < result["score"]
    assert wrong["corr"] < result["corr"]


def test_match_skyline_validation():
    horizon = _synthetic_horizon()
    with pytest.raises(ValueError):
        skyline.match_skyline(np.array([1.0, 2.0]), horizon)
    with pytest.raises(ValueError):
        skyline.match_skyline(np.array([1.0, np.nan, 2.0]), horizon)
    with pytest.raises(ValueError):
        skyline.match_skyline(np.arange(120.0), horizon, fov_candidates=(0.0,))
