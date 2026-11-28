from pathlib import Path

import cv2
import numpy as np
import pytest

from geo_rails import sat_scan, satellite


def gradient(seed=0):
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:, :, 0] = np.arange(256, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.arange(256, dtype=np.uint8)[:, None]
    img[:, :, 2] = (seed * 37) % 255
    return img


def encode(img):
    ok, data = cv2.imencode(".png", img)
    assert ok
    return data.tobytes()


def google_fetch(fail=None):
    calls = []

    def fetch(url, _timeout):
        calls.append(url)
        fields = dict(part.split("=", 1) for part in url.split("&") if "=" in part)
        x, y, z = int(fields["x"]), int(fields["y"]), int(fields["z"])
        if fail is not None and fail(x, y, z):
            raise satellite.SatelliteError("tile 404")
        return encode(gradient(x + y + z))

    return fetch, calls


def fixed_scorer(_path, prompts):
    return [0.8] + [0.05] * (len(prompts) - 1)


def test_bbox_parse_and_rejects_malformed():
    box = sat_scan.BBox.parse([51.4, -0.2, 51.5, -0.1])
    assert (box.min_lat, box.max_lon) == (51.4, -0.1)
    with pytest.raises(ValueError):
        sat_scan.BBox.parse([51.4, -0.2, 51.5])
    with pytest.raises(ValueError):
        sat_scan.BBox.parse([51.5, -0.2, 51.4, -0.1])
    with pytest.raises(ValueError):
        sat_scan.BBox.parse([51.4, -0.2, 51.5, float("nan")])


def test_cell_specs_cover_bbox_with_overlap_and_cap():
    box = sat_scan.BBox.parse([51.500, -0.120, 51.502, -0.118])
    specs = sat_scan.cell_specs(box, 17, cell_px=256, overlap=0.15, max_cells=50)
    assert len(specs) > 1
    assert all(box.min_lat <= s.lat <= box.max_lat for s in specs)
    assert all(box.min_lon <= s.lon <= box.max_lon for s in specs)
    assert specs[0].bounds.min_lat < specs[0].lat < specs[0].bounds.max_lat
    with pytest.raises(ValueError, match="max_cells"):
        sat_scan.cell_specs(box, 17, max_cells=1)
    with pytest.raises(ValueError):
        sat_scan.cell_specs(box, 17, overlap=1.0)


def test_scan_ranks_cells_and_reuses_tile_cache(tmp_path):
    fetch, calls = google_fetch()
    kwargs = dict(
        zoom=17,
        provider="google",
        query="pier",
        top_k=2,
        max_cells=20,
        cache_dir=tmp_path,
        fetcher=fetch,
        scorer=fixed_scorer,
    )
    first = sat_scan.scan_bbox([51.500, -0.121, 51.501, -0.120], **kwargs)
    assert first
    top = first[0]
    assert top.score == pytest.approx(0.8)
    assert top.margin == pytest.approx(0.75)
    assert top.z == 17 and top.bbox[0] < top.lat < top.bbox[2]
    assert Path(top.tile_path).is_file()
    assert top.to_dict()["tile_path"] == top.tile_path
    fetched = len(calls)
    sat_scan.scan_bbox([51.500, -0.121, 51.501, -0.120], **kwargs)
    assert len(calls) == fetched  # every tile came from the disk cache


def test_scan_survives_partial_tile_failure(tmp_path):
    fetch, _calls = google_fetch(fail=lambda x, y, _z: (x + y) % 3 == 0)
    result = sat_scan.scan_bbox(
        [51.500, -0.121, 51.501, -0.120],
        query="solar farm",
        cache_dir=tmp_path,
        fetcher=fetch,
        scorer=fixed_scorer,
        max_cells=20,
    )
    assert result
    assert all(0.0 <= cell.score <= 1.0 for cell in result)


def test_scan_all_tiles_fail_raises(tmp_path):
    fetch, _calls = google_fetch(fail=lambda _x, _y, _z: True)
    with pytest.raises(sat_scan.ScanError, match="every cell"):
        sat_scan.scan_bbox(
            [51.500, -0.121, 51.501, -0.120],
            query="pier",
            cache_dir=tmp_path,
            fetcher=fetch,
            scorer=fixed_scorer,
        )


def test_scan_blank_tiles_are_not_ranked(tmp_path):
    def blank(url, _timeout):
        return encode(np.full((256, 256, 3), 128, dtype=np.uint8))

    result = sat_scan.scan_bbox(
        [51.500, -0.121, 51.501, -0.120],
        query="pier",
        cache_dir=tmp_path,
        fetcher=blank,
        scorer=fixed_scorer,
    )
    assert result == ()


def test_scan_rejects_bad_input_and_bad_scorer(tmp_path):
    fetch, _calls = google_fetch()
    with pytest.raises(ValueError):
        sat_scan.scan_bbox(
            [51.500, -0.121, 51.501, -0.120],
            cache_dir=tmp_path,
            fetcher=fetch,
        )
    with pytest.raises(ValueError):
        sat_scan.scan_bbox(
            [51.500, -0.121, 51.501, -0.120],
            query="pier",
            top_k=0,
            cache_dir=tmp_path,
            fetcher=fetch,
        )
    with pytest.raises(sat_scan.ScanError, match="scorer"):
        sat_scan.scan_bbox(
            [51.500, -0.121, 51.501, -0.120],
            query="pier",
            cache_dir=tmp_path,
            fetcher=fetch,
            scorer=lambda _p, _prompts: [0.9],
        )
