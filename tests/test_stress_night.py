"""Hard-case regression: no text, night frames, and rural horizon evidence.

The fixtures are synthetic on purpose: they pin the algorithms without a model
download, so a CI run can still prove night handling and sub-regional parsing.
"""

import json

import cv2
import numpy as np
import pytest
from PIL import Image

from geo_rails import cues_auto, meta, skyline

WIDTH, HEIGHT = 360, 260


def _night_ridge(path):
    expected = 90 + 50 * np.sin(np.linspace(0, 4 * np.pi, WIDTH))
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:, :] = (8, 14, 26)
    for x in range(WIDTH):
        frame[int(expected[x]) :, x] = (3, 4, 3)
    Image.fromarray(frame).save(path)
    return 1 - expected / (HEIGHT - 1)


def test_night_photo_ridge_follows_horizon(tmp_path):
    image = tmp_path / "night.png"
    wanted = _night_ridge(image)
    ridge = skyline.extract_photo_ridge(str(image))
    sampled = np.interp(np.linspace(0, WIDTH - 1, ridge.size), np.arange(WIDTH), wanted)
    assert np.corrcoef(ridge, sampled)[0, 1] > 0.98
    assert ridge.min() >= 0 and ridge.max() <= 1


def test_night_ridge_recovers_rural_heading(tmp_path):
    azimuth = np.arange(360.0)
    horizon = np.full(360, 1.0)
    for centre, width, height in ((40, 14, 5), (150, 20, 8), (260, 10, 4)):
        horizon += height * np.exp(-0.5 * ((azimuth - centre) / width) ** 2)
    image = tmp_path / "night-hills.png"
    # Warp the synthetic ridge so its peak sits at 150 degrees, 60 degree FOV.
    bearings = 150 + np.linspace(-30, 30, WIDTH)
    photo = np.interp(bearings % 360, azimuth, horizon, period=360)
    frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    frame[:, :] = (8, 14, 26)
    rows = (1 - (photo - photo.min()) / np.ptp(photo)) * (HEIGHT * 0.55) + HEIGHT * 0.18
    for x, row in enumerate(rows.astype(int)):
        frame[row:, x] = (3, 4, 3)
    Image.fromarray(frame).save(image)
    ridge = skyline.extract_photo_ridge(str(image))
    fit = skyline.match_skyline(ridge, horizon)
    assert fit["best_heading_deg"] == pytest.approx(150, abs=6)
    assert fit["corr"] > 0.7


def test_night_cues_read_all_three_probes(tmp_path):
    image = tmp_path / "dark.png"
    frame = np.full((120, 160, 3), (18, 20, 24), dtype=np.uint8)
    frame[60:, :, :] = (6, 8, 9)
    assert cv2.imwrite(str(image), frame)

    seen = []

    def scorer(path, prompts):
        seen.append(path.name)
        # Road-positive scene probe: a night street still has a road in it.
        return [
            0.9 if "public road or street" in p
            else 0.9 if "on the left side" in p
            else 0.05
            for p in prompts
        ]

    result = cues_auto.extract_visual_cues(image, scorer=scorer)
    assert sorted(seen) == ["full.png", "mid.png", "road.png"]
    assert [cue.value for cue in result.hard_cues] == ["left"]
    assert result.hard_cues[0].trait == "driving_side"


def test_medium_night_cues_reweight_but_never_eliminate():
    cue = {"trait": "plates", "value": "yellow_rear", "weight": 1.5}
    result = cues_auto.apply_soft_cues(
        {"United Kingdom": 1.0, "Netherlands": 1.0}, soft_cues=[cue]
    )
    assert result.eliminated == ()
    assert result.ranked[0] == "Netherlands"


def test_subregional_borough_signatures_are_typed():
    book = meta.load_meta()
    assert set(book.subregions) == {"City of London", "Camden", "Westminster", "Hackney", "Islington"}
    camden = book.subregions["Camden"]
    assert camden.country == "United Kingdom" and camden.parent == "London"
    assert "green refuse bins" in camden.signatures
    assert book.london["driving_side"] == ("left",)


def test_subregional_meta_rejects_malformed_blocks(tmp_path):
    raw = json.loads(meta.DATA_PATH.read_text(encoding="utf-8"))
    for bad in ([], {}, {"Camden": ""}, {"Camden": 3}):
        raw["london"]["borough_signatures"] = bad
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        with pytest.raises(meta.MetaError):
            meta.load_meta(path)
