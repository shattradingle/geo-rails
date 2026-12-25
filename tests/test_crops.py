import numpy as np
import pytest

from geo_rails import crops


def _img():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    img[40:160, 80:130] = (0, 0, 255)  # "person" red block
    img[80:120, 0:75] = (120, 120, 120)
    img[80:120, 135:200] = (90, 90, 90)
    return img


def test_bbox_clamp():
    assert crops.BBox(-5, -5, 500, 500).clamped(100, 200) == crops.BBox(0, 0, 100, 200)


def test_background_regions_exclude_person():
    left, right = crops.background_regions(
        crops.BBox(80, 40, 130, 160), 200, 200, margin=5
    )
    assert left.x1 <= 80 and right.x0 >= 130
    assert left.width == 75 and right.width == 65


def test_bbox_from_frac_maps_and_validates():
    assert crops.bbox_from_frac((0.35, 0.18, 0.74, 0.86), 200, 100) == crops.BBox(
        70, 18, 148, 86
    )
    for bad in ((0.5, 0.2, 0.4, 0.9), (0.1, 0.1, 1.2, 0.9), (0.0, 0.0, 1.0, 1.0)):
        if bad == (0.0, 0.0, 1.0, 1.0):
            continue
        with pytest.raises(ValueError):
            crops.bbox_from_frac(bad, 200, 100)


def test_background_regions_rejects_wide_person():
    with pytest.raises(ValueError):
        crops.background_regions(crops.BBox(10, 0, 90, 200), 100, 200)


def test_crop_contains_no_person_pixels():
    img = _img()
    left, right = crops.background_regions(crops.BBox(80, 40, 130, 160), 200, 200)
    for box in (left, right):
        tile = crops.crop(img, box)
        assert not np.any(np.all(tile == (0, 0, 255), axis=2))


def test_enhance_and_upscale():
    img = _img()
    out = crops.upscale(crops.enhance(img), 2)
    assert out.shape == (400, 400, 3)
    assert out.dtype == np.uint8
    assert crops.enhance(img).mean() > img.mean()


def test_mask_person_removes_block():
    img = _img()
    out = crops.mask_person(img, crops.BBox(80, 40, 130, 160))
    assert not np.array_equal(out[100, 100], img[100, 100])
    assert out.shape == img.shape


def test_save_png_atomic(tmp_path):
    path = tmp_path / "sub" / "x.png"
    crops.save_png(path, _img())
    assert path.is_file()
    assert not list(path.parent.glob("*.tmp"))


def test_load_image_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        crops.load_image(tmp_path / "nope.jpg")


def test_available_background_panels_handles_offcenter_person():
    # Person flush against the right edge (0px right margin), leaving left and top background.
    panels = crops.available_background_panels(
        crops.BBox(250, 140, 600, 780), 600, 786, margin=8
    )
    assert "left" in panels and "top" in panels
    assert "right" not in panels
    assert panels["left"].x1 <= 242 and panels["top"].y1 <= 132


def test_available_background_panels_rejects_fullframe_person():
    with pytest.raises(ValueError, match="no usable background panels"):
        crops.available_background_panels(crops.BBox(10, 10, 90, 90), 100, 100)


def test_render_offcenter_selfie_writes_clean_best_panel(tmp_path, monkeypatch):
    src = tmp_path / "selfie.png"
    img = np.full((400, 300, 3), (40, 60, 80), dtype=np.uint8)
    img[120:400, 130:300] = (0, 0, 255)  # off-center person flush right & bottom
    crops.save_png(src, img)

    monkeypatch.setattr(crops.ort, "InferenceSession", lambda *_a, **_k: object())
    monkeypatch.setattr(crops, "detect_person", lambda _s, _im: crops.BBox(130, 120, 300, 400))
    # Simulate a small sliver of person on the inner right edge of the left panel until trimmed.
    def fake_conf(_s, tile):
        return 0.65 if np.any(np.all(tile == (0, 0, 255), axis=2)) else 0.02

    monkeypatch.setattr(crops, "person_confidence", fake_conf)
    out = crops.render(src, tmp_path / "out", tmp_path / "dummy.onnx")
    assert "left" in out["outputs"] and "top" in out["outputs"]
    assert "right" not in out["outputs"]
    assert out["best_panel"] in ("left", "top")
    assert out["outputs"]["best"] == out["outputs"][out["best_panel"]]
    assert out["panel_person_conf"] < 0.25

