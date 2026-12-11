"""Reverse query prep: quarter turns, pre-RIS upscaling and the mask fallback."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from geo_rails import _crop_prep, _match_mask


def _image(path: Path, size: tuple[int, int]) -> Path:
    Image.new("RGB", size, (90, 120, 60)).save(path)
    return path


@pytest.mark.parametrize(
    ("angle", "expected"), [(0, (40, 20)), (90, (20, 40)), (180, (40, 20)), (270, (20, 40))]
)
def test_rotate_pil_swaps_only_for_quarter_turns(
    tmp_path: Path, angle: int, expected: tuple[int, int]
) -> None:
    with Image.open(_image(tmp_path / "flat.png", (40, 20))) as opened:
        rotated = _crop_prep.rotate_pil(opened, angle)
    assert rotated.size == expected


def test_rotate_pil_keeps_every_pixel(tmp_path: Path) -> None:
    source = Image.new("RGB", (40, 20), (10, 20, 30))
    rotated = _crop_prep.rotate_pil(source, 90)
    assert rotated.size == (20, 40)
    assert rotated.getpixel((0, 0)) == (10, 20, 30)


@pytest.mark.parametrize("bad", [45, -90, 360, 91, 90.0, True, "90", None])
def test_rotate_pil_rejects_non_quarter_turns(tmp_path: Path, bad: object) -> None:
    with Image.open(_image(tmp_path / "flat.png", (40, 20))) as opened:
        with pytest.raises(ValueError):
            _crop_prep.rotate_pil(opened, bad)  # type: ignore[arg-type]


def test_prepare_reverse_image_upscales_a_tiny_crop(tmp_path: Path) -> None:
    source = _image(tmp_path / "tiny.jpg", (64, 48))
    prepared = _crop_prep.prepare_reverse_image(source, tmp_path / "reverse_prep")
    assert prepared.is_file()
    with Image.open(prepared) as opened:
        assert min(opened.size) >= 220
        assert opened.size[0] / opened.size[1] == pytest.approx(64 / 48, rel=0.02)


def test_prepare_reverse_image_leaves_a_large_image_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_match_mask, "prepare_match_query", lambda path, *_a, **_k: path)
    source = _image(tmp_path / "big.jpg", (640, 480))
    prepared = _crop_prep.prepare_reverse_image(source, tmp_path / "reverse_prep")
    assert prepared == source  # nothing detected, nothing resized: no copy made


def test_prepare_reverse_image_falls_back_when_yolo_weights_are_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_match_mask, "YOLO_ONNX", tmp_path / "missing-yolo11n.onnx")
    source = _image(tmp_path / "tiny.jpg", (64, 64))
    prepared = _crop_prep.prepare_reverse_image(source, tmp_path / "reverse_prep")
    assert prepared.is_file()
    with Image.open(prepared) as opened:
        assert min(opened.size) >= 220


def test_prepare_reverse_image_falls_back_when_masking_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_args: object, **_kwargs: object) -> Path:
        raise ImportError("cv2 missing in this venv")

    monkeypatch.setattr(_match_mask, "prepare_match_query", boom)
    source = _image(tmp_path / "tiny.jpg", (64, 64))
    prepared = _crop_prep.prepare_reverse_image(source, tmp_path / "reverse_prep")
    with Image.open(prepared) as opened:
        assert min(opened.size) >= 220


def test_prepare_reverse_image_uses_the_masked_file_when_one_is_produced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    masked = tmp_path / "reverse_prep" / "masked_query.png"

    def fake_mask(_path: Path, out_dir: Path, auto_mask: bool = True) -> Path:
        assert auto_mask is True
        out_dir.mkdir(parents=True, exist_ok=True)
        return _image(masked, (240, 240))

    monkeypatch.setattr(_match_mask, "prepare_match_query", fake_mask)
    source = _image(tmp_path / "tiny.jpg", (64, 64))
    prepared = _crop_prep.prepare_reverse_image(source, tmp_path / "reverse_prep")
    assert prepared == masked


def test_prepare_reverse_image_rejects_bad_boundaries(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        _crop_prep.prepare_reverse_image(tmp_path / "ghost.jpg", tmp_path / "out")
    source = _image(tmp_path / "tiny.jpg", (64, 64))
    for bad in (0, -10, 2.5, True):
        with pytest.raises(ValueError):
            _crop_prep.prepare_reverse_image(source, tmp_path / "out", min_side=bad)


def test_prepare_reverse_image_is_atomic_on_a_write_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _image(tmp_path / "tiny.jpg", (64, 64))
    out = tmp_path / "reverse_prep"

    def broken_save(self: Image.Image, *_args: object, **_kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", broken_save)
    with pytest.raises(OSError):
        _crop_prep.prepare_reverse_image(source, out)
    assert out.is_dir()
    assert list(out.iterdir()) == []  # no half-written temp file left behind
