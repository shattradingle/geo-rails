"""TDD tests for geo_rails.rectify (vanishing-point vertical facade rectification)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from geo_rails import rectify


def _facade_grid(w: int = 480, h: int = 480) -> np.ndarray:
    img = np.full((h, w, 3), (155, 95, 75), dtype=np.uint8)
    for x in range(40, w - 20, 60):
        cv2.rectangle(img, (x, 20), (x + 28, h - 20), (35, 35, 40), -1)
        cv2.rectangle(img, (x, 20), (x + 28, h - 20), (225, 220, 210), 2)
    for y in range(40, h - 20, 80):
        cv2.line(img, (10, y), (w - 10, y), (220, 215, 205), 3)
    return img


def _tilt_upward(img: np.ndarray, pinch: float = 0.22) -> np.ndarray:
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[w * pinch, 0], [w * (1 - pinch), 0], [w, h], [0, h]])
    mat = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, mat, (w, h), borderValue=(20, 20, 25))


def test_rectify_facade_straightens_upward_tilted_verticals(tmp_path: Path) -> None:
    tilted = _tilt_upward(_facade_grid(), pinch=0.20)
    src = tmp_path / "tilted.jpg"
    dst = tmp_path / "rectified.jpg"
    cv2.imwrite(str(src), tilted)

    before_dev = rectify.vertical_deviation_deg(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY))
    res = rectify.rectify_facade(src, dst)
    assert res["rectified"] is True
    assert dst.is_file()
    assert res["tilt_deg"] >= 4.0
    after_gray = cv2.imread(str(dst), cv2.IMREAD_GRAYSCALE)
    after_dev = rectify.vertical_deviation_deg(after_gray)
    assert after_dev < before_dev * 0.55


def test_rectify_facade_skips_already_straight_and_blank_images(tmp_path: Path) -> None:
    straight = tmp_path / "straight.jpg"
    cv2.imwrite(str(straight), _facade_grid())
    res_s = rectify.rectify_facade(straight, tmp_path / "out_s.jpg")
    assert res_s["rectified"] is False

    blank = tmp_path / "blank.jpg"
    cv2.imwrite(str(blank), np.full((300, 300, 3), 128, dtype=np.uint8))
    res_b = rectify.rectify_facade(blank, tmp_path / "out_b.jpg")
    assert res_b["rectified"] is False


def test_rectify_facade_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        rectify.rectify_facade(tmp_path / "nope.jpg", tmp_path / "out.jpg")
