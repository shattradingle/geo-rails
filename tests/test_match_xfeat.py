import json

import cv2
import numpy as np
import pytest

from geo_rails import match_xfeat


def scene(path, w=640, h=480, seed=3):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    for _i in range(60):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        colour = tuple(int(v) for v in rng.integers(20, 240, 3))
        cv2.rectangle(img, (x, y), (x + 40, y + 24), colour, -1)
    for i in range(12):
        cv2.line(img, (30 + i * 45, 20), (20 + i * 50, h - 30),
                 (240 - i * 8, 200, 40 + i * 10), 3)
    cv2.putText(img, "STREET 42", (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 0, 0), 6)
    cv2.circle(img, (w // 2, h // 2), 90, (250, 250, 250), 8)
    cv2.imwrite(str(path), img)
    return img


def warped(path, source, angle=6.0, scale=0.82):
    h, w = source.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    moved = cv2.warpAffine(source, matrix, (w, h), borderValue=(90, 90, 90))
    cv2.imwrite(str(path), cv2.convertScaleAbs(moved, alpha=1.12, beta=8))


def blank(path):
    cv2.imwrite(str(path), np.full((480, 640, 3), 128, dtype=np.uint8))
    return path


def test_akaze_warped_crop_outscores_noise(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    source = scene(target)
    good = tmp_path / "good.png"
    warped(good, source)
    noise = tmp_path / "noise.png"
    rng = np.random.default_rng(99)
    cv2.imwrite(str(noise), rng.integers(0, 256, (480, 640, 3), dtype=np.uint8))
    blank(tmp_path / "blank.png")

    def offline(*_a, **_kw):
        raise match_xfeat.ScreenError("xfeat weights not cached")

    monkeypatch.setattr(match_xfeat, "ensure_assets", offline)
    hits = match_xfeat.screen_candidates_xfeat(
        target, [blank(tmp_path / "blank.png"), noise, good], top_k=3
    )
    assert hits[0].path == str(good)
    assert hits[0].backend in {"akaze", "orb"}
    assert hits[0].inliers > hits[1].inliers
    assert hits[0].score > hits[1].score
    assert hits[0].matches >= hits[0].inliers


def test_xfeat_ranking_when_worker_returns_pairs(tmp_path, monkeypatch):
    import sys

    target = tmp_path / "t.png"
    scene(target)
    good = tmp_path / "g.png"
    scene(good)
    bad = tmp_path / "b.png"
    scene(bad, seed=50)
    rng = np.random.default_rng(5)
    base = rng.uniform(10, 500, size=(40, 2))
    rows = np.hstack([base, base + np.array([5.0, 3.0])]).tolist()
    monkeypatch.setattr(match_xfeat, "ensure_assets", lambda *_a, **_k: tmp_path)
    monkeypatch.setattr(
        match_xfeat, "_run_xfeat",
        lambda *a: {str(good): np.asarray(rows), str(bad): np.empty((0, 4))},
    )
    hits = match_xfeat.screen_candidates_xfeat(
        target, [bad, good], top_k=2, python_exe=sys.executable,
    )
    assert hits[0].path == str(good) and hits[0].backend == "xfeat"
    assert hits[0].inliers >= 8
    assert hits[0].to_tuple()[0] == str(good)


def test_fallback_disabled_raises(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    scene(target)
    monkeypatch.setattr(
        match_xfeat, "ensure_assets",
        lambda *_a, **_k: (_ for _ in ()).throw(match_xfeat.ScreenError("offline")),
    )
    with pytest.raises(match_xfeat.ScreenError):
        match_xfeat.screen_candidates_xfeat(target, [target], allow_fallback=False)


def test_missing_and_bad_inputs(tmp_path, monkeypatch):
    target = tmp_path / "t.png"
    scene(target)
    with pytest.raises(FileNotFoundError):
        match_xfeat.screen_candidates_xfeat(tmp_path / "nope.png", [target])
    with pytest.raises(ValueError):
        match_xfeat.screen_candidates_xfeat(target, [])
    with pytest.raises(ValueError):
        match_xfeat.screen_candidates_xfeat(target, [target], top_k=0)
    # A missing candidate is retained last with a typed error instead of aborting.
    monkeypatch.setattr(match_xfeat, "ensure_assets", lambda *_a, **_k: tmp_path)
    monkeypatch.setattr(match_xfeat, "_run_xfeat", lambda *a: {str(target): []})
    hits = match_xfeat.screen_candidates_xfeat(target, [tmp_path / "gone.png", target])
    assert hits[-1].error and "cannot decode" in hits[-1].error


@pytest.mark.parametrize("payload", [
    "",
    "{bad",
    json.dumps([]),
    json.dumps({}),
    json.dumps({"pairs": []}),
    json.dumps({"pairs": {"a.png": [[1, 2, 3]]}}),
    json.dumps({"pairs": {"a.png": [["x", 2, 3, 4]]}}),
    json.dumps({"pairs": {"a.png": [[1, 2, 3, float("nan")]]}}),
])
def test_parse_pairs_rejects_malformed(payload):
    with pytest.raises((match_xfeat.ScreenError, ValueError)):
        match_xfeat.parse_pairs(payload, ["a.png"])


def test_parse_pairs_accepts_empty_and_valid():
    got = match_xfeat.parse_pairs(json.dumps({"pairs": {"a.png": []}}), ["a.png"])
    assert got["a.png"].shape == (0, 4)
    got = match_xfeat.parse_pairs(
        json.dumps({"pairs": {"a.png": [[1, 2, 3, 4]]}}), ["a.png"]
    )
    assert got["a.png"].shape == (1, 4)


def test_ensure_assets_uses_env_and_atomic_fetch(tmp_path, monkeypatch):
    monkeypatch.setenv("GEO_RAILS_XFEAT_DIR", str(tmp_path))
    assert match_xfeat.cache_dir() == tmp_path
    calls = []

    def fetch(name, url, dest, root, timeout):
        calls.append(name)
        dest.write_bytes(b"x")

    monkeypatch.setattr(match_xfeat, "_fetch", fetch)
    assert match_xfeat.ensure_assets(timeout=4) == tmp_path
    assert set(calls) == set(match_xfeat.XFEAT_FILES)
