import json

import cv2
import numpy as np
import pytest

from geo_rails import match


def scene(path, w=400, h=300):
    img = np.full((h, w, 3), 90, dtype=np.uint8)
    rng = np.random.default_rng(7)
    for _i in range(40):
        x = int(rng.integers(0, w))
        y = int(rng.integers(0, h))
        colour = tuple(int(v) for v in rng.integers(30, 240, 3))
        cv2.rectangle(img, (x, y), (x + 20, y + 12), colour, -1)
    cv2.line(img, (10, 250), (380, 60), (240, 240, 240), 3)
    cv2.putText(img, "TEST", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)
    cv2.imwrite(str(path), img)
    return img


def blank(path, w=400, h=300):
    cv2.imwrite(str(path), np.full((h, w, 3), 128, dtype=np.uint8))


def fake_embed(vectors):
    def run(paths, **_kw):
        return {
            str(p): np.asarray(vectors[str(p)], dtype=float) for p in paths
        }, "dinov2"

    return run


def test_geometric_score_matches_same_scene(tmp_path):
    target = tmp_path / "a.png"
    scene(target)
    near = tmp_path / "b.png"
    cv2.imwrite(str(near), cv2.convertScaleAbs(cv2.imread(str(target)), alpha=1.06))
    inliers, good = match.geometric_score(target, near)
    assert inliers > 8 and good >= inliers


def test_geometric_score_blank_has_no_keypoints(tmp_path):
    target = tmp_path / "a.png"
    scene(target)
    empty = tmp_path / "blank.png"
    blank(empty)
    assert match.geometric_score(target, empty) == (0, 0)


def test_geometric_score_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        match.geometric_score(tmp_path / "missing.png", tmp_path / "x.png")


def test_rank_candidates_puts_true_pin_first(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    scene(target)
    good = tmp_path / "pin1.png"
    scene(good)
    bad = tmp_path / "pin2.png"
    blank(bad)
    monkeypatch.setattr(
        match,
        "embed_images",
        fake_embed({str(target): [1, 0], str(good): [0.98, 0.1], str(bad): [0, 1]}),
    )
    ranking = match.rank_candidates(target, [bad, good])
    assert ranking[0]["path"] == str(good)
    assert ranking[0]["inliers"] > 0
    assert ranking[0]["dinov2_sim"] > ranking[1]["dinov2_sim"]
    assert {"path", "dinov2_sim", "inliers", "combined_score"} <= set(ranking[0])


def test_rank_candidates_keeps_undecodable_last(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    scene(target)
    good = tmp_path / "good.png"
    scene(good)
    missing = tmp_path / "gone.png"
    monkeypatch.setattr(
        match,
        "embed_images",
        fake_embed({str(target): [1, 0], str(good): [1, 0]}),
    )
    ranking = match.rank_candidates(target, [good, missing])
    assert ranking[0]["path"] == str(good)
    assert ranking[-1]["path"] == str(missing)
    assert ranking[-1]["error"] and "cannot decode" in ranking[-1]["error"]


def test_rank_candidates_rejects_bad_input(tmp_path):
    with pytest.raises(FileNotFoundError):
        match.rank_candidates(tmp_path / "nope.png", [tmp_path / "x.png"])
    target = tmp_path / "t.png"
    scene(target)
    with pytest.raises(ValueError):
        match.rank_candidates(target, [])
    with pytest.raises(match.MatchError):
        match.rank_candidates(target, [tmp_path / "missing.png"])


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        json.dumps({"vectors": {}}),
        json.dumps({"model": "x", "vectors": {"a": []}}),
        json.dumps({"model": "x", "vectors": {"a": ["1"]}}),
        json.dumps({"model": "x", "vectors": {"a": [1], "b": [1, 2]}}),
        json.dumps({"model": "x", "vectors": {"a": [float("nan")]}}),
        json.dumps({"model": "x", "vectors": {"a": [0, 0]}}),
        json.dumps({"vectors": {"a": [1, 0]}}),
    ],
)
def test_parse_vectors_rejects_malformed(payload):
    with pytest.raises(match.MatchError):
        match._parse_vectors(payload)


def test_parse_vectors_normalises():
    vectors, model = match._parse_vectors(
        json.dumps({"model": "m", "vectors": {"a": [3, 4]}})
    )
    assert model == "m"
    assert np.linalg.norm(vectors["a"]) == pytest.approx(1.0)


def test_embed_images_falls_back_to_streetclip(tmp_path, monkeypatch):
    calls = []

    def worker(paths, model, *, offline, timeout, python_exe):
        calls.append((model, offline))
        if model == "dinov2":
            raise match.MatchError("offline")
        return {str(p): np.array([1.0, 0.0]) for p in paths}, "streetclip"

    monkeypatch.setattr(match, "_run_worker", worker)
    vectors, model = match.embed_images([tmp_path / "a.png"], allow_fallback=True)
    assert model == "streetclip"
    assert calls == [("dinov2", False), ("streetclip", True)]


def test_embed_images_reports_both_failures(tmp_path, monkeypatch):
    def worker(*_a, **_kw):
        raise match.MatchError("nope")

    monkeypatch.setattr(match, "_run_worker", worker)
    with pytest.raises(match.MatchError) as err:
        match.embed_images([tmp_path / "a.png"])
    assert "dinov2 failed" in str(err.value) and "streetclip fallback failed" in str(
        err.value
    )


def test_make_query_crop_is_smaller_and_bright(tmp_path):
    src = tmp_path / "src.png"
    img = scene(src)
    dest = match.make_query_crop(src, tmp_path / "crop.jpg", gain=1.2)
    crop = cv2.imread(dest)
    assert crop.shape[0] < img.shape[0] and crop.shape[1] < img.shape[1]
    assert crop.mean() > img.mean()


def test_make_query_crop_rejects_bad_box(tmp_path):
    src = tmp_path / "src.png"
    scene(src)
    with pytest.raises(ValueError):
        match.make_query_crop(src, tmp_path / "x.jpg", box=(0.8, 0.1, 0.2, 0.9))

def test_log_inlier_saturation_separates_450_from_40():
    assert match.inlier_score(40) < 0.75
    assert match.inlier_score(450) == 1.0
    assert match.inlier_score(450) - match.inlier_score(40) > 0.3


def test_classify_match_decision_abstains_on_low_inliers_and_flat_margin():
    weak = match.classify_match_decision([
        {"inliers": 10, "dinov2_sim": 0.42, "combined_score": 0.5},
        {"inliers": 9, "dinov2_sim": 0.41, "combined_score": 0.49},
    ])
    assert weak["decision"] == "ABSTAIN" and weak["tier"] == "ABSTAIN"
    flat = match.classify_match_decision([
        {"inliers": 30, "dinov2_sim": 0.70, "combined_score": 0.60},
        {"inliers": 29, "dinov2_sim": 0.69, "combined_score": 0.59},
    ])
    assert flat["decision"] == "ABSTAIN" and flat["tier"] == "ABSTAIN"
    strong = match.classify_match_decision([
        {"inliers": 150, "dinov2_sim": 0.82, "combined_score": 0.95},
        {"inliers": 40, "dinov2_sim": 0.60, "combined_score": 0.70},
    ])
    assert strong["decision"] == "CONFIRMED" and strong["tier"] == "CONFIRMED"


def test_rank_candidates_annotates_top1_decision(tmp_path, monkeypatch):
    target = tmp_path / "target.png"
    scene(target)
    good = tmp_path / "pin1.png"
    scene(good)
    monkeypatch.setattr(match, "embed_images", fake_embed({str(target): [1, 0], str(good): [1, 0]}))
    ranking = match.rank_candidates(target, [good])
    assert {"decision", "tier", "margin"} <= set(ranking[0])



def test_one_query_extraction_per_opencv_batch(tmp_path, monkeypatch):
    path = tmp_path / "view.png"
    scene(path)
    gray = match._gray(path)
    calls = []
    real = match._keypoints

    def detect(image, detector):
        calls.append(image is gray)
        return real(image, detector)

    monkeypatch.setattr(match, "_keypoints", detect)
    scores = match._geometry_scores(path, gray, {"a": gray.copy(), "b": gray.copy()},
                                    match._detector(), "opencv", 1, None)
    assert scores["a"] == scores["b"]
    assert scores["a"][0] >= 12
    assert calls == [True, False, False]


def test_sparse_geometry_counts_distinct_points_in_both_images():
    pts = np.array([(x, y) for x in range(40, 361, 80) for y in range(30, 271, 60)], np.float32)
    warp = np.float32([[0.9, 0.04, 7], [-0.02, 1.1, 8], [0.0002, 0.0001, 1]])
    changed = cv2.perspectiveTransform(pts[None], warp)[0]
    area = 400 * 300

    def count(a, b):
        return match.spatial_inliers(a, b, area, area, 5.0)

    assert count(pts, changed) == len(pts)
    assert count(pts, changed * 0.05) == 0
    assert count(pts * 0.05, changed) == 0
    assert count(pts, np.tile(changed[:5], (5, 1))) == 0
    assert count(np.tile(pts[:5], (5, 1)), changed) == 0
    assert count(np.repeat(pts, 4, axis=0), np.repeat(changed, 4, axis=0)) == len(pts)
    diagonal = np.column_stack((np.arange(25) * 10, np.arange(25) * 10 + np.arange(25) % 2))
    assert count(diagonal, diagonal + 5) == 0


def test_sparse_geometry_rejects_local_patch_on_large_blank_frame(tmp_path):
    gray = cv2.cvtColor(scene(tmp_path / "patch.png", w=100, h=80), cv2.COLOR_BGR2GRAY)
    frame = np.zeros((900, 900), np.uint8)
    frame[200:280, 200:300] = gray
    moved = np.roll(frame, 100, axis=1)
    inliers, good = match._match_gray(frame, moved, match._detector())
    assert good >= 12 and inliers == 0
