import cv2
import numpy as np
import pytest

from geo_rails import cues_auto


def make_image(path):
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    img[:, :, 0] = np.arange(160, dtype=np.uint8)[None, :]
    img[:, :, 1] = np.arange(120, dtype=np.uint8)[:, None]
    assert cv2.imwrite(str(path), img)


def scorer(target, high, rest):
    """Road-dominant scene probe: a street frame is the premise of every cue fixture."""

    def score(_path, prompts):
        return [
            0.9 if "public road or street" in prompt
            else high if target in prompt
            else rest
            for prompt in prompts
        ]

    return score


def test_vocabulary_and_prompts_come_from_json():
    vocab = cues_auto.load_vocabulary()
    assert "driving_side" in vocab and "plates" in vocab
    assert "left" in vocab["driving_side"] and "right" in vocab["driving_side"]
    assert "yellow_rear" in vocab["plates"]
    assert cues_auto.render_prompt("road_lines", "yellow_kerb") == (
        "a street view photo with yellow kerb road markings"
    )
    with pytest.raises(cues_auto.CueError):
        cues_auto.render_prompt("nonsense", "left")


def test_extract_high_confidence_cue_is_hard(tmp_path):
    image = tmp_path / "street.png"
    make_image(image)
    result = cues_auto.extract_visual_cues(
        image,
        scorer=scorer("on the left side", high=0.9, rest=0.1),
    )
    assert result.image == str(image)
    assert [d.value for d in result.hard_cues] == ["left"]
    assert result.hard_cues[0].trait == "driving_side"
    assert result.hard_cues[0].score >= cues_auto.HIGH_SCORE
    assert result.hard_cues[0].margin >= cues_auto.HIGH_MARGIN
    assert "driving_side:left" in result.recommended_meta_args["cues"]
    assert result.raw_scores["driving_side"]["left"] >= 0.9
    assert result.soft_cues == ()


def test_extract_medium_confidence_cue_is_soft(tmp_path):
    image = tmp_path / "street.png"
    make_image(image)
    result = cues_auto.extract_visual_cues(
        image,
        scorer=scorer("on the left side", high=0.3, rest=0.2),
    )
    assert result.hard_cues == ()
    assert any(d.value == "left" for d in result.soft_cues)
    soft = next(d for d in result.soft_cues if d.value == "left")
    assert cues_auto.MEDIUM_SCORE <= soft.score < cues_auto.HIGH_SCORE
    assert soft.weight != 0.0
    assert result.recommended_meta_args["soft_cues"]


def test_extract_rejects_missing_or_unreadable_image(tmp_path):
    with pytest.raises(FileNotFoundError):
        cues_auto.extract_visual_cues(tmp_path / "missing.png")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(cues_auto.CueError):
        cues_auto.extract_visual_cues(bad)


def test_extract_rejects_bad_scorer(tmp_path):
    image = tmp_path / "street.png"
    make_image(image)
    with pytest.raises(cues_auto.CueError, match="scorer"):
        cues_auto.extract_visual_cues(image, scorer=lambda _p, _t: [0.5])


def test_apply_soft_cues_reweights_without_eliminating():
    soft = [{"trait": "plates", "value": "yellow_rear", "weight": 2.0}]
    result = cues_auto.apply_soft_cues(
        {"United Kingdom": 1.0, "Netherlands": 1.0, "Ireland": 1.0}, soft
    )
    assert result.eliminated == ()
    assert result.ranked[0] == "Netherlands"
    assert result.scores["Netherlands"] > result.scores["United Kingdom"]
    assert result.scores["United Kingdom"] < 1.0


def test_apply_hard_cues_eliminates_only_incompatible():
    hard = [cues_auto.Detection("driving_side", "left", 0.9, 0.5, "full", 2.2)]
    result = cues_auto.apply_soft_cues(
        {"United Kingdom": 1.0, "United States": 1.0, "France": 1.0},
        hard_cues=hard,
    )
    assert result.eliminated == ("France", "United States")
    assert result.ranked == ("United Kingdom",)


def test_apply_soft_cues_accepts_strings_and_rejects_malformed():
    result = cues_auto.apply_soft_cues(
        ["United Kingdom"], soft_cues=["plates:long_white_front_rear"]
    )
    assert result.ranked == ("United Kingdom",)
    with pytest.raises(cues_auto.CueError):
        cues_auto.apply_soft_cues({})
    with pytest.raises(cues_auto.CueError):
        cues_auto.apply_soft_cues({"United Kingdom": 1.0}, soft_cues=[{"trait": "plates"}])
    with pytest.raises(cues_auto.CueError):
        cues_auto.apply_soft_cues({"United Kingdom": 1.0}, soft_cues=[42])
    with pytest.raises(ValueError):
        cues_auto.apply_soft_cues({"United Kingdom": 1.0}, soft_weight=-1)


def test_low_margin_binary_cue_is_dropped(tmp_path):
    image = tmp_path / "flip.png"
    make_image(image)
    result = cues_auto.extract_visual_cues(
        image,
        scorer=scorer("on the left side", high=0.51, rest=0.49),
    )
    assert all(d.trait != "driving_side" for d in (*result.hard_cues, *result.soft_cues))
