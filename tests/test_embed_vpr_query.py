"""Query-blend and mirrored-query checks (Netryx Astra V2 style VPR recall)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from geo_rails import _vpr_query, embed_vpr, match


def _unit(vector: np.ndarray) -> np.ndarray:
    flat = np.asarray(vector, dtype=np.float64)
    return flat / np.linalg.norm(flat)


def _image(path: Path, height: int = 120, width: int = 160) -> Path:
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[: height // 2] = 200
    image[:, width // 2 :] = 90
    assert cv2.imwrite(str(path), image)
    return path


def test_blend_mixes_centre_crop_and_is_unit_length() -> None:
    blended = _vpr_query.blend_query_vector(
        np.array([1.0, 0.0]), np.array([0.0, 3.0]), weight=0.35
    )
    assert np.linalg.norm(blended) == pytest.approx(1.0)
    assert np.allclose(blended, _unit([0.65, 0.35]))


@pytest.mark.parametrize("centre", [
    None,
    np.zeros(2),
    np.array([np.nan, 1.0]),
    np.array([1.0, 0.0, 0.0]),  # wrong dimension for this descriptor
])
def test_blend_falls_back_to_the_full_frame(centre) -> None:
    got = _vpr_query.blend_query_vector(np.array([3.0, 4.0]), centre)
    assert np.allclose(got, [0.6, 0.8])


def test_blend_keeps_full_frame_when_the_mix_cancels_out() -> None:
    got = _vpr_query.blend_query_vector(np.array([1.0, 0.0]), np.array([-1.0, 0.0]), 0.5)
    assert np.allclose(got, [1.0, 0.0])


@pytest.mark.parametrize("full", [np.zeros(3), np.array([np.inf, 0.0])])
def test_blend_rejects_an_unusable_full_vector(full) -> None:
    with pytest.raises(ValueError):
        _vpr_query.blend_query_vector(full, None)


@pytest.mark.parametrize("weight", [-0.1, 1.5, float("nan")])
def test_blend_rejects_out_of_range_weights(weight) -> None:
    with pytest.raises(ValueError):
        _vpr_query.blend_query_vector(np.array([1.0, 0.0]), None, weight)


def test_query_variants_write_centre_crop_and_flip(tmp_path: Path) -> None:
    target = _image(tmp_path / "query.jpg", 100, 200)
    center, flip = _vpr_query.query_variant_paths(target, tmp_path / "variants")
    assert center is not None and flip is not None
    crop = cv2.imread(str(center))
    original = cv2.imread(str(target))
    assert crop.shape[:2] == (80, 160)
    written_flip = cv2.imread(str(flip))
    # JPEG re-encode is lossy, so the mirrored copy is near-equal, not byte-equal.
    assert np.abs(written_flip.astype(int) - cv2.flip(original, 1)).max() <= 8


def test_query_variants_skip_tiny_and_undecodable_images(tmp_path: Path) -> None:
    tiny = _image(tmp_path / "tiny.jpg", 30, 39)
    garbage = tmp_path / "garbage.jpg"
    garbage.write_bytes(b"not an image")
    assert _vpr_query.query_variant_paths(tiny, tmp_path) == (None, None)
    assert _vpr_query.query_variant_paths(garbage, tmp_path) == (None, None)


def test_query_variants_reject_bad_center_frac(tmp_path: Path) -> None:
    target = _image(tmp_path / "q.jpg")
    with pytest.raises(ValueError):
        _vpr_query.query_variant_paths(target, tmp_path, center_frac=1.0)


def test_flip_vector_rescues_the_mirrored_candidate() -> None:
    usable = [Path("/v/ortho.png"), Path("/v/mirror.png")]
    vectors = {
        str(usable[0]): _unit([0.9, 0.1]),
        str(usable[1]): _unit([-1.0, 0.0]),
    }
    plain, kept = embed_vpr.top_vpr_paths(np.array([1.0, 0.0]), usable, vectors, {}, 1)
    assert kept == {str(usable[0])}
    assert plain[str(usable[1])] < 0

    flipped, kept_flip = embed_vpr.top_vpr_paths(
        np.array([1.0, 0.0]), usable, vectors, {}, 1,
        target_flip_vector=np.array([-1.0, 0.0]),
    )
    assert kept_flip == {str(usable[1])}
    assert flipped[str(usable[1])] == pytest.approx(1.0)


def test_top_vpr_paths_keeps_the_upper_band_maximum() -> None:
    usable = [Path("/v/a.png")]
    vectors = {str(usable[0]): _unit([1.0, 0.0])}
    upper = {str(usable[0]): _unit([0.0, 1.0])}
    sims, kept = embed_vpr.top_vpr_paths(
        np.array([0.0, 1.0]), usable, vectors, upper, 5,
        target_flip_vector=np.array([1.0, 0.0]),
    )
    assert sims[str(usable[0])] == pytest.approx(1.0)
    assert kept == {str(usable[0])}


def _fake_vectors(paths: list[Path]) -> embed_vpr.VprEmbeddings:
    """Deterministic descriptors: the mirrored candidate only matches the flip."""
    table = {
        "query": [0.0, 1.0],
        "center_query": [0.0, 1.0],
        "flip_query": [-1.0, 0.0],
        "mirror": [-1.0, 0.0],
        "ortho": [0.2, 0.98],
    }
    rows, names = [], []
    for path in paths:
        names.append(str(path))
        rows.append(_unit(table[path.stem]))
    return embed_vpr.VprEmbeddings(np.vstack(rows), "megaloc", tuple(names))


@pytest.fixture()
def vpr_batch(monkeypatch: pytest.MonkeyPatch) -> list[list[Path]]:
    seen: list[list[Path]] = []

    def fake_embed(paths, backend="auto", *, timeout=600.0, python_exe=None, weights_dir=None):
        seen.append([Path(p) for p in paths])
        return _fake_vectors([Path(p) for p in paths])

    monkeypatch.setattr(embed_vpr, "embed_vpr", fake_embed)
    monkeypatch.setattr(match, "_geometry_scores", lambda *a, **k: {})
    return seen


def test_rank_candidates_uses_the_mirrored_query(tmp_path: Path, vpr_batch) -> None:
    target = _image(tmp_path / "query.jpg")
    ortho, mirror = _image(tmp_path / "ortho.jpg"), _image(tmp_path / "mirror.jpg")
    ranking = match.rank_candidates(
        target, [ortho, mirror], use_vpr=True, screen_top_k=1,
    )
    assert ranking[0]["path"] == str(mirror)
    assert not any("::flip" in str(row["path"]) for row in ranking)
    embedded = {Path(p).stem for p in vpr_batch[0]}
    assert embedded == {"query", "center_query", "flip_query", "ortho", "mirror"}


def test_rank_candidates_without_vpr_is_unchanged(tmp_path: Path, monkeypatch) -> None:
    target = _image(tmp_path / "query.jpg")
    ortho, mirror = _image(tmp_path / "ortho.jpg"), _image(tmp_path / "mirror.jpg")

    def fake_embed_images(paths, **kwargs):
        return {str(path): _unit([0.0, 1.0]) for path in paths}, "dinov2"

    monkeypatch.setattr(match, "embed_images", fake_embed_images)
    monkeypatch.setattr(match, "_geometry_scores", lambda *a, **k: {})
    ranking = match.rank_candidates(target, [ortho, mirror])
    assert {row["path"] for row in ranking} == {str(ortho), str(mirror)}
    assert ranking[0]["dinov2_sim"] == pytest.approx(1.0)
    assert ranking[0]["decision"] == "ABSTAIN"  # no geometry -> never confirmed
