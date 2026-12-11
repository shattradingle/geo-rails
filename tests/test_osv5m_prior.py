"""Safe OSV-5M prior: staged-weights gate, confidence threshold, soft failures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from geo_rails import _osv5m_prior as prior
from geo_rails import _zeroshot, meta
from geo_rails._safe_weights import UnsafeWeightError

URBAN = ("settlement:urban",)
RURAL = ("typology:rural_village",)


def _stage(tmp_path: Path) -> Path:
    root = tmp_path / "models"
    staged = root / prior.REPO.replace("/", "__")
    staged.mkdir(parents=True)
    (staged / "config.json").write_text('{"model_type": "clip_vision_model"}', encoding="utf-8")
    (staged / "model.safetensors").write_bytes(b"\x00\x01")
    return root


def _staged_dir(tmp_path: Path) -> Path:
    found = prior.weights_path(_stage(tmp_path))
    assert found is not None
    return found


def _rows(*pairs: tuple[str, float]) -> tuple[tuple[str, float], ...]:
    return tuple(pairs)


def test_weights_are_unavailable_until_a_verified_stage_exists(tmp_path: Path) -> None:
    assert prior.weights_path(tmp_path / "empty") is None
    root = tmp_path / "models"
    partial = root / prior.REPO.replace("/", "__")
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}", encoding="utf-8")
    assert prior.weights_path(root) is None  # config without weights is not usable
    (partial / "pytorch_model.bin").write_bytes(b"\x00")
    assert prior.weights_path(root) is None  # pickle-format weights are refused
    (partial / "model.safetensors").write_bytes(b"\x00")
    assert prior.weights_path(root) == partial


def test_ensure_weights_never_pulls_by_default(tmp_path: Path, monkeypatch) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> Path:
        raise AssertionError("no network pull without pull=True")

    monkeypatch.setattr(prior, "pull_safe_hf_repo", forbidden)
    assert prior.ensure_weights(tmp_path / "models") is None


def test_ensure_weights_survives_a_refused_pull(tmp_path: Path, monkeypatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> Path:
        raise UnsafeWeightError("config declares auto_map (remote code execution)")

    monkeypatch.setattr(prior, "pull_safe_hf_repo", refuse)
    assert prior.ensure_weights(tmp_path / "models", pull=True) is None


def test_ensure_weights_pulls_only_the_allowlisted_repo(tmp_path: Path, monkeypatch) -> None:
    seen: list[tuple[str, Path]] = []

    def fake_pull(repo_id: str, models_root: Any, **_kwargs: Any) -> Path:
        seen.append((repo_id, Path(models_root)))
        staged = Path(models_root) / repo_id.replace("/", "__")
        staged.mkdir(parents=True, exist_ok=True)
        (staged / "config.json").write_text("{}", encoding="utf-8")
        (staged / "model.safetensors").write_bytes(b"\x00")
        return staged

    monkeypatch.setattr(prior, "pull_safe_hf_repo", fake_pull)
    found = prior.ensure_weights(tmp_path / "models", pull=True, timeout=5.0)
    assert found is not None and seen == [(prior.REPO, tmp_path / "models")]


def test_confident_urban_streetclip_is_never_blended(tmp_path: Path) -> None:
    def forbidden(*_args: Any, **_kwargs: Any) -> dict[str, float] | None:
        raise AssertionError("a confident urban score must not pay for a prior")

    rows = _rows(("United Kingdom", 0.72), ("France", 0.18), ("Latvia", 0.10))
    assert prior.ensemble_country_scores(
        tmp_path / "q.jpg", rows, URBAN, scorer=forbidden) == rows


def test_low_confidence_blends_the_safe_prior(tmp_path: Path) -> None:
    rows = _rows(("United Kingdom", 0.40), ("Lithuania", 0.35), ("France", 0.25))
    prior_scores = {"United Kingdom": 0.10, "Lithuania": 0.70, "France": 0.20}
    blended = prior.ensemble_country_scores(
        tmp_path / "q.jpg", rows, URBAN, scorer=lambda *_a, **_k: prior_scores)
    assert blended[0][0] == "Lithuania"
    assert blended[0][1] == pytest.approx(0.65 * 0.35 + 0.35 * 0.70)
    assert [label for label, _ in blended] == ["Lithuania", "United Kingdom", "France"]


def test_rural_cues_force_the_blend_even_when_confident(tmp_path: Path) -> None:
    # 0.60 top-1 is above the floor: only the rural cue may justify the prior here.
    rows = _rows(("United Kingdom", 0.60), ("France", 0.40))
    prior_scores = {"United Kingdom": 0.05, "France": 0.95}
    urban = prior.ensemble_country_scores(
        tmp_path / "q.jpg", rows, URBAN, scorer=lambda *_a, **_k: prior_scores)
    assert urban == rows
    rural = prior.ensemble_country_scores(
        tmp_path / "q.jpg", rows, RURAL, scorer=lambda *_a, **_k: prior_scores)
    assert rural[0][0] == "France"


def test_blend_degrades_when_the_prior_is_absent_or_broken(tmp_path: Path) -> None:
    rows = _rows(("United Kingdom", 0.40), ("France", 0.30))

    def broken(*_args: Any, **_kwargs: Any) -> dict[str, float] | None:
        raise prior.OsvPriorError("OSV-5M weights not staged")

    assert prior.ensemble_country_scores(
        tmp_path / "q.jpg", rows, URBAN, scorer=lambda *_a, **_k: None) == rows
    assert prior.ensemble_country_scores(
        tmp_path / "q.jpg", rows, URBAN, scorer=broken) == rows
    assert prior.ensemble_country_scores(
        tmp_path / "q.jpg", (), URBAN, scorer=lambda *_a, **_k: {"France": 0.9}) == ()


def test_score_labels_never_reaches_the_worker_without_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEO_OSV5M_DIR", str(tmp_path / "nothing-here"))

    def forbidden(*_args: Any, **_kwargs: Any) -> dict[str, Any] | None:
        raise AssertionError("worker must not be asked while weights are missing")

    assert prior.score_labels(
        tmp_path / "q.jpg", ["France"], client=forbidden) is None


def test_score_labels_rejects_a_malformed_worker_reply(tmp_path: Path) -> None:
    staged = _staged_dir(tmp_path)
    image = tmp_path / "q.jpg"
    image.write_bytes(b"\x00")
    with pytest.raises(_zeroshot.ZeroShotError):
        prior.score_labels(image, ["France", "Latvia"], root=tmp_path / "models",
                           client=lambda *_a, **_k: {"scores": [0.9]})
    with pytest.raises(_zeroshot.ZeroShotError):
        prior.score_labels(image, ["France"], root=tmp_path / "models",
                           client=lambda *_a, **_k: {"scores": ["high"]})
    assert staged.is_dir()
    good = prior.score_labels(image, ["France", "Latvia"], root=tmp_path / "models",
                              client=lambda *_a, **_k: {"scores": [0.6, 0.4]})
    assert good == {"France": 0.6, "Latvia": 0.4}


def test_score_labels_payload_names_the_op_and_the_staged_dir(tmp_path: Path) -> None:
    staged = _staged_dir(tmp_path)
    image = tmp_path / "q.jpg"
    image.write_bytes(b"\x00")
    seen: list[tuple[str, dict[str, Any]]] = []

    def fake_client(op: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        seen.append((op, payload))
        return {"scores": [0.8]}

    prior.score_labels(image, ["France"], root=tmp_path / "models",
                       timeout=3.0, client=fake_client)
    assert seen[0][0] == "osv5m_scores"
    assert seen[0][1]["weights_dir"] == str(staged)
    assert seen[0][1]["prompts"] == [prior.prompts_for(["France"])[0]]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"image": "", "prompts": ["x"], "weights_dir": "/tmp"},
        {"image": "/tmp/q.jpg", "prompts": "nope", "weights_dir": "/tmp"},
        {"image": "/tmp/q.jpg", "prompts": ["x"]},
        {"image": "/tmp/q.jpg", "prompts": ["x"], "weights_dir": "/tmp/unstaged"},
    ],
)
def test_worker_request_is_parsed_at_the_boundary(payload: dict[str, Any]) -> None:
    with pytest.raises(prior.OsvPriorError):
        prior.OsvRequest.from_payload(payload)


class _Cache:
    def __init__(self) -> None:
        self.names: list[str] = []

    def get(self, name: str, builder: Any) -> Any:
        self.names.append(name)
        return builder()


def test_worker_scores_reuses_the_resident_zeroshot_stack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _staged_dir(tmp_path)
    image = tmp_path / "q.jpg"
    image.write_bytes(b"\x00")
    monkeypatch.setattr(_zeroshot, "load_clip", lambda model: ("clip", model))
    monkeypatch.setattr(
        _zeroshot, "forward_scores", lambda request, loaded: (0.65, 0.35))
    cache = _Cache()
    out = prior.worker_scores(cache, {
        "image": str(image),
        "prompts": list(prior.prompts_for(["France", "Latvia"])),
        "weights_dir": str(staged),
    })
    assert out["scores"] == [0.65, 0.35]
    assert out["repo"] == prior.REPO
    assert cache.names == [f"osv5m:{staged}"]


def test_worker_scores_reports_a_missing_image(tmp_path: Path) -> None:
    staged = _staged_dir(tmp_path)
    with pytest.raises(FileNotFoundError):
        prior.worker_scores(_Cache(), {
            "image": str(tmp_path / "absent.jpg"),
            "prompts": ["a street view photo of France."],
            "weights_dir": str(staged),
        })


def _fake_predict(_image: Any, labels: tuple[str, ...], top_k: int, **_kwargs: Any):
    shares = {"United Kingdom": 0.42, "Lithuania": 0.36, "France": 0.22}
    return tuple(
        meta.Score(label, shares.get(label, 0.05)) for label in labels[:top_k]
    )


def test_meta_blends_the_prior_when_streetclip_is_unsure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(meta, "_predict", _fake_predict)
    monkeypatch.setattr(
        prior, "score_labels",
        lambda *_a, **_k: {"United Kingdom": 0.10, "Lithuania": 0.80, "France": 0.10})
    (tmp_path / "q.jpg").write_bytes(b"\x00")
    result = meta.hierarchical_predict(tmp_path / "q.jpg")
    assert result.status == "ok"
    assert result.country_scores[0].label == "Lithuania"


def test_meta_keeps_streetclip_when_the_prior_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(meta, "_predict", _fake_predict)
    # No staged weights and the aidet worker disabled by conftest: pure passthrough.
    monkeypatch.setenv("GEO_OSV5M_DIR", str(tmp_path / "nothing-here"))
    (tmp_path / "q.jpg").write_bytes(b"\x00")
    result = meta.hierarchical_predict(tmp_path / "q.jpg")
    surviving = tuple(result.surviving)
    assert result.country_scores == _fake_predict(None, surviving, len(surviving))
