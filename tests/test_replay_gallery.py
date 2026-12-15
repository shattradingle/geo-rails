"""Tests for the offline three-case replay gallery builder (issue T0016)."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from scripts import build_replay_gallery
from scripts.build_replay_gallery import GalleryError, build_gallery

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = REPO_ROOT / "demo"
CASES_JSON = DEMO_DIR / "cases.json"


def _copy_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    fixture_dir = tmp_path / "fixtures"
    fixture_dir.mkdir()
    shutil.copytree(DEMO_DIR / "assets", fixture_dir / "assets")
    cases_path = fixture_dir / "cases.json"
    shutil.copyfile(CASES_JSON, cases_path)
    return fixture_dir, cases_path


def _tree_digests(root: Path) -> dict[str, str]:
    digests: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            digests[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


def _write_mutated(
    tmp_path: Path, cases_path: Path, mutator
) -> Path:
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    mutator(data)
    mutated = tmp_path / "mutated" / "cases.json"
    mutated.parent.mkdir()
    shutil.copytree(cases_path.parent / "assets", mutated.parent / "assets")
    mutated.write_text(json.dumps(data), encoding="utf-8")
    return mutated


def test_gallery_builds_three_cases_with_required_fields_offline(tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert build_replay_gallery.main(["--out", str(out)]) == 0

    index = (out / "index.html").read_text(encoding="utf-8")
    assert index.count("<article ") == 3
    for case_id in ("b02", "b10", "b30"):
        assert f'id="case-{case_id}"' in index
    for tier in ("CONFIRMED", "RING", "ABSTAIN"):
        assert f'data-tier="{tier}"' in index
    for heading in (
        "Evidence",
        "Board summary",
        "Ground truth",
        "Failure note",
        "Licence / provenance",
    ):
        assert heading in index
    assert "http://" not in index
    assert "https://" not in index
    assert "<script" not in index
    assert index.count("<img ") == 3

    data = json.loads((out / "gallery.json").read_text(encoding="utf-8"))
    assert data["title"] == "Geo Rails replay gallery"
    assert [case["tier"] for case in data["cases"]] == [
        "CONFIRMED",
        "RING",
        "ABSTAIN",
    ]
    required = (
        "source",
        "source_run",
        "license",
        "attribution",
        "evidence",
        "board_summary",
        "ground_truth",
        "prediction",
        "failure_note",
        "distance_m",
    )
    for case in data["cases"]:
        for key in required:
            assert case[key]
        assert case["prediction"]["tier"] == case["tier"]
        assert case["prediction"]["usable"] == (case["tier"] != "ABSTAIN")

    assets = {p.name for p in (out / "assets").iterdir()}
    assert assets == {"b02.jpg", "b10.jpg", "b30.jpg"}
    for name in assets:
        assert (out / "assets" / name).read_bytes() == (
            DEMO_DIR / "assets" / name
        ).read_bytes()

    forbidden = (
        "/data/",
        "/home/",
        "/root/",
        "~/.myday",
        "holdout_v1",
        "holdout_v2",
        "manifest.jsonl",
        "provenance.jsonl",
    )
    for text_name in ("index.html", "gallery.json"):
        text = (out / text_name).read_text(encoding="utf-8").lower()
        for marker in forbidden:
            assert marker not in text


def test_gallery_build_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    build_gallery(CASES_JSON, first)
    build_gallery(CASES_JSON, second)
    assert _tree_digests(first) == _tree_digests(second)
    assert _tree_digests(first)


@pytest.mark.parametrize(
    ("mutator", "needle"),
    [
        (
            lambda d: d["cases"][0].__setitem__(
                "image", "/data/evals/holdout_v1/images/b02.jpg"
            ),
            "forbidden",
        ),
        (
            lambda d: d["cases"][0]["evidence"].append(
                "/data/evals/holdout_v1/manifest.jsonl"
            ),
            "forbidden",
        ),
        (
            lambda d: d["cases"][1].__setitem__(
                "license", "/home/alice/.myday/private/token"
            ),
            "forbidden",
        ),
        (
            lambda d: d["cases"][2]["prediction"].__setitem__(
                "label", "/root/secret/place"
            ),
            "forbidden",
        ),
        (
            lambda d: d["cases"][0].__setitem__("image", "/etc/passwd"),
            "image path",
        ),
        (
            lambda d: d["cases"][0].__setitem__("image", "../outside.jpg"),
            "image path",
        ),
    ],
)
def test_leak_negative_rejects_private_or_holdout_references_without_output(
    tmp_path: Path, mutator, needle: str
) -> None:
    _, cases_path = _copy_fixtures(tmp_path)
    mutated = _write_mutated(tmp_path, cases_path, mutator)
    out = tmp_path / "out"
    with pytest.raises(GalleryError, match=needle):
        build_gallery(mutated, out)
    assert not out.exists()
    assert build_replay_gallery.main(["--cases", str(mutated), "--out", str(out)]) == 2
    assert not out.exists()


def test_holdout_named_output_directory_is_rejected(tmp_path: Path) -> None:
    _, cases_path = _copy_fixtures(tmp_path)
    out = tmp_path / "holdout_v1"
    with pytest.raises(GalleryError, match="holdout"):
        build_gallery(cases_path, out)
    assert not out.exists()


def test_builder_requires_one_case_per_tier(tmp_path: Path) -> None:
    _, cases_path = _copy_fixtures(tmp_path)

    def _make_second_case_confirmed(data: dict) -> None:
        data["cases"][1]["tier"] = "CONFIRMED"
        data["cases"][1]["prediction"]["tier"] = "CONFIRMED"
        data["cases"][1]["prediction"]["usable"] = True

    mutated = _write_mutated(tmp_path, cases_path, _make_second_case_confirmed)
    out = tmp_path / "out"
    with pytest.raises(GalleryError, match="one CONFIRMED"):
        build_gallery(mutated, out)
    assert not out.exists()


def test_html_escapes_untrusted_text_and_requires_empty_output(tmp_path: Path) -> None:
    _, cases_path = _copy_fixtures(tmp_path)
    mutated = _write_mutated(
        tmp_path,
        cases_path,
        lambda d: d["cases"][0].__setitem__(
            "failure_note", "<script>alert(1)</script> keep plain text"
        ),
    )
    out = tmp_path / "out"
    build_gallery(mutated, out)
    index = (out / "index.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in index
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in index
    assert "keep plain text" in index

    with pytest.raises(GalleryError, match="empty or absent"):
        build_gallery(mutated, out)
