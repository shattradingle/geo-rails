"""Tests for the offline three-case replay gallery builder (T0016/T0029)."""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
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
        "~/.secrets",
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
                "image", "/data/private/holdout_v1/images/b02.jpg"
            ),
            "forbidden",
        ),
        (
            lambda d: d["cases"][0]["evidence"].append(
                "/data/private/holdout_v1/manifest.jsonl"
            ),
            "forbidden",
        ),
        (
            lambda d: d["cases"][1].__setitem__(
                "license", "/home/alice/.secrets/private/token"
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


def test_gallery_builds_offline_from_clean_temp_copy(tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    (clean / "scripts").mkdir(parents=True)
    shutil.copyfile(
        REPO_ROOT / "scripts" / "build_replay_gallery.py",
        clean / "scripts" / "build_replay_gallery.py",
    )
    shutil.copytree(DEMO_DIR, clean / "demo")
    out = tmp_path / "out"
    env = dict(os.environ)
    env["HOME"] = str(tmp_path)
    env["PYTHONPATH"] = ""
    proc = subprocess.run(
        [
            sys.executable,
            str(clean / "scripts" / "build_replay_gallery.py"),
            "--out",
            str(out),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "built replay gallery:" in proc.stdout
    index = (out / "index.html").read_text(encoding="utf-8")
    assert index.count("<article ") == 3
    assert "prototype" not in index.lower()
    assert (out / "gallery.json").is_file()
    assert {p.name for p in (out / "assets").iterdir()} == {
        "b02.jpg",
        "b10.jpg",
        "b30.jpg",
    }


def test_gallery_renders_readable_case_links_and_labels(tmp_path: Path) -> None:
    out = tmp_path / "out"
    build_gallery(CASES_JSON, out)
    index = (out / "index.html").read_text(encoding="utf-8")
    assert '<nav class="case-nav" id="cases" aria-label="Gallery cases">' in index
    for case_id, label in (
        ("b02", "Correct pin"),
        ("b10", "Honest ring"),
        ("b30", "Abstention"),
    ):
        assert f'href="#case-{case_id}"' in index
        assert f'<h2 id="case-title-{case_id}">{label}</h2>' in index
    assert index.count('href="#cases"') == 3
    assert index.count('<p class="back-link">') == 3
    hrefs = re.findall(r'href="(#[^"]+)"', index)
    targets = set(re.findall(r'id="([^"]+)"', index))
    assert len(hrefs) == 6
    assert all(href[1:] in targets for href in hrefs)
    data = json.loads((out / "gallery.json").read_text(encoding="utf-8"))
    for case in data["cases"]:
        assert html.escape(case["label"]) in index
        assert html.escape(case["failure_note"].split(":", 1)[0]) in index
        assert html.escape(case["evidence"][0]) in index


def test_readmes_link_gallery_build_command() -> None:
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    demo_readme = (DEMO_DIR / "README.md").read_text(encoding="utf-8")
    command = "python3 scripts/build_replay_gallery.py --out demo-out"
    assert command in root_readme
    assert command in demo_readme
    assert "demo/README.md" in root_readme
    assert "README.md#replay-gallery" in demo_readme
    assert "prototype" not in demo_readme.lower()


def test_holdout_manifest_path_is_refused_without_output(tmp_path: Path) -> None:
    _, cases_path = _copy_fixtures(tmp_path)
    mutated = _write_mutated(
        tmp_path,
        cases_path,
        lambda d: d["cases"][0]["evidence"].append(
            "/data/private/holdout_v1/manifest.jsonl"
        ),
    )
    out = tmp_path / "out"
    with pytest.raises(GalleryError, match="forbidden"):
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


def test_holdout_v3_is_refused_in_cases_and_out_dir(tmp_path: Path) -> None:
    _, cases_path = _copy_fixtures(tmp_path)
    mutated = _write_mutated(
        tmp_path,
        cases_path,
        lambda d: d["cases"][0]["evidence"].append("derived from holdout_v3"),
    )
    with pytest.raises(GalleryError, match="forbidden"):
        build_gallery(mutated, tmp_path / "out_ref")
    with pytest.raises(GalleryError, match="holdout"):
        build_gallery(cases_path, tmp_path / "holdout_v3_gallery")


def test_optional_c0_baseline_renders_side_by_side_offline(tmp_path: Path) -> None:
    _, cases_path = _copy_fixtures(tmp_path)

    def _add_baseline(data: dict) -> None:
        data["cases"][0]["c0_baseline"] = {
            "label": "Vision-only baseline (v8)",
            "tier": "RING",
            "distance_m": 61.4,
            "steps": 12,
            "note": "Unverified flash run missed geometric lock.",
        }

    mutated = _write_mutated(tmp_path, cases_path, _add_baseline)
    out = tmp_path / "out_c0"
    build_gallery(mutated, out)
    index = (out / "index.html").read_text(encoding="utf-8")
    assert "Baseline comparison" in index
    assert "Vision-only baseline (v8)" in index
    assert "61.4 m" in index
    assert "http://" not in index
    assert "https://" not in index
    assert "<script" not in index
