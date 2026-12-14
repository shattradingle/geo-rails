"""Tests for scripts/build_holdout_v1.py hygiene, dedup, and verification."""

from __future__ import annotations

import io
import json
from pathlib import Path

from PIL import Image

from scripts.build_holdout_v1 import (
    compute_dhash,
    hamming_distance,
    license_is_open,
    scan_jpeg_forbidden_markers,
    strip_and_encode_jpeg,
    verify_holdout,
    wiki_is_outdoor_candidate,
)


def _make_jpeg_bytes(seed_color: tuple[int, int, int], *, pattern: int = 0, with_exif: bool = False) -> bytes:
    im = Image.new("RGB", (640, 480), seed_color)
    px = im.load()
    for y in range(480):
        for x in range(640):
            if pattern == 0:
                v = (x * 3 + y * 5) % 255
            elif pattern == 1:
                v = ((x // 20) ^ (y // 15)) * 17 % 255
            else:
                v = ((x * x + y) // 31) % 255
            px[x, y] = ((seed_color[0] + v) % 256, (seed_color[1] + v // 2) % 256, seed_color[2])
    buf = io.BytesIO()
    if with_exif:
        exif = im.getexif()
        exif[271] = "TestCamera"
        im.save(buf, format="JPEG", quality=90, exif=exif.tobytes())
    else:
        im.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def test_license_allowlist() -> None:
    assert license_is_open("CC0 1.0")
    assert license_is_open("CC-BY-SA-4.0")
    assert license_is_open("CC BY 4.0")
    assert license_is_open("etalab-2.0")
    assert license_is_open("Public domain")
    assert not license_is_open("")
    assert not license_is_open("CC BY-NC-SA 4.0")
    assert not license_is_open("CC BY-ND 4.0")
    assert not license_is_open("Copyrighted")


def test_wiki_outdoor_filter() -> None:
    assert wiki_is_outdoor_candidate("File:High Street Edinburgh.jpg", "Streets in Edinburgh|Buildings")
    assert not wiki_is_outdoor_candidate("File:Portrait of John.jpg", "Streets in Edinburgh")
    assert not wiki_is_outdoor_candidate("File:Town Hall.jpg", "Interiors of town halls")
    assert not wiki_is_outdoor_candidate("File:Random object.jpg", "Personality rights warning|Buildings")


def test_strip_and_encode_removes_exif_and_markers(tmp_path: Path) -> None:
    raw = _make_jpeg_bytes((40, 80, 120), pattern=0, with_exif=True)
    assert scan_jpeg_forbidden_markers(raw), "fixture should start with EXIF APP1 marker"
    dest = tmp_path / "h001.jpg"
    w, h, sha, dh = strip_and_encode_jpeg(raw, dest)
    assert (w, h) == (640, 480)
    assert len(sha) == 64
    assert isinstance(dh, int)
    out_bytes = dest.read_bytes()
    assert scan_jpeg_forbidden_markers(out_bytes) == []
    with Image.open(dest) as im:
        assert len(im.getexif()) == 0


def test_verify_holdout_passes_clean_fixture_and_catches_leaks(tmp_path: Path) -> None:
    prior_dir = tmp_path / "prior"
    prior_dir.mkdir()
    prior_img = prior_dir / "p01.jpg"
    strip_and_encode_jpeg(_make_jpeg_bytes((10, 20, 30), pattern=0), prior_img)
    prior_manifest = prior_dir / "manifest.jsonl"
    prior_manifest.write_text(
        json.dumps({"id": "p01", "image": "p01.jpg", "gt_lat": 51.5, "gt_lon": -0.1, "tags": ["urban_eu"], "source": "panoramax"}) + "\n",
        encoding="utf-8",
    )

    holdout_dir = tmp_path / "holdout"
    (holdout_dir / "images").mkdir(parents=True)
    h1_img = holdout_dir / "images" / "h001.jpg"
    h2_img = holdout_dir / "images" / "h002.jpg"
    _, _, sha1, dh1 = strip_and_encode_jpeg(_make_jpeg_bytes((200, 40, 90), pattern=1), h1_img)
    _, _, sha2, dh2 = strip_and_encode_jpeg(_make_jpeg_bytes((30, 210, 60), pattern=2), h2_img)
    assert hamming_distance(dh1, dh2) >= 9

    (holdout_dir / "manifest.jsonl").write_text(
        "\n".join([
            json.dumps({"id": "h001", "image": "images/h001.jpg", "gt_lat": 48.85, "gt_lon": 2.35, "tags": ["urban_eu", "fr", "independent_capture"], "source": "wikimedia/cc"}),
            json.dumps({"id": "h002", "image": "images/h002.jpg", "gt_lat": 40.42, "gt_lon": -3.70, "tags": ["urban_eu", "es", "same_provider"], "source": "panoramax"}),
        ]) + "\n",
        encoding="utf-8",
    )
    (holdout_dir / "blind_inputs.jsonl").write_text(
        "\n".join([
            json.dumps({"id": "h001", "image": "images/h001.jpg"}),
            json.dumps({"id": "h002", "image": "images/h002.jpg"}),
        ]) + "\n",
        encoding="utf-8",
    )
    (holdout_dir / "provenance.jsonl").write_text(
        "\n".join([
            json.dumps({"id": "h001", "source": "wikimedia/cc", "stratum": "urban_eu", "capture_relation": "independent_capture", "sequence_id": "pageid:1", "license": "CC BY-SA 4.0", "capture_date": "2024-05-01", "image_sha256": sha1}),
            json.dumps({"id": "h002", "source": "panoramax", "stratum": "urban_eu", "capture_relation": "same_provider", "sequence_id": "col-1", "license": "CC0-1.0", "capture_date": "2025-01-10", "image_sha256": sha2}),
        ]) + "\n",
        encoding="utf-8",
    )

    res = verify_holdout(holdout_dir, prior_manifests=(prior_manifest,))
    assert res["ok"], res["errors"]
    assert res["counts"]["total"] == 2
    assert res["exif_or_marker_violations"] == 0
    assert res["prior_id_collisions"] == 0

    # Leak a coordinate key into blind_inputs.jsonl and confirm verifier catches it
    (holdout_dir / "blind_inputs.jsonl").write_text(
        "\n".join([
            json.dumps({"id": "h001", "image": "images/h001.jpg", "gt_lat": 48.85}),
            json.dumps({"id": "h002", "image": "images/h002.jpg"}),
        ]) + "\n",
        encoding="utf-8",
    )
    bad = verify_holdout(holdout_dir, prior_manifests=(prior_manifest,))
    assert not bad["ok"]
    assert any("blind_inputs leak keys" in e for e in bad["errors"])
