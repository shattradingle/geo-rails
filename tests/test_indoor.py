"""Tests for indoor reflection sharpness wall, clue extraction, and roomprints."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from geo_rails import cli, indoor, room_memory


def _make_crisp_scene(path: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    img = np.full((240, 320, 3), 210 if seed == 0 else 45, dtype=np.uint8)
    # Paint distinctive walls, window frame, and socket hardware around border.
    color = (40, 120, 200) if seed == 0 else (200, 90, 40)
    cv2.rectangle(img, (15, 20), (110, 180), color, thickness=-1)
    cv2.rectangle(img, (210, 30), (305, 190), (20, 20, 20), thickness=4)
    cv2.line(img, (15, 20), (305, 20), (10, 10, 10), 3)
    # Crisp high-contrast text/grille inside upper-right mirror ROI.
    for x in range(220, 296, 8):
        cv2.line(img, (x, 42), (x, 120), (245, 245, 245), 2)
    noise = rng.integers(0, 8, size=img.shape, dtype=np.uint8)
    cv2.imwrite(str(path), cv2.add(img, noise))


def test_reflection_abstain_on_blur_and_heavy_jpeg_compression(tmp_path: Path) -> None:
    _make_crisp_scene(tmp_path / "base.png")
    img = cv2.imread(str(tmp_path / "base.png"))
    sharp_crop = img[35:130, 212:302]

    blurred = cv2.GaussianBlur(sharp_crop, (15, 15), 6.0)
    blur_finding, blur_img = indoor.assess_reflection_roi(blurred, "glasses", (212, 35, 302, 130))
    assert blur_finding.status == "ABSTAIN"
    assert blur_img is None

    # Social-media heavy downscale + quality-5 JPEG recompression kills fine texture.
    tiny = cv2.resize(sharp_crop, (24, 24), interpolation=cv2.INTER_AREA)
    up = cv2.resize(tiny, (90, 95), interpolation=cv2.INTER_NEAREST)
    jpg = tmp_path / "crushed.jpg"
    cv2.imwrite(str(jpg), up, [cv2.IMWRITE_JPEG_QUALITY, 5])
    crushed = cv2.imread(str(jpg))
    comp_finding, comp_img = indoor.assess_reflection_roi(crushed, "mirror", (0, 0, 90, 95))
    assert comp_finding.status == "ABSTAIN"
    assert comp_img is None

    ok_finding, ok_img = indoor.assess_reflection_roi(
        sharp_crop, "mirror", (212, 35, 302, 130), save_dir=tmp_path / "crops", idx=0,
    )
    assert ok_finding.status == "SHARP"
    assert ok_img is not None and Path(ok_finding.enhanced_path).is_file()


def test_analyze_indoor_forwards_only_sharp_reflections_and_drops_unproven(tmp_path: Path) -> None:
    scene = tmp_path / "room.png"
    _make_crisp_scene(scene)
    img = cv2.imread(str(scene))
    # Inject a mushy blurry glasses patch into upper left.
    img[25:85, 25:95] = cv2.GaussianBlur(img[25:85, 25:95], (19, 19), 7.0)
    cv2.imwrite(str(scene), img)

    seen_paths: list[Path] = []

    def fake_vision(paths):
        seen_paths.extend(paths)
        return {
            "scene_type": "room",
            "country_hints": [
                {"clue": "Type G rectangular wall socket", "country": "GB", "evidence": "3-pin switch socket bottom-left", "confidence": 0.9},
                {"clue": "Ungrounded guess", "country": "FR", "evidence": "", "confidence": 0.9},
            ],
            "building_era": {"era": "1930s brick", "evidence": "deep picture rail + cast iron radiator", "confidence": 0.78},
            "car_trim": {"make": "", "evidence": "no car"},
            "screen_clues": [{"text_or_ui": "BBC Weather London", "locale_or_tz": "Europe/London", "evidence": "widget visible on laptop"}],
            "reflection_clues": [{"kind": "mirror", "visible_detail": "uk terraced houses outside window", "evidence": "sharpened mirror right edge"}],
        }

    out = indoor.analyze_indoor(
        scene,
        rois=[("glasses", (25, 25, 95, 85)), ("mirror", (212, 35, 302, 130))],
        out_dir=tmp_path / "out",
        vision_fn=fake_vision,
    )
    # Main image + ONLY the sharp mirror crop; blurry glasses crop abstained & excluded.
    assert len(seen_paths) == 2
    assert any("mirror" in p.name for p in seen_paths[1:])
    assert [r["status"] for r in out["reflections"]] == ["ABSTAIN", "SHARP"]
    assert len(out["country_hints"]) == 1 and out["country_hints"][0]["country"] == "GB"
    assert out["car_trim"] is None
    assert out["building_era"]["era"] == "1930s brick"


def test_roomprint_masks_person_and_tracks_returning_vs_new_scenes(tmp_path: Path) -> None:
    store = tmp_path / "roomprints.json"
    clip1, clip2, car_clip = tmp_path / "r1.png", tmp_path / "r2.png", tmp_path / "car.png"
    _make_crisp_scene(clip1, seed=0)
    _make_crisp_scene(clip2, seed=0)

    # Put a completely different bright outfit box in the center of clip1 vs clip2.
    im1 = cv2.imread(str(clip1))
    im1[60:220, 110:210] = (0, 0, 255)
    cv2.imwrite(str(clip1), im1)

    im2 = cv2.imread(str(clip2))
    im2[60:220, 110:210] = (0, 255, 0)
    cv2.imwrite(str(clip2), im2)

    _make_crisp_scene(car_clip, seed=1)

    first = room_memory.match_or_register_scene(
        store, "alice", clip1, scene_hint="room", person_box=(110, 60, 210, 220),
    )
    assert first["status"] == "NEW_SCENE" and first["scene_label"] == "Room A"

    returning = room_memory.match_or_register_scene(
        store, "alice", clip2, scene_hint="room", person_box=(110, 60, 210, 220),
    )
    assert returning["status"] == "RETURNING" and returning["scene_label"] == "Room A"
    assert returning["seen_count"] == 2

    car = room_memory.match_or_register_scene(store, "alice", car_clip, scene_hint="car")
    assert car["status"] == "NEW_SCENE" and car["scene_label"] == "Car A"


def test_cli_indoor_roundtrip(tmp_path: Path, capsys) -> None:
    scene = tmp_path / "clip.png"
    _make_crisp_scene(scene, seed=0)
    store = tmp_path / "store.json"
    rc = cli.main(["indoor", str(scene), "--subject", "bob", "--store", str(store), "--out-dir", str(tmp_path / "ind"), "--no-vision"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["roomprint"]["scene_label"] == "Room A"


def test_indoor_drops_ethnicity_and_patron_appearance_country_hints() -> None:
    assert "ethnicity" in indoor.INDOOR_PROMPT.lower()
    raw = {
        "scene_type": "cafe",
        "country_hints": [
            {
                "clue": "patron appearance and venue styling",
                "country": "China or South Korea (East Asia)",
                "evidence": "East Asian patron with makeup/hair styling typical of East Asian beauty trends; backlit bottle wall; no legible text in frame",
                "confidence": "low",
            },
            {
                "clue": "Type G rectangular wall socket",
                "country": "GB",
                "evidence": "3-pin switched British outlet visible near skirting board",
                "confidence": "high",
            },
            {
                "clue": "ethnic grocery storefront signage",
                "country": "GB",
                "evidence": "bilingual shop fascia above roller shutter",
                "confidence": "medium",
            },
        ],
    }
    report = indoor.parse_indoor_payload(raw, [])
    assert [h["clue"] for h in report.country_hints] == [
        "Type G rectangular wall socket",
        "ethnic grocery storefront signage",
    ]

