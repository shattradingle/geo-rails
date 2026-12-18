"""Tests for forensic EXIF, embedded-thumbnail crop detection, filename & C2PA checks."""

from __future__ import annotations

from io import BytesIO

import pytest
from PIL import Image

from geo_rails import forensics


def test_parse_filename_metadata_and_utc_band():
    pxl = forensics.parse_filename_metadata("/tmp/PXL_20250614_142310999.jpg")
    assert pxl["timestamp_source"] == "google_pixel_utc"
    assert pxl["timestamp_tz_kind"] == "UTC"
    assert pxl["timestamp_inferred"] == "2025-06-14T14:23:10"

    wa = forensics.parse_filename_metadata("WhatsApp Image 2025-07-01 at 09.15.22.jpeg")
    assert wa["timestamp_source"] == "whatsapp"
    assert wa["timestamp_inferred"] == "2025-07-01T09:15:22"

    dji = forensics.parse_filename_metadata("DJI_0412.JPG")
    assert dji["device_pattern"] == "DJI drone"

    band = forensics.utc_offset_longitude_band("+09:00")
    assert band is not None and band["center_lon"] == 135.0
    assert forensics.utc_offset_longitude_band("invalid") is None


def test_analyze_exif_gps_focal_and_c2pa_markers(tmp_path):
    im = Image.new("RGB", (1600, 1200), (80, 130, 190))
    exif = Image.Exif()
    exif[271] = "Apple"
    exif[272] = "iPhone 15 Pro"
    exif[305] = "Midjourney v6"
    exif[36867] = "2025:06:21 12:00:00"
    exif[36881] = "+01:00"
    exif[41989] = 24  # 24mm equiv focal length
    out = tmp_path / "sample.jpg"
    im.save(out, format="JPEG", exif=exif)

    rep = forensics.analyze_image_forensics(out)
    assert rep["size"] == [1600, 1200]
    assert rep["camera"]["make"] == "Apple"
    assert rep["camera"]["focal_length_35mm"] == 24.0
    assert 70.0 < rep["camera"]["hfov_deg"] < 80.0
    assert rep["camera"]["timezone_band"]["center_lon"] == 15.0
    assert rep["provenance"]["likely_synthetic"] is True
    assert "Midjourney" in rep["provenance"]["ai_markers"]


def test_embedded_thumbnail_crop_mismatch_detection(tmp_path):
    # Create a wide landscape thumbnail vs a square cropped main image with APP1 thumb.
    main_im = Image.new("RGB", (200, 200), (20, 20, 20))
    for x in range(100):
        for y in range(200):
            main_im.putpixel((x, y), (220, 220, 220))
    thumb_im = Image.new("RGB", (160, 90), (20, 20, 20))
    for y in range(45):
        for x in range(160):
            thumb_im.putpixel((x, y), (220, 220, 220))

    main_buf, thumb_buf = BytesIO(), BytesIO()
    main_im.save(main_buf, format="JPEG")
    thumb_im.save(thumb_buf, format="JPEG")
    # Inject a synthetic APP1 block containing the embedded JPEG thumbnail right after SOI.
    t_bytes = thumb_buf.getvalue()
    app1_payload = b"Exif\x00\x00" + t_bytes
    app1_seg = b"\xff\xe1" + (len(app1_payload) + 2).to_bytes(2, "big") + app1_payload
    combined = main_buf.getvalue()[:2] + app1_seg + main_buf.getvalue()[2:]

    target = tmp_path / "cropped_with_thumb.jpg"
    target.write_bytes(combined)
    saved_thumb = tmp_path / "extracted_thumb.jpg"
    rep = forensics.analyze_image_forensics(target, save_thumbnail_to=saved_thumb)
    assert rep["embedded_thumbnail"]["present"] is True
    assert rep["embedded_thumbnail"]["possible_crop_or_edit"] is True
    assert saved_thumb.is_file()

    with pytest.raises(FileNotFoundError):
        forensics.analyze_image_forensics(tmp_path / "missing.jpg")
