"""Tests for QR/GS1/EMV/SEPA/WiFi payload decoders, standards intersector & COPY classifier."""

from __future__ import annotations

import cv2
import numpy as np

from geo_rails import indoor_clues as ic


def test_interpret_code_payloads_and_redaction():
    # EMVCo merchant QR (tag 58 = SG, tag 60 = SINGAPORE)
    emv = "00020101021153037025802SG6009SINGAPORE"
    r_emv = ic.interpret_code_payload(emv)
    assert r_emv["kind"] == "emv_payment_qr"
    assert r_emv["countries"] == ["SG"]
    assert r_emv["merchant_city"] == "SINGAPORE"

    # SEPA EPC QR (IBAN redacted, country DE extracted)
    sepa = "BCD\n002\n1\nSCT\nCOBADEFFXXX\nMax Mustermann\nDE89370400440532013000\nEUR12.50"
    r_sepa = ic.interpret_code_payload(sepa)
    assert r_sepa["kind"] == "sepa_epc_qr"
    assert r_sepa["countries"] == ["DE"]
    assert "370400440532013000" not in r_sepa["redacted_payload"]

    # Swiss QR-bill & UPI
    assert ic.interpret_code_payload("SPC\n0200\n1\nCH93...")["countries"] == ["CH", "LI"]
    assert ic.interpret_code_payload("upi://pay?pa=shop@upi&pn=Chai")["countries"] == ["IN"]

    # Wi-Fi QR redacts password
    wifi = ic.interpret_code_payload("WIFI:T:WPA;S:HotelLobby;P:SuperSecret123;;")
    assert wifi["kind"] == "wifi_qr"
    assert wifi["ssid"] == "HotelLobby"
    assert "SuperSecret123" not in wifi["redacted_payload"]
    assert "[REDACTED]" in wifi["redacted_payload"]

    # GS1 EAN-13 barcode prefixes
    assert ic.gs1_prefix_countries("4901234567894") == ("JP",)
    assert ic.gs1_prefix_countries("5000112637922") == ("GB",)
    assert ic.interpret_code_payload("4770123456789")["countries"] == ["LT"]

    # ccTLD URL
    assert ic.interpret_code_payload("https://cafe.example.co.uk/menu")["countries"] == ["GB"]


def test_filter_countries_by_standards_narrows_to_exact_match():
    type_g_left = ic.filter_countries_by_standards(plug="G", drive_side="left")
    codes = {row["iso2"] for row in type_g_left}
    assert {"GB", "IE", "HK", "SG", "MY"}.issubset(codes)
    assert "US" not in codes and "DE" not in codes

    exact_uk = ic.filter_countries_by_standards(
        plug="G", drive_side="left", emergency="999", currency="GBP"
    )
    assert [row["iso2"] for row in exact_uk] == ["GB"]

    exact_jp = ic.filter_countries_by_standards(plug="A", drive_side="left", voltage=100)
    assert [row["iso2"] for row in exact_jp] == ["JP"]


def test_classify_image_pair_distinguishes_copy_same_scene_and_different(tmp_path):
    rng = np.random.default_rng(42)
    base = np.zeros((320, 420, 3), dtype=np.uint8)
    for _ in range(90):
        x, y = int(rng.integers(20, 380)), int(rng.integers(20, 280))
        r = int(rng.integers(8, 28))
        col = tuple(int(c) for c in rng.integers(40, 240, size=3))
        cv2.rectangle(base, (x, y), (x + r, y + r), col, -1)
        cv2.circle(base, (x + r // 2, y + r // 2), max(3, r // 3), (255 - col[0], col[1], 40), 2)

    p_orig = tmp_path / "orig.jpg"
    p_copy = tmp_path / "copy.jpg"
    p_flip = tmp_path / "flip.jpg"
    p_persp = tmp_path / "persp.jpg"
    p_diff = tmp_path / "diff.jpg"

    cv2.imwrite(str(p_orig), base)
    # Re-encoded resized copy -> COPY
    cv2.imwrite(str(p_copy), cv2.resize(base, (360, 274)))
    # Horizontally mirrored copy -> COPY (mirrored=True)
    cv2.imwrite(str(p_flip), cv2.flip(base, 1))
    # Strong perspective warp simulating a different camera angle -> SAME_SCENE
    src_pts = np.float32([[0, 0], [419, 0], [419, 319], [0, 319]])
    dst_pts = np.float32([[45, 25], [385, 55], [410, 295], [15, 280]])
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(base, mat, (420, 320))
    cv2.imwrite(str(p_persp), warped)
    # Unrelated random pattern -> DIFFERENT
    noise = rng.integers(0, 255, size=(320, 420, 3), dtype=np.uint8)
    cv2.imwrite(str(p_diff), noise)

    c_copy = ic.classify_image_pair(p_orig, p_copy)
    assert c_copy["label"] == "COPY"
    assert c_copy["independent_verification"] is False

    c_flip = ic.classify_image_pair(p_orig, p_flip)
    assert c_flip["label"] == "COPY"
    assert c_flip["mirrored"] is True

    c_same = ic.classify_image_pair(p_orig, p_persp)
    assert c_same["label"] == "SAME_SCENE"
    assert c_same["independent_verification"] is True

    c_diff = ic.classify_image_pair(p_orig, p_diff)
    assert c_diff["label"] == "DIFFERENT"
