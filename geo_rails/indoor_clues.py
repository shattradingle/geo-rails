"""Deterministic indoor & structured-clue intelligence rails."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ._standards_data import COUNTRY_STANDARDS, GS1_RANGES

__all__ = [
    "COUNTRY_STANDARDS",
    "classify_image_pair",
    "decode_codes_from_image",
    "filter_countries_by_standards",
    "gs1_prefix_countries",
    "interpret_code_payload",
]

_CCTLD_RE = re.compile(r"https?://[^/\s]+\.([a-z]{2})(?:[:/\s]|$)", re.IGNORECASE)
_WIFI_PASS_RE = re.compile(r"(P:)([^;]*)", re.IGNORECASE)
_IBAN_RE = re.compile(r"\b([A-Z]{2})\d{2}[A-Z0-9]{10,30}\b")


def gs1_prefix_countries(code: str) -> tuple[str, ...]:
    """Map an EAN-13 / GTIN-13 / UPC-A numeric barcode to its GS1 registration country."""
    digits = re.sub(r"\D", "", code)
    if len(digits) == 12:
        digits = "0" + digits
    if len(digits) != 13:
        return ()
    prefix = int(digits[:3])
    for lo, hi, countries in GS1_RANGES:
        if lo <= prefix <= hi:
            return countries
    return ()


def _parse_emv_tlv(payload: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    i, n = 0, len(payload)
    while i + 4 <= n:
        tag, length_str = payload[i : i + 2], payload[i + 2 : i + 4]
        if not (tag.isdigit() and length_str.isdigit()):
            break
        length = int(length_str)
        val = payload[i + 4 : i + 4 + length]
        if len(val) != length:
            break
        tags[tag] = val
        i += 4 + length
    return tags


def interpret_code_payload(payload: str) -> dict[str, Any]:
    """Classify and extract geographic signals from a decoded QR/barcode string."""
    raw = payload.strip()
    if not raw:
        return {"kind": "empty", "countries": [], "redacted_payload": ""}
    if raw.startswith("000201"):
        tlv = _parse_emv_tlv(raw)
        cc, city = tlv.get("58", "").upper(), tlv.get("60", "").strip()
        if len(cc) == 2 and cc.isalpha():
            return {
                "kind": "emv_payment_qr", "countries": [cc],
                "merchant_city": city or None, "currency_num": tlv.get("53"),
                "redacted_payload": f"EMVCo(cc={cc}, city={city or '?'})",
            }
    if raw.startswith(("SPC\n0200", "SPC\r\n0200")):
        return {"kind": "swiss_qr_bill", "countries": ["CH", "LI"], "redacted_payload": "Swiss QR-bill (redacted)"}
    if raw.startswith(("BCD\n", "BCD\r\n")):
        iban_m = _IBAN_RE.search(raw)
        countries = [iban_m.group(1)] if iban_m else []
        return {
            "kind": "sepa_epc_qr", "countries": countries,
            "redacted_payload": f"SEPA EPC QR (IBAN country={countries[0] if countries else '?'})",
        }
    if raw.lower().startswith("upi://"):
        return {"kind": "upi_payment_qr", "countries": ["IN"], "redacted_payload": "UPI QR (India, redacted)"}
    if raw.upper().startswith("WIFI:"):
        ssid_m = re.search(r"S:([^;]*)", raw, re.IGNORECASE)
        return {
            "kind": "wifi_qr", "ssid": ssid_m.group(1) if ssid_m else None,
            "countries": [], "redacted_payload": _WIFI_PASS_RE.sub(r"\1[REDACTED]", raw),
        }
    gs1 = gs1_prefix_countries(raw)
    if gs1:
        return {"kind": "gs1_barcode", "countries": list(gs1), "redacted_payload": re.sub(r"\D", "", raw)}
    tld_m = _CCTLD_RE.search(raw)
    if tld_m:
        tld = tld_m.group(1).upper()
        cc = "GB" if tld == "UK" else tld
        return {
            "kind": "url", "countries": [cc] if cc in COUNTRY_STANDARDS else [],
            "tld": tld.lower(), "redacted_payload": raw[:120],
        }
    return {"kind": "text", "countries": [], "redacted_payload": raw[:120]}


def decode_codes_from_image(image_path: str | Path) -> list[dict[str, Any]]:
    """Detect and interpret QR codes from an image (normal + CLAHE-enhanced pass)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {image_path}")
    if min(img.shape[:2]) < 16:
        return []
    detector = cv2.QRCodeDetector()
    found: list[str] = []
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    for variant in (img, clahe):
        ok, decoded_info, _pts, _ = detector.detectAndDecodeMulti(variant)
        if ok and decoded_info:
            for item in decoded_info:
                if item and item not in found:
                    found.append(item)
        if not found:
            single, _, _ = detector.detectAndDecode(variant)
            if single and single not in found:
                found.append(single)
    return [interpret_code_payload(text) for text in found]


def filter_countries_by_standards(
    *,
    plug: str | None = None,
    voltage: int | None = None,
    frequency_hz: int | None = None,
    drive_side: str | None = None,
    currency: str | None = None,
    emergency: str | None = None,
    dial_code: str | None = None,
) -> list[dict[str, Any]]:
    """Intersect fixed infrastructure standards offline to narrow candidate countries."""
    plug_norm = plug.strip().upper() if plug else None
    drive_norm = drive_side.strip().lower() if drive_side else None
    curr_norm = currency.strip().upper() if currency else None
    emerg_norm = emergency.strip() if emergency else None
    dial_norm = dial_code.strip().lstrip("+") if dial_code else None
    matches: list[dict[str, Any]] = []
    for iso2, meta in sorted(COUNTRY_STANDARDS.items()):
        if plug_norm and plug_norm not in meta["plugs"]:
            continue
        if voltage is not None and abs(int(meta["voltage"]) - int(voltage)) > 15:
            continue
        if frequency_hz is not None and int(meta["freq"]) != int(frequency_hz):
            continue
        if drive_norm and meta["drive"] != drive_norm:
            continue
        if curr_norm and meta["currency"] != curr_norm:
            continue
        if emerg_norm and emerg_norm not in meta["emergency"]:
            continue
        if dial_norm and meta["dial"] != dial_norm:
            continue
        matches.append({"iso2": iso2, **meta})
    return matches


def _dhash64(gray: np.ndarray) -> np.ndarray:
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).ravel()


def _homography_metrics(gray_a: np.ndarray, gray_b: np.ndarray) -> tuple[int, float]:
    orb = cv2.ORB_create(nfeatures=800)
    k1, d1 = orb.detectAndCompute(gray_a, None)
    k2, d2 = orb.detectAndCompute(gray_b, None)
    if d1 is None or d2 is None or len(k1) < 8 or len(k2) < 8:
        return 0, 1.0
    raw = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
    good = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 8:
        return 0, 1.0
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    hmat, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if hmat is None or mask is None:
        return 0, 1.0
    return int(mask.sum()), float(abs(hmat[2, 0]) + abs(hmat[2, 1]))


def classify_image_pair(
    query_path: str | Path, candidate_path: str | Path
) -> dict[str, Any]:
    """Classify a candidate hit as COPY, SAME_SCENE, PARTIAL or DIFFERENT."""
    im_a = cv2.imread(str(query_path), cv2.IMREAD_GRAYSCALE)
    im_b = cv2.imread(str(candidate_path), cv2.IMREAD_GRAYSCALE)
    if im_a is None or im_b is None:
        raise ValueError("cannot read query or candidate image")
    ha, hb = _dhash64(im_a), _dhash64(im_b)
    d_norm = int(np.count_nonzero(ha != hb))
    d_flip = int(np.count_nonzero(ha != _dhash64(cv2.flip(im_b, 1))))
    dhash_dist, mirrored = min(d_norm, d_flip), d_flip < d_norm
    if dhash_dist <= 8:
        return {"label": "COPY", "mirrored": mirrored, "dhash_dist": dhash_dist, "inliers": 0, "independent_verification": False}
    inliers, persp = _homography_metrics(im_a, cv2.flip(im_b, 1) if mirrored else im_b)
    if inliers >= 35 and persp < 1.5e-4:
        return {"label": "COPY", "mirrored": mirrored, "dhash_dist": dhash_dist, "inliers": inliers, "independent_verification": False}
    if inliers >= 20:
        return {"label": "SAME_SCENE", "mirrored": mirrored, "dhash_dist": dhash_dist, "inliers": inliers, "independent_verification": True}
    label = "PARTIAL" if inliers >= 10 else "DIFFERENT"
    return {"label": label, "mirrored": mirrored, "dhash_dist": dhash_dist, "inliers": inliers, "independent_verification": False}
