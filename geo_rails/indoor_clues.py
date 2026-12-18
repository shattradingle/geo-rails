"""Deterministic indoor & structured-clue intelligence rails.

Adds three high-leverage OSINT rails inspired by Ezharjan/indoor-geolocator:
1. QR / barcode decoding & structured payload interpretation (EMVCo payment QR,
   SEPA EPC IBAN, Swiss QR-bill, UPI India, GS1 EAN/UPC country prefix, Wi-Fi
   with password redaction, ccTLD URLs)
2. Offline fixed-standards country intersection (plug types A-O, mains voltage &
   frequency, driving side, currency, emergency numbers, dial codes, ccTLDs)
3. COPY vs SAME_SCENE vs PARTIAL reverse-image classification so a re-upload or
   crop of the query photo is treated as provenance, never independent verification.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np

__all__ = [
    "COUNTRY_STANDARDS",
    "classify_image_pair",
    "decode_codes_from_image",
    "filter_countries_by_standards",
    "gs1_prefix_countries",
    "interpret_code_payload",
]

# Compact curated standards table: iso2 -> (name, plugs, volt, freq, drive, curr, emerg, dial)
COUNTRY_STANDARDS: dict[str, dict[str, Any]] = {
    "GB": {"name": "United Kingdom", "plugs": ("G",), "voltage": 230, "freq": 50, "drive": "left", "currency": "GBP", "emergency": ("999", "112"), "dial": "44"},
    "IE": {"name": "Ireland", "plugs": ("G",), "voltage": 230, "freq": 50, "drive": "left", "currency": "EUR", "emergency": ("999", "112"), "dial": "353"},
    "FR": {"name": "France", "plugs": ("C", "E"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "15", "17", "18"), "dial": "33"},
    "DE": {"name": "Germany", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "110"), "dial": "49"},
    "IT": {"name": "Italy", "plugs": ("C", "F", "L"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "113", "118"), "dial": "39"},
    "ES": {"name": "Spain", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "091"), "dial": "34"},
    "PT": {"name": "Portugal", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112",), "dial": "351"},
    "NL": {"name": "Netherlands", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112",), "dial": "31"},
    "BE": {"name": "Belgium", "plugs": ("C", "E"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "101"), "dial": "32"},
    "CH": {"name": "Switzerland", "plugs": ("C", "J"), "voltage": 230, "freq": 50, "drive": "right", "currency": "CHF", "emergency": ("112", "117", "144"), "dial": "41"},
    "AT": {"name": "Austria", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "133", "144"), "dial": "43"},
    "PL": {"name": "Poland", "plugs": ("C", "E"), "voltage": 230, "freq": 50, "drive": "right", "currency": "PLN", "emergency": ("112", "997", "999"), "dial": "48"},
    "CZ": {"name": "Czechia", "plugs": ("C", "E"), "voltage": 230, "freq": 50, "drive": "right", "currency": "CZK", "emergency": ("112", "158", "155"), "dial": "420"},
    "DK": {"name": "Denmark", "plugs": ("C", "E", "F", "K"), "voltage": 230, "freq": 50, "drive": "right", "currency": "DKK", "emergency": ("112",), "dial": "45"},
    "SE": {"name": "Sweden", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "SEK", "emergency": ("112",), "dial": "46"},
    "NO": {"name": "Norway", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "NOK", "emergency": ("112", "113"), "dial": "47"},
    "FI": {"name": "Finland", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112",), "dial": "358"},
    "EE": {"name": "Estonia", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112",), "dial": "372"},
    "LV": {"name": "Latvia", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112",), "dial": "371"},
    "LT": {"name": "Lithuania", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112",), "dial": "370"},
    "RU": {"name": "Russia", "plugs": ("C", "F"), "voltage": 220, "freq": 50, "drive": "right", "currency": "RUB", "emergency": ("112", "102", "103"), "dial": "7"},
    "UA": {"name": "Ukraine", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "UAH", "emergency": ("112", "102", "103"), "dial": "380"},
    "TR": {"name": "Turkey", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "TRY", "emergency": ("112",), "dial": "90"},
    "GR": {"name": "Greece", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "EUR", "emergency": ("112", "100"), "dial": "30"},
    "US": {"name": "United States", "plugs": ("A", "B"), "voltage": 120, "freq": 60, "drive": "right", "currency": "USD", "emergency": ("911",), "dial": "1"},
    "CA": {"name": "Canada", "plugs": ("A", "B"), "voltage": 120, "freq": 60, "drive": "right", "currency": "CAD", "emergency": ("911",), "dial": "1"},
    "MX": {"name": "Mexico", "plugs": ("A", "B"), "voltage": 127, "freq": 60, "drive": "right", "currency": "MXN", "emergency": ("911",), "dial": "52"},
    "BR": {"name": "Brazil", "plugs": ("C", "N"), "voltage": 127, "freq": 60, "drive": "right", "currency": "BRL", "emergency": ("190", "192", "193"), "dial": "55"},
    "AR": {"name": "Argentina", "plugs": ("C", "I"), "voltage": 220, "freq": 50, "drive": "right", "currency": "ARS", "emergency": ("911", "101"), "dial": "54"},
    "CL": {"name": "Chile", "plugs": ("C", "L"), "voltage": 220, "freq": 50, "drive": "right", "currency": "CLP", "emergency": ("133", "131"), "dial": "56"},
    "CO": {"name": "Colombia", "plugs": ("A", "B"), "voltage": 110, "freq": 60, "drive": "right", "currency": "COP", "emergency": ("123",), "dial": "57"},
    "JP": {"name": "Japan", "plugs": ("A", "B"), "voltage": 100, "freq": 50, "drive": "left", "currency": "JPY", "emergency": ("110", "119"), "dial": "81"},
    "KR": {"name": "South Korea", "plugs": ("C", "F"), "voltage": 220, "freq": 60, "drive": "right", "currency": "KRW", "emergency": ("112", "119"), "dial": "82"},
    "CN": {"name": "China", "plugs": ("A", "C", "I"), "voltage": 220, "freq": 50, "drive": "right", "currency": "CNY", "emergency": ("110", "120", "119"), "dial": "86"},
    "TW": {"name": "Taiwan", "plugs": ("A", "B"), "voltage": 110, "freq": 60, "drive": "right", "currency": "TWD", "emergency": ("110", "119"), "dial": "886"},
    "HK": {"name": "Hong Kong", "plugs": ("G",), "voltage": 220, "freq": 50, "drive": "left", "currency": "HKD", "emergency": ("999",), "dial": "852"},
    "SG": {"name": "Singapore", "plugs": ("G",), "voltage": 230, "freq": 50, "drive": "left", "currency": "SGD", "emergency": ("999", "995"), "dial": "65"},
    "MY": {"name": "Malaysia", "plugs": ("G",), "voltage": 240, "freq": 50, "drive": "left", "currency": "MYR", "emergency": ("999",), "dial": "60"},
    "TH": {"name": "Thailand", "plugs": ("A", "B", "C", "O"), "voltage": 230, "freq": 50, "drive": "left", "currency": "THB", "emergency": ("191", "1669"), "dial": "66"},
    "VN": {"name": "Vietnam", "plugs": ("A", "C", "F"), "voltage": 220, "freq": 50, "drive": "right", "currency": "VND", "emergency": ("113", "115"), "dial": "84"},
    "ID": {"name": "Indonesia", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "left", "currency": "IDR", "emergency": ("112", "110"), "dial": "62"},
    "IN": {"name": "India", "plugs": ("C", "D", "M"), "voltage": 230, "freq": 50, "drive": "left", "currency": "INR", "emergency": ("112", "100"), "dial": "91"},
    "AU": {"name": "Australia", "plugs": ("I",), "voltage": 230, "freq": 50, "drive": "left", "currency": "AUD", "emergency": ("000",), "dial": "61"},
    "NZ": {"name": "New Zealand", "plugs": ("I",), "voltage": 230, "freq": 50, "drive": "left", "currency": "NZD", "emergency": ("111",), "dial": "64"},
    "ZA": {"name": "South Africa", "plugs": ("C", "D", "M", "N"), "voltage": 230, "freq": 50, "drive": "left", "currency": "ZAR", "emergency": ("10111", "112"), "dial": "27"},
    "IL": {"name": "Israel", "plugs": ("C", "H"), "voltage": 230, "freq": 50, "drive": "right", "currency": "ILS", "emergency": ("100", "101"), "dial": "972"},
    "AE": {"name": "United Arab Emirates", "plugs": ("G",), "voltage": 230, "freq": 50, "drive": "right", "currency": "AED", "emergency": ("999",), "dial": "971"},
    "SA": {"name": "Saudi Arabia", "plugs": ("G",), "voltage": 230, "freq": 60, "drive": "right", "currency": "SAR", "emergency": ("999", "911"), "dial": "966"},
    "MT": {"name": "Malta", "plugs": ("G",), "voltage": 230, "freq": 50, "drive": "left", "currency": "EUR", "emergency": ("112",), "dial": "356"},
    "CY": {"name": "Cyprus", "plugs": ("G",), "voltage": 230, "freq": 50, "drive": "left", "currency": "EUR", "emergency": ("112", "199"), "dial": "357"},
    "IS": {"name": "Iceland", "plugs": ("C", "F"), "voltage": 230, "freq": 50, "drive": "right", "currency": "ISK", "emergency": ("112",), "dial": "354"},
}

_GS1_RANGES: tuple[tuple[int, int, tuple[str, ...]], ...] = (
    (0, 19, ("US", "CA")),
    (30, 39, ("US",)),
    (60, 139, ("US", "CA")),
    (300, 379, ("FR",)),
    (400, 440, ("DE",)),
    (450, 459, ("JP",)),
    (460, 469, ("RU",)),
    (471, 471, ("TW",)),
    (474, 474, ("EE",)),
    (475, 475, ("LV",)),
    (477, 477, ("LT",)),
    (482, 482, ("UA",)),
    (489, 489, ("HK",)),
    (490, 499, ("JP",)),
    (500, 509, ("GB",)),
    (520, 521, ("GR",)),
    (529, 529, ("CY",)),
    (535, 535, ("MT",)),
    (539, 539, ("IE",)),
    (540, 549, ("BE",)),
    (560, 560, ("PT",)),
    (569, 569, ("IS",)),
    (570, 579, ("DK",)),
    (590, 590, ("PL",)),
    (600, 601, ("ZA",)),
    (628, 628, ("SA",)),
    (629, 629, ("AE",)),
    (640, 649, ("FI",)),
    (690, 699, ("CN",)),
    (700, 709, ("NO",)),
    (729, 729, ("IL",)),
    (730, 739, ("SE",)),
    (750, 750, ("MX",)),
    (754, 755, ("CA",)),
    (760, 769, ("CH",)),
    (770, 771, ("CO",)),
    (779, 779, ("AR",)),
    (780, 780, ("CL",)),
    (789, 790, ("BR",)),
    (800, 839, ("IT",)),
    (840, 849, ("ES",)),
    (859, 859, ("CZ",)),
    (868, 869, ("TR",)),
    (870, 879, ("NL",)),
    (880, 880, ("KR",)),
    (885, 885, ("TH",)),
    (888, 888, ("SG",)),
    (890, 890, ("IN",)),
    (893, 893, ("VN",)),
    (899, 899, ("ID",)),
    (900, 919, ("AT",)),
    (930, 939, ("AU",)),
    (940, 949, ("NZ",)),
    (955, 955, ("MY",)),
)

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
    for lo, hi, countries in _GS1_RANGES:
        if lo <= prefix <= hi:
            return countries
    return ()


def _parse_emv_tlv(payload: str) -> dict[str, str]:
    tags: dict[str, str] = {}
    i, n = 0, len(payload)
    while i + 4 <= n:
        tag = payload[i : i + 2]
        length_str = payload[i + 2 : i + 4]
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
        cc = tlv.get("58", "").upper()
        city = tlv.get("60", "").strip()
        if len(cc) == 2 and cc.isalpha():
            return {
                "kind": "emv_payment_qr",
                "countries": [cc],
                "merchant_city": city or None,
                "currency_num": tlv.get("53"),
                "redacted_payload": f"EMVCo(cc={cc}, city={city or '?'})",
            }

    if raw.startswith("SPC\n0200") or raw.startswith("SPC\r\n0200"):
        return {
            "kind": "swiss_qr_bill",
            "countries": ["CH", "LI"],
            "redacted_payload": "Swiss QR-bill (redacted)",
        }

    if raw.startswith("BCD\n") or raw.startswith("BCD\r\n"):
        iban_m = _IBAN_RE.search(raw)
        countries = [iban_m.group(1)] if iban_m else []
        return {
            "kind": "sepa_epc_qr",
            "countries": countries,
            "redacted_payload": f"SEPA EPC QR (IBAN country={countries[0] if countries else '?'})",
        }

    if raw.lower().startswith("upi://"):
        return {
            "kind": "upi_payment_qr",
            "countries": ["IN"],
            "redacted_payload": "UPI QR (India, redacted)",
        }

    if raw.upper().startswith("WIFI:"):
        redacted = _WIFI_PASS_RE.sub(r"\1[REDACTED]", raw)
        ssid_m = re.search(r"S:([^;]*)", raw, re.IGNORECASE)
        return {
            "kind": "wifi_qr",
            "ssid": ssid_m.group(1) if ssid_m else None,
            "countries": [],
            "redacted_payload": redacted,
        }

    gs1 = gs1_prefix_countries(raw)
    if gs1:
        return {
            "kind": "gs1_barcode",
            "countries": list(gs1),
            "redacted_payload": re.sub(r"\D", "", raw),
        }

    tld_m = _CCTLD_RE.search(raw)
    if tld_m:
        tld = tld_m.group(1).upper()
        cc = "GB" if tld == "UK" else tld
        countries = [cc] if cc in COUNTRY_STANDARDS else []
        return {
            "kind": "url",
            "countries": countries,
            "tld": tld.lower(),
            "redacted_payload": raw[:120],
        }

    return {"kind": "text", "countries": [], "redacted_payload": raw[:120]}


def decode_codes_from_image(image_path: str | Path) -> list[dict[str, Any]]:
    """Detect and interpret QR codes from an image (normal + CLAHE-enhanced pass)."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image: {image_path}")
    detector = cv2.QRCodeDetector()
    found: list[str] = []
    variants = [img]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray)
    variants.append(clahe)
    for variant in variants:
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
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw = bf.knnMatch(d1, d2, k=2)
    good = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
    if len(good) < 8:
        return 0, 1.0
    src = np.float32([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    hmat, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if hmat is None or mask is None:
        return 0, 1.0
    inliers = int(mask.sum())
    # Check how close H is to a pure scale/translation (crop/re-upload) vs perspective shift.
    persp = float(abs(hmat[2, 0]) + abs(hmat[2, 1]))
    return inliers, persp


def classify_image_pair(
    query_path: str | Path, candidate_path: str | Path
) -> dict[str, Any]:
    """Classify a candidate hit as COPY, SAME_SCENE, PARTIAL or DIFFERENT.

    Crucial provenance gate: a COPY (same photograph, resized, re-encoded, cropped
    or mirrored) is provenance only and must NOT count as independent verification.
    """
    im_a = cv2.imread(str(query_path), cv2.IMREAD_GRAYSCALE)
    im_b = cv2.imread(str(candidate_path), cv2.IMREAD_GRAYSCALE)
    if im_a is None or im_b is None:
        raise ValueError("cannot read query or candidate image")

    ha = _dhash64(im_a)
    hb = _dhash64(im_b)
    hb_flip = _dhash64(cv2.flip(im_b, 1))
    d_norm = int(np.count_nonzero(ha != hb))
    d_flip = int(np.count_nonzero(ha != hb_flip))
    dhash_dist = min(d_norm, d_flip)
    mirrored = d_flip < d_norm

    if dhash_dist <= 8:
        return {
            "label": "COPY",
            "mirrored": mirrored,
            "dhash_dist": dhash_dist,
            "inliers": 0,
            "independent_verification": False,
        }

    b_use = cv2.flip(im_b, 1) if mirrored else im_b
    inliers, persp = _homography_metrics(im_a, b_use)
    if inliers >= 35 and persp < 1.5e-4:
        return {
            "label": "COPY",
            "mirrored": mirrored,
            "dhash_dist": dhash_dist,
            "inliers": inliers,
            "independent_verification": False,
        }
    if inliers >= 20:
        return {
            "label": "SAME_SCENE",
            "mirrored": mirrored,
            "dhash_dist": dhash_dist,
            "inliers": inliers,
            "independent_verification": True,
        }
    if inliers >= 10:
        return {
            "label": "PARTIAL",
            "mirrored": mirrored,
            "dhash_dist": dhash_dist,
            "inliers": inliers,
            "independent_verification": False,
        }
    return {
        "label": "DIFFERENT",
        "mirrored": mirrored,
        "dhash_dist": dhash_dist,
        "inliers": inliers,
        "independent_verification": False,
    }
