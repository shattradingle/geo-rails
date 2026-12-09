"""OCR a photo, extract deterministic clues, and anchor them on Nominatim.

Image I/O, OCR backends and HTTP stay at the edges; clue parsing is delegated to
ocr_clues.  Anchor pins are candidate hypotheses with a rank, never a verdict.
"""

from __future__ import annotations

import json
import logging
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import requests
from PIL import Image, ImageOps

from ._ocr_clues import ClueBundle, extract_clues
from ._ocr_noise import filter_ocr_lines

logger = logging.getLogger(__name__)

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
USER_AGENT = "geo-rails/1.0"
TESSERACT = "/usr/bin/tesseract"
OCR_BACKEND_ERRORS = (ImportError, OSError, RuntimeError, ValueError)


class OcrError(RuntimeError):
    """The image or every OCR backend failed."""


class ResolveError(RuntimeError):
    """Nominatim could not answer (HTTP, JSON or schema failure)."""


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]
    pass_name: str


@dataclass(frozen=True)
class AnchorPin:
    query: str
    lat: float
    lon: float
    display_name: str
    bbox: tuple[float, float, float, float] | None
    country_code: str
    score: float

    def to_dict(self) -> dict[str, object]:
        doc = asdict(self)
        doc["bbox"] = list(self.bbox) if self.bbox else None
        return doc


def _open_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as raw:
            return ImageOps.exif_transpose(raw).convert("RGB")
    except OSError as exc:
        raise OcrError(f"cannot read image {path}: {exc}") from exc


def _enhanced(im: Image.Image, scale: float) -> Image.Image:
    import cv2
    import numpy as np

    size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
    big = im.resize(size, Image.LANCZOS)
    gray = np.array(big.convert("L"))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return Image.fromarray(clahe.apply(gray)).convert("RGB")


@lru_cache(maxsize=1)
def _rapid_engine() -> object:
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _rapid_rows(im: Image.Image) -> list[OcrLine]:
    import numpy as np

    try:
        result, _ = _rapid_engine()(np.array(im.convert("RGB"))[:, :, ::-1])
    except OCR_BACKEND_ERRORS as exc:
        raise OcrError(f"rapidocr failed: {exc}") from exc
    rows: list[OcrLine] = []
    for item in result or []:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            raise OcrError(f"rapidocr returned a malformed row: {item!r}")
        box, text, conf = item[0], item[1], item[2]
        if not isinstance(box, (list, tuple)) or not box:
            raise OcrError(f"rapidocr returned a malformed box: {box!r}")
        xs = [float(point[0]) for point in box]
        ys = [float(point[1]) for point in box]
        clean = str(text).strip()
        if clean:
            rows.append(
                OcrLine(
                    clean,
                    round(float(conf), 3),
                    (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))),
                    "rapid",
                )
            )
    return rows


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _merge(found: list[OcrLine], rows: list[OcrLine], ox: int, oy: int, scale: float) -> None:
    for row in rows:
        box = tuple(int(v / scale) + off for v, off in zip(row.box, (ox, oy, ox, oy), strict=True))
        new = OcrLine(row.text, row.confidence, box, row.pass_name)
        for index, old in enumerate(found):
            if _iou(old.box, box) <= 0.4:
                continue
            better = new.confidence > old.confidence + 0.05
            longer = len(new.text) > len(old.text) and new.confidence >= old.confidence - 0.1
            if better or longer:
                found[index] = new
            break
        else:
            found.append(new)


def _rapid_multiscale(im: Image.Image, include_crops: bool) -> list[OcrLine]:
    found: list[OcrLine] = []
    _merge(found, _rapid_rows(im), 0, 0, 1.0)
    _merge(found, _rapid_rows(_enhanced(im, 2.0)), 0, 0, 2.0)
    # Crops only pay off on photos where signs are large enough to survive a split.
    if include_crops and im.height >= 400:
        half = im.height // 2
        for top in (0, half):
            crop = im.crop((0, top, im.width, min(im.height, top + half + 40)))
            _merge(found, _rapid_rows(_enhanced(crop, 2.0)), 0, top, 2.0)
    found.sort(key=lambda line: (-line.confidence, line.box[1], line.box[0]))
    # Keep the full line over a short overlapping fragment from another pass.
    return [
        line for line in found
        if not any(line.text != other.text and len(other.text) > len(line.text)
                   and line.text.upper() in other.text.upper() for other in found)
    ]


def _tesseract(im: Image.Image) -> list[OcrLine]:
    with tempfile.NamedTemporaryFile(prefix="geo_ocr_", suffix=".png", delete=False) as handle:
        path = Path(handle.name)
    try:
        im.save(path)
        try:
            proc = subprocess.run(
                [TESSERACT, str(path), "stdout", "--psm", "11"],
                capture_output=True, text=True, timeout=30, check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise OcrError(f"tesseract failed: {exc}") from exc
        if proc.returncode != 0:
            raise OcrError(f"tesseract exit {proc.returncode}: {proc.stderr.strip()}")
        return [
            OcrLine(line.strip(), 0.0, (0, 0, 0, 0), "tesseract")
            for line in proc.stdout.splitlines()
            if line.strip()
        ]
    finally:
        path.unlink(missing_ok=True)


def ocr_image(image_path: str | Path, *, include_crops: bool = True) -> tuple[OcrLine, ...]:
    """Multi-scale rapidocr, with tesseract as a real fallback, not a silent one."""
    im = _open_image(Path(image_path))
    primary: list[OcrLine] = []
    rapid_error: Exception | None = None
    try:
        primary = _rapid_multiscale(im, include_crops)
    # rapidocr wraps onnxruntime failures inconsistently, so the concrete set of
    # decode/loader errors is caught rather than all of Exception.
    except (ImportError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.debug("rapidocr failed, trying tesseract: %s", exc)
        rapid_error = exc
    if primary:
        return tuple(primary)
    try:
        fallback = _tesseract(_enhanced(im, 2.0))
    except OcrError as fallback_exc:
        if rapid_error is not None:
            raise rapid_error from fallback_exc
        raise
    return tuple(fallback)


def _rank_countries(priors: Mapping[str, float] | None, max_countries: int) -> str | None:
    if not priors:
        return None
    ranked = sorted(priors.items(), key=lambda item: (-item[1], item[0]))
    codes = [code.lower() for code, score in ranked[:max_countries] if len(code) == 2 and score >= 0.3]
    return ",".join(codes) or None


def _float(value: object, name: str, limit: float = 180.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ResolveError(f"Nominatim {name} is not numeric: {value!r}")
    try:
        number = float(value)
    except ValueError as exc:
        raise ResolveError(f"Nominatim {name} is not numeric: {value!r}") from exc
    if not -limit <= number <= limit:
        raise ResolveError(f"Nominatim {name} out of range: {number}")
    return number


def _parse_pin(item: object, query: str, score: float) -> AnchorPin:
    if not isinstance(item, dict):
        raise ResolveError("Nominatim result is not an object")
    lat, lon = _float(item.get("lat"), "lat", 90.0), _float(item.get("lon"), "lon")
    name = item.get("display_name")
    if not isinstance(name, str):
        raise ResolveError("Nominatim result has no display_name")
    country = item.get("country_code")
    raw_bbox = item.get("bbox")
    bbox: tuple[float, float, float, float] | None = None
    if isinstance(raw_bbox, list) and len(raw_bbox) == 4:
        bbox = tuple(_float(v, "bbox") for v in raw_bbox)  # type: ignore[assignment]
    return AnchorPin(
        query, lat, lon, name, bbox,
        country.lower() if isinstance(country, str) else "", score,
    )


def _search(session: requests.Session, query: str, countrycodes: str | None, timeout: float) -> list[object]:
    params: dict[str, object] = {"format": "jsonv2", "q": query, "limit": 5}
    if countrycodes:
        params["countrycodes"] = countrycodes
    try:
        response = session.get(
            NOMINATIM_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=timeout
        )
    except requests.RequestException as exc:
        raise ResolveError(f"Nominatim request failed for {query!r}: {exc}") from exc
    if response.status_code != 200:
        raise ResolveError(f"Nominatim HTTP {response.status_code} for {query!r}")
    try:
        payload = response.json()
    except (ValueError, json.JSONDecodeError) as exc:
        raise ResolveError(f"Nominatim returned non-JSON for {query!r}: {exc}") from exc
    if not isinstance(payload, list):
        raise ResolveError(f"Nominatim returned a non-list for {query!r}")
    return payload


def _search_with_fallback(client: requests.Session, query: str, codes: str | None, timeout: float, options: Sequence[str], failures: list[str]) -> tuple[list[object], str, int]:
    for rank, candidate in enumerate((query, *options)):
        try:
            items = _search(client, candidate, codes, timeout)
        except ResolveError as exc:
            failures.append(str(exc))
            continue
        if items:
            return items, candidate, rank
    return [], query, 0


def resolve_pins(
    queries: Sequence[str],
    country_priors: Mapping[str, float] | None = None,
    *,
    session: requests.Session | None = None,
    timeout: float = 10.0,
    max_countries: int = 3,
    fallbacks: Mapping[str, Sequence[str]] | None = None,
) -> tuple[AnchorPin, ...]:
    """Resolve ranked queries; zero hits trigger a cheaper fallback query."""
    if not queries:
        return ()
    client = session or requests.Session()
    codes = _rank_countries(country_priors, max_countries)
    pins: list[AnchorPin] = []
    failures: list[str] = []
    fallback_map = fallbacks or {}
    try:
        for index, query in enumerate(queries):
            items, used_query, fallback_rank = _search_with_fallback(
                client, query, codes, timeout, fallback_map.get(query, ()), failures
            )
            if not items and not fallback_map.get(query):
                continue
            query_score = (1.0 / (index + 1)) / (1.0 + 0.5 * fallback_rank)
            for rank, item in enumerate(items):
                try:
                    pins.append(_parse_pin(item, used_query, query_score / (rank + 1)))
                except ResolveError as exc:
                    failures.append(str(exc))
    finally:
        if session is None:
            client.close()
    if not pins and failures:
        raise ResolveError("all Nominatim queries failed: " + "; ".join(failures))
    pins.sort(key=lambda pin: (-pin.score, pin.query, pin.lat, pin.lon))
    return tuple(pins)


def extract_and_resolve(
    image_path: str | Path,
    resolve_nominatim: bool = True,
    max_queries: int = 5,
    session: requests.Session | None = None,
    *,
    city_hint: str | None = None,
    country_hint: str | None = None,
) -> dict[str, object]:
    """Top-level intake: image -> lines -> clues -> ranked pins."""
    if max_queries < 0:
        raise ValueError("max_queries must be non-negative")
    texts, dropped = filter_ocr_lines([row.text for row in ocr_image(image_path)])
    bundle: ClueBundle = extract_clues(
        texts, city_hint=city_hint, country_hint=country_hint
    )
    queries = list(bundle.queries[:max_queries])
    fallbacks = {q: [i for i in bundle.fallbacks.get(q, ()) if i] for q in queries}
    pins: tuple[AnchorPin, ...] = ()
    if resolve_nominatim and queries:
        pins = resolve_pins(
            queries, bundle.country_priors, session=session, fallbacks=fallbacks
        )
    return {
        "lines": texts,
        "dropped_noise": dropped,
        "movable_lines": list(bundle.movable_lines),
        "clues": [clue.to_dict() for clue in bundle.clues],
        "country_priors": bundle.country_priors,
        "queries": queries,
        "fallbacks": {key: list(value) for key, value in fallbacks.items() if value},
        "pins": [pin.to_dict() for pin in pins],
    }
