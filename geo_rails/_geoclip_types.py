"""Typed boundary objects for GeoCLIP worker JSON and hotspot results."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Prediction:
    lat: float
    lon: float
    probability: float

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class Hotspot:
    lat: float
    lon: float
    probability: float
    count: int
    bbox: tuple[float, float, float, float]
    top_points: tuple[Prediction, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GeoClipResult:
    image: str
    backend: str
    latency_s: float
    predictions: tuple[Prediction, ...]
    hotspots: tuple[Hotspot, ...]

    def to_dict(self) -> dict[str, object]:
        doc = asdict(self)
        doc["latency_s"] = round(self.latency_s, 2)
        return doc


def _number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} is not numeric: {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite")
    return float(value)


def _prediction(item: object) -> Prediction:
    if not isinstance(item, dict):
        raise TypeError("prediction is not an object")
    lat = _number(item.get("lat"), "lat")
    lon = _number(item.get("lon"), "lon")
    prob = _number(item.get("probability"), "probability")
    if not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise ValueError(f"prediction coordinate out of range: {lat},{lon}")
    return Prediction(lat, lon, prob)


def _hotspot(item: object) -> Hotspot:
    if not isinstance(item, dict):
        raise TypeError("hotspot is not an object")
    raw_bbox = item.get("bbox")
    raw_points = item.get("top_points")
    if not isinstance(raw_bbox, list) or len(raw_bbox) != 4:
        raise ValueError("hotspot bbox must be four numbers")
    if not isinstance(raw_points, list):
        raise TypeError("hotspot top_points is not a list")
    count = item.get("count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"hotspot count invalid: {count!r}")
    bbox = tuple(_number(v, "bbox") for v in raw_bbox)
    return Hotspot(
        lat=_number(item.get("lat"), "lat"),
        lon=_number(item.get("lon"), "lon"),
        probability=_number(item.get("probability"), "probability"),
        count=count,
        bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
        top_points=tuple(_prediction(p) for p in raw_points),
    )


def parse_worker_payload(payload: object) -> GeoClipResult:
    """Typed boundary parse; never guess at malformed worker output."""
    if not isinstance(payload, dict):
        raise TypeError("geoclip payload is not an object")
    image = payload.get("image")
    if not isinstance(image, str) or not image.strip():
        raise ValueError("geoclip payload has no image path")
    raw_preds, raw_hotspots = payload.get("predictions"), payload.get("hotspots")
    if not isinstance(raw_preds, list) or not raw_preds:
        raise ValueError("geoclip payload has no predictions")
    if not isinstance(raw_hotspots, list):
        raise TypeError("geoclip payload hotspots is not a list")
    return GeoClipResult(
        image=image,
        backend=str(payload.get("backend", "aidet-subprocess")),
        latency_s=_number(payload.get("latency_s", 0.0), "latency_s"),
        predictions=tuple(_prediction(item) for item in raw_preds),
        hotspots=tuple(_hotspot(item) for item in raw_hotspots),
    )


def _pair(item: object, index: int) -> tuple[float, float]:
    from collections.abc import Iterable

    if isinstance(item, str | bytes) or not isinstance(item, Iterable):
        raise TypeError(f"coord {index} is not a (lat, lon) pair: {item!r}")
    values = tuple(item)
    if len(values) != 2:
        raise ValueError(f"coord {index} must hold exactly 2 values, got {len(values)}")
    lat = _number(values[0], f"coord {index} latitude")
    lon = _number(values[1], f"coord {index} longitude")
    if not -90.0 <= lat <= 90.0:
        raise ValueError(f"coord {index} latitude out of range: {lat}")
    if not -180.0 <= lon <= 180.0:
        raise ValueError(f"coord {index} longitude out of range: {lon}")
    return lat, lon


def coord_pairs(coords: object) -> tuple[tuple[float, float], ...]:
    """Typed boundary parse of candidate coordinates; reject gaps and bad ranges."""
    from collections.abc import Iterable

    if isinstance(coords, str | bytes) or not isinstance(coords, Iterable):
        raise TypeError("coords must be a sequence of (lat, lon) pairs")
    items = tuple(coords)
    return tuple(_pair(item, index) for index, item in enumerate(items))


def parse_score_payload(payload: object, expected: int) -> list[float]:
    """Typed parse of a geoclip_score reply: one finite score per coordinate."""
    if not isinstance(payload, dict):
        raise TypeError("geoclip score payload is not an object")
    raw = payload.get("scores")
    if not isinstance(raw, list):
        raise TypeError("geoclip score payload has no scores list")
    if len(raw) != expected:
        raise ValueError(f"geoclip score count {len(raw)} != {expected} coordinates")
    return [_number(value, f"score[{index}]") for index, value in enumerate(raw)]


def parse_worker_output(stdout: str) -> GeoClipResult:
    lines = [line for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("geoclip worker printed nothing")
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        raise ValueError(f"geoclip worker output not JSON: {exc}") from exc
    return parse_worker_payload(payload)
