"""Legacy v1 OSM-cluster loop (superseded by ``geo_rails.detective.investigate``).

Retained for backward-compatible ``geo-rails loop`` CLI and direct imports:
intake -> OSM clusters -> Street View sweeps -> ranking -> refine.
"""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from . import cluster, match, sweep
from .geo_math import step_along_bearing
from .state import atomic_json, default_models_dir, default_work_dir

logger = logging.getLogger(__name__)
YOLO_ONNX = default_models_dir() / "yolo11n.onnx"


class LoopError(RuntimeError):
    """A loop stage produced nothing usable, so no honest pin exists."""


@dataclass(frozen=True)
class LoopCapture:
    label: str
    heading: int
    lat: float
    lon: float
    status: str
    path: str
    error: str | None = None


@dataclass(frozen=True)
class LoopResult:
    target: str
    bbox: tuple[float, float, float, float]
    anchor: str
    nearby: tuple[str, ...]
    radius_m: float
    endpoint: str
    query_latency_s: float
    clusters: tuple[cluster.ClusterPin, ...]
    captures: tuple[LoopCapture, ...]
    ranking: list[dict[str, object]]
    ocr_text: tuple[str, ...] = ()
    preprocess: str | None = None


def refine_points(
    pins: tuple[cluster.ClusterPin, ...], meters: float = 25.0
) -> list[tuple[str, float, float]]:
    """Top-3 pins plus +/-25 m along the road bearing, for sub-pin precision."""
    points: list[tuple[str, float, float]] = []
    for index, pin in enumerate(pins[:3], start=1):
        base = f"r{index:02d}_{pin.osm_id}"
        for sign, tag in ((1, "fwd"), (-1, "back")):
            lat, lon = step_along_bearing(
                pin.lat, pin.lon, pin.bearing_deg, sign * meters
            )
            points.append((f"{base}_{tag}", lat, lon))
    return points


def _auto_mask(target: Path, root: Path) -> tuple[Path, str | None]:
    """Mask a >15% person; a missing/broken YOLO model is a skip, not a failure."""
    try:
        import onnxruntime as ort

        from . import crops
    except ImportError as exc:
        logger.debug("YOLO unavailable, skipping auto-mask: %s", exc)
        return target, None
    if not YOLO_ONNX.is_file():
        logger.debug("YOLO model missing, skipping auto-mask: %s", YOLO_ONNX)
        return target, None
    image = crops.load_image(target)
    try:
        session = ort.InferenceSession(str(YOLO_ONNX), providers=["CPUExecutionProvider"])
        box = crops.detect_person(session, image)
    except (crops.DetectionError, OSError, RuntimeError, ValueError) as exc:
        logger.debug("YOLO person detection skipped: %s", exc)
        return target, None
    height, width = image.shape[:2]
    share = (box.width * box.height) / float(width * height)
    if share <= 0.15:
        return target, None
    masked = crops.mask_person(image, box)
    out = root / "pass0_masked.png"
    crops.save_png(out, masked)
    return out, f"person_mask area={share:.1%}"


def _intake(
    target: Path, root: Path, *, auto_mask: bool, run_ocr: bool
) -> tuple[Path, tuple[str, ...], str | None]:
    ocr_text: tuple[str, ...] = ()
    if run_ocr:
        from . import ocr_anchor

        ocr_text = tuple(line.text for line in ocr_anchor.ocr_image(target))
    if not auto_mask:
        return target, ocr_text, None
    masked, note = _auto_mask(target, root)
    return masked, ocr_text, note


def _cluster_points(
    pins: tuple[cluster.ClusterPin, ...], refined: list[tuple[str, float, float]]
) -> list[tuple[str, float, float]]:
    points = [
        (f"c{index:02d}_{pin.osm_id}", pin.lat, pin.lon)
        for index, pin in enumerate(pins, start=1)
    ]
    return points + refined


def _winner_pins(
    ranking: list[dict[str, object]],
    captures: list[LoopCapture],
    pins: tuple[cluster.ClusterPin, ...],
) -> tuple[cluster.ClusterPin, ...]:
    """Map post-rank top-3 visual winners back to their OSM pins."""
    by_path = {cap.path: cap for cap in captures if cap.status == "ok"}
    by_label = {f"c{i:02d}_{p.osm_id}": p for i, p in enumerate(pins, start=1)}
    winners: list[cluster.ClusterPin] = []
    seen: set[str] = set()
    for entry in ranking:
        cap = by_path.get(str(entry.get("path") or ""))
        if cap is None or cap.label in seen:
            continue
        pin = by_label.get(cap.label)
        if pin is None:
            continue
        winners.append(pin)
        seen.add(cap.label)
        if len(winners) >= 3:
            break
    return tuple(winners)


def _captures(pins: tuple[sweep.SweepPin, ...]) -> list[LoopCapture]:
    return [
        LoopCapture(pin.label, shot.heading, pin.lat, pin.lon, shot.status, shot.path, shot.error)
        for pin in pins
        for shot in pin.shots
    ]


def _sweep(points: list[tuple[str, float, float]], headings: tuple[int, ...],
           root: Path, timeout: float) -> list[LoopCapture]:
    captures = _captures(sweep.capture_pins_sweep(points, headings, root, timeout_ms=int(timeout * 1000)))
    if not any(cap.status == "ok" for cap in captures):
        raise LoopError("no Street View heading captured; cannot rank")
    return captures


def _rank(target: Path, captures: list[LoopCapture], *, match_timeout: float,
          matcher: str) -> list[dict[str, object]]:
    paths = [cap.path for cap in captures if cap.status == "ok"]
    return match.rank_candidates(target, paths, timeout=match_timeout, matcher=matcher)


def run_loop(
    target: str | os.PathLike[str],
    bbox: tuple[float, float, float, float],
    anchor_tag: cluster.Tag,
    nearby_tags: list[cluster.Nearby],
    radius_m: float = 50.0,
    limit: int = 10,
    headings: tuple[int, ...] = sweep.DEFAULT_HEADINGS,
    out_dir: str | os.PathLike[str] | None = None,
    *,
    refine: bool = False,
    auto_mask: bool = False,
    run_ocr: bool = False,
    timeout: float = 90.0,
    match_timeout: float = 300.0,
    matcher: str = "lightglue",
    fetch: cluster.Fetch = cluster.http_fetch,
) -> dict[str, object]:
    target_path = Path(target)
    if not target_path.is_file():
        raise LoopError(f"target image missing: {target_path}")
    if not 1 <= limit <= 20:
        raise LoopError("limit must be in 1..20")
    root = Path(out_dir or default_work_dir("loop"))
    rank_target, ocr_text, preprocess = _intake(
        target_path, root, auto_mask=auto_mask, run_ocr=run_ocr
    )
    reply = cluster.fetch_cluster(
        bbox, anchor_tag, nearby_tags, radius_m, limit, timeout=timeout, fetch=fetch
    )
    if not reply.pins:
        raise LoopError("clusters returned no pins; loosen the nearby radii")
    captures = _sweep(_cluster_points(reply.pins, []), headings, root / "sweep", timeout)
    ranking = _rank(rank_target, captures, match_timeout=match_timeout, matcher=matcher)
    if refine:
        winners = _winner_pins(ranking, captures, reply.pins)
        if winners:
            captures += _sweep(refine_points(winners), headings, root / "sweep_refine", timeout)
            ranking = _rank(rank_target, captures, match_timeout=match_timeout, matcher=matcher)
    result = LoopResult(
        str(target_path), bbox, f"{anchor_tag.key}={anchor_tag.value or '*'}",
        tuple(
            f"{n.tag.key}={n.tag.value or '*'}:"
            f"{radius_m if n.radius_m is None else n.radius_m:g}"
            for n in nearby_tags
        ),
        radius_m, reply.endpoint, reply.latency_s, reply.pins,
        tuple(captures), ranking, ocr_text, preprocess,
    )
    payload = asdict(result)
    atomic_json(root / "loop.json", payload)
    return payload
