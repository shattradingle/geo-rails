"""Persistent foreground-masked interior/room/car fingerprinting across clips."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import crops
from ._aidet_client import call_aidet

DEFAULT_STORE = Path(
    os.environ.get(
        "GEO_RAILS_ROOMPRINTS_PATH",
        str(Path.home() / ".config/geo_rails/roomprints.json"),
    )
).expanduser()
DINO_THRESHOLD = 0.84
LAYOUT_THRESHOLD = 0.86
SCENE_PREFIXES = {
    "car": "Car",
    "hotel": "Hotel",
    "cafe": "Cafe",
    "elevator": "Elevator",
    "corridor": "Corridor",
    "screen": "Screen",
}


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False)
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def _mask_foreground(img_bgr: np.ndarray, person_box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Inpaint person box if provided so clothing/face never skews the room fingerprint."""
    if person_box is None:
        return img_bgr
    h, w = img_bgr.shape[:2]
    bbox = crops.BBox(*person_box).clamped(w, h)
    if bbox.width < 8 or bbox.height < 8:
        return img_bgr
    return crops.mask_person(img_bgr, bbox, pad=10)


def layout_descriptor(img_bgr: np.ndarray) -> np.ndarray:
    """Offline 4x4 HSV + edge-orientation room layout descriptor (unit L2)."""
    small = cv2.resize(img_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = ((np.arctan2(gy, gx) + np.pi) * (4.0 / (2.0 * np.pi))).astype(np.int32) % 4
    feats: list[float] = []
    for r in range(4):
        for c in range(4):
            y0, y1, x0, x1 = r * 32, (r + 1) * 32, c * 32, (c + 1) * 32
            cell_hsv = hsv[y0:y1, x0:x1]
            # Weight room edges higher than center selfie corridor.
            wt = 1.4 if r in (0, 3) or c in (0, 3) else 0.7
            feats.extend((cell_hsv.mean(axis=(0, 1)) / np.array([180.0, 255.0, 255.0]) * wt).tolist())
            cell_ang = ang[y0:y1, x0:x1]
            cell_mag = mag[y0:y1, x0:x1]
            for b in range(4):
                feats.append(float(cell_mag[cell_ang == b].mean() if np.any(cell_ang == b) else 0.0) / 255.0 * wt)
    vec = np.asarray(feats, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-8)


def _dinov2_vector(img_bgr: np.ndarray) -> np.ndarray | None:
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        tmp = Path(tf.name)
    try:
        crops.save_png(tmp, img_bgr)
        reply = call_aidet("vpr", {"backend": "dinov2", "images": [str(tmp)]}, timeout=45.0)
    finally:
        tmp.unlink(missing_ok=True)
    if not reply or not isinstance(reply.get("vectors"), list) or not reply["vectors"]:
        return None
    raw = reply["vectors"][0]
    if not isinstance(raw, Sequence):
        return None
    vec = np.asarray(raw, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if vec.ndim == 1 and norm > 1e-8 and np.all(np.isfinite(vec)) else None


def compute_scene_vector(
    image_path: str | Path,
    *,
    person_box: tuple[int, int, int, int] | None = None,
    embed_fn: Callable[[np.ndarray], tuple[str, np.ndarray]] | None = None,
    use_daemon: bool = True,
) -> tuple[str, np.ndarray]:
    """Return `(backend, unit_vector)` for the foreground-masked room/interior."""
    img = crops.load_image(image_path)
    bg = _mask_foreground(img, person_box)
    if embed_fn is not None:
        backend, vec = embed_fn(bg)
        arr = np.asarray(vec, dtype=np.float32)
        return backend, arr / max(float(np.linalg.norm(arr)), 1e-8)
    if use_daemon:
        dino = _dinov2_vector(bg)
        if dino is not None:
            return "dinov2", dino
    return "layout-v1", layout_descriptor(bg)


def _next_scene_label(existing_labels: set[str], scene_hint: str) -> str:
    prefix = SCENE_PREFIXES.get(scene_hint.lower(), "Room")
    for idx in range(1, 200):
        suffix = chr(ord("A") + idx - 1) if idx <= 26 else str(idx)
        candidate = f"{prefix} {suffix}"
        if candidate not in existing_labels:
            return candidate
    return f"{prefix} {len(existing_labels) + 1}"


def _load_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"subjects": {}}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("subjects"), dict):
        return {"subjects": {}}
    return raw


def _cosine(a: np.ndarray, b: Sequence[float]) -> float:
    b_arr = np.asarray(b, dtype=np.float32)
    if a.shape != b_arr.shape:
        return -1.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b_arr))
    return float(np.dot(a, b_arr) / denom) if denom > 1e-8 else -1.0


def match_or_register_scene(
    store_path: str | Path,
    subject_id: str,
    image_path: str | Path,
    *,
    scene_hint: str = "room",
    person_box: tuple[int, int, int, int] | None = None,
    clues: dict[str, Any] | None = None,
    embed_fn: Callable[[np.ndarray], tuple[str, np.ndarray]] | None = None,
    use_daemon: bool = False,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Match masked interior against prior rooms/cars/hotels or mint next Room/Car label."""
    subj = subject_id.strip() or "default"
    backend, vec = compute_scene_vector(
        image_path, person_box=person_box, embed_fn=embed_fn, use_daemon=use_daemon,
    )
    cutoff = threshold if threshold is not None else (DINO_THRESHOLD if backend == "dinov2" else LAYOUT_THRESHOLD)
    store_file = Path(store_path).expanduser()
    store = _load_store(store_file)
    entries = list(store["subjects"].get(subj) or [])
    now = datetime.now(UTC).isoformat(timespec="seconds")
    clip_hash = hashlib.sha256(Path(image_path).read_bytes()[:65536]).hexdigest()[:12]

    best_idx, best_sim = -1, -1.0
    for idx, entry in enumerate(entries):
        if entry.get("backend") != backend:
            continue
        sim = _cosine(vec, entry.get("centroid") or ())
        if sim > best_sim:
            best_idx, best_sim = idx, sim

    if best_idx >= 0 and best_sim >= cutoff:
        entry = dict(entries[best_idx])
        n_old = max(1, int(entry.get("seen_count") or 1))
        old_c = np.asarray(entry["centroid"], dtype=np.float32)
        updated = (old_c * n_old + vec) / float(n_old + 1)
        updated /= max(float(np.linalg.norm(updated)), 1e-8)
        entry["centroid"] = updated.round(5).tolist()
        entry["seen_count"] = n_old + 1
        entry["last_seen"] = now
        if clues:
            hist = list(entry.get("clues") or [])[-9:]
            hist.append({"clip": clip_hash, "summary": clues})
            entry["clues"] = hist
        entries[best_idx] = entry
        store["subjects"][subj] = entries
        _atomic_write_json(store_file, store)
        return {
            "subject": subj, "status": "RETURNING", "scene_label": entry["label"],
            "scene_kind": entry.get("kind") or scene_hint, "similarity": round(best_sim, 4),
            "seen_count": entry["seen_count"], "backend": backend,
        }

    labels = {str(e.get("label") or "") for e in entries}
    label = _next_scene_label(labels, scene_hint)
    entries.append({
        "label": label, "kind": scene_hint, "backend": backend, "seen_count": 1,
        "first_seen": now, "last_seen": now, "centroid": vec.round(5).tolist(),
        "clues": [{"clip": clip_hash, "summary": clues}] if clues else [],
    })
    store["subjects"][subj] = entries
    _atomic_write_json(store_file, store)
    return {
        "subject": subj, "status": "NEW_SCENE", "scene_label": label,
        "scene_kind": scene_hint, "similarity": round(max(best_sim, 0.0), 4),
        "seen_count": 1, "backend": backend,
    }
