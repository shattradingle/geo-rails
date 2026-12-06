"""Warm aidet daemon: keeps PyTorch models resident across detective turns.

Runs under ``~/.venvs/aidet/bin/python`` and never imports torch at module load,
so the zero venv can import this file for protocol tests. The LRU cache caps us
at two heavy models to stay below the 2.5 GiB RSS budget on this 4.2 GiB box.
"""

from __future__ import annotations

import gc
import json
import os
import socket
import sys
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ._aidet_client import socket_path

IDLE_TIMEOUT_S = 300.0
REQUEST_TIMEOUT_S = 30.0
MAX_LINE_BYTES = 1024 * 1024
MAX_MODELS = 2
RSS_LIMIT_BYTES = int(2.2 * 1024**3)
_PAGE_SIZE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def rss_bytes() -> int:
    try:
        with open("/proc/self/statm", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
    except (OSError, ValueError, IndexError):
        return 0
    return pages * _PAGE_SIZE


class ModelCache:
    """Tiny LRU: two heavy stacks fit, a third must evict before loading."""

    def __init__(
        self,
        max_models: int = MAX_MODELS,
        rss_limit: int = RSS_LIMIT_BYTES,
        rss_getter: Callable[[], int] = rss_bytes,
    ) -> None:
        self.max_models = max_models
        self.rss_limit = rss_limit
        self.rss_getter = rss_getter
        self._models: OrderedDict[str, Any] = OrderedDict()

    def names(self) -> list[str]:
        return list(self._models)

    def get(self, name: str, builder: Callable[[], Any]) -> Any:
        cached = self._models.get(name)
        if cached is not None:
            self._models.move_to_end(name)
            return cached
        self._make_room()
        model = builder()
        self._models[name] = model
        while len(self._models) > self.max_models:
            self._evict()
        return model

    def _make_room(self) -> None:
        while self._models and (
            len(self._models) >= self.max_models
            or self.rss_getter() >= self.rss_limit
        ):
            self._evict()

    def _evict(self) -> None:
        self._models.popitem(last=False)
        gc.collect()


_CACHE = ModelCache()


def _str_field(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be non-blank text")
    return value


def _str_list(payload: dict[str, Any], key: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"{key} must be a list of strings")
    return [v for v in value if v.strip()]


def _int_field(payload: dict[str, Any], key: str, default: int) -> int:
    value = payload.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an integer")
    return value


def _load_vpr(cache_dir: str) -> Any:
    from ._vpr_torch import load_model

    return load_model(Path(cache_dir))


def _op_vpr(payload: dict[str, Any]) -> dict[str, Any]:
    images = _str_list(payload, "images")
    if not images:
        raise ValueError("images must not be empty")
    backend = str(payload.get("backend") or "megaloc")
    if backend == "dinov2":
        from . import embed_dino

        loaded = _CACHE.get("dinov2", lambda: embed_dino._load(embed_dino.MODELS["dinov2"], True))
        return {"backend": "dinov2", "vectors": embed_dino.embed([Path(p) for p in images], "dinov2", True, loaded=loaded)}
    if backend != "megaloc":
        raise ValueError(f"unsupported vpr backend: {backend}")
    from ._vpr_torch import embed

    cache_dir = _str_field(payload, "cache_dir")
    model = _CACHE.get(f"vpr:{cache_dir}", lambda: _load_vpr(cache_dir))
    return {"backend": "megaloc", "vectors": embed(model, [Path(p) for p in images])}


def _op_xfeat(payload: dict[str, Any]) -> dict[str, Any]:
    from ._xfeat_torch import load_xfeat, screen

    query, candidates = _str_field(payload, "query"), _str_list(payload, "candidates")
    cache_dir = _str_field(payload, "cache_dir")
    model = _CACHE.get(f"xfeat:{cache_dir}", lambda: load_xfeat(Path(cache_dir)))
    return {"backend": "xfeat", "pairs": screen(model, Path(query), [Path(p) for p in candidates])}


def _load_plonk(weights_dir: str) -> Any:
    from ._plonk_torch import load_network
    return load_network(Path(weights_dir) / "model.safetensors")


def _load_plonk_clip(model_id: str, offline: bool) -> Any:
    from transformers import CLIPProcessor, CLIPVisionModel

    processor = CLIPProcessor.from_pretrained(model_id, local_files_only=offline)
    vision = CLIPVisionModel.from_pretrained(model_id, local_files_only=offline)
    return processor, vision.eval()


def _plonk_embedding(image: str, processor: Any, vision: Any) -> Any:
    import torch
    from PIL import Image

    with Image.open(image) as opened:
        inputs = processor(images=opened.convert("RGB"), return_tensors="pt")
    with torch.no_grad():
        return vision(**inputs).last_hidden_state[:, 0]


def _load_plonk_bundle(weights_dir: str, model_id: str, offline: bool) -> Any:
    network = _load_plonk(weights_dir)
    processor, vision = _load_plonk_clip(model_id, offline)
    return network, processor, vision


def _op_plonk(payload: dict[str, Any]) -> dict[str, Any]:
    from . import _plonk_torch as pt

    image = _str_field(payload, "image")
    weights_dir = _str_field(payload, "weights_dir")
    model_id = str(payload.get("embed_model") or "geolocal/StreetCLIP")
    offline = bool(payload.get("offline", True))
    started = time.monotonic()
    network, processor, vision = _CACHE.get(
        f"plonk:{weights_dir}:{model_id}:{int(offline)}",
        lambda: _load_plonk_bundle(weights_dir, model_id, offline),
    )
    embedding = _plonk_embedding(image, processor, vision)
    samples = pt.sample_flow(
        network,
        embedding,
        _int_field(payload, "num_samples", 64),
        _int_field(payload, "num_steps", 32),
        _int_field(payload, "seed", 0),
    )
    return {
        "backend": "aidet-plonk",
        "latency_s": round(time.monotonic() - started, 2),
        "samples": samples.round(6).tolist(),
    }


def _load_geoclip(cache_dir: str) -> Any:
    from ._geoclip_torch import COMPONENTS

    return COMPONENTS["Model"](Path(cache_dir))


def _op_geoclip(payload: dict[str, Any]) -> dict[str, Any]:
    from ._geoclip_torch import predict_local

    image = _str_field(payload, "image")
    cache_dir = _str_field(payload, "cache_dir")
    model = _CACHE.get(f"geoclip:{cache_dir}", lambda: _load_geoclip(cache_dir))
    result = predict_local(
        image,
        _int_field(payload, "top_k", 5),
        float(payload.get("radius_km", 100.0)),
        Path(cache_dir),
        model=model,
    )
    return result.to_dict()


def _load_lightglue(feature: str) -> Any:
    from .match_lg import _extractor_and_matcher

    return _extractor_and_matcher(feature)


def _op_lightglue(payload: dict[str, Any]) -> dict[str, Any]:
    from .match_lg import run_worker

    target = _str_field(payload, "target")
    candidates = _str_list(payload, "candidates")
    feature = str(payload.get("feature") or "superpoint")
    extractor, matcher = _CACHE.get(
        f"lightglue:{feature}", lambda: _load_lightglue(feature)
    )
    return run_worker(
        Path(target),
        [Path(p) for p in candidates],
        feature,
        extractor=extractor,
        matcher=matcher,
    )


def _op_streetclip(payload: dict[str, Any]) -> dict[str, Any]:
    from .streetclip import worker_predict
    return worker_predict(_CACHE, payload)


def _op_streetclip_scores(payload: dict[str, Any]) -> dict[str, Any]:
    from ._zeroshot import worker_scores
    return worker_scores(_CACHE, payload)


def _op_loftr(payload: dict[str, Any]) -> dict[str, Any]:
    from .match_loftr import worker_op
    return worker_op(_CACHE, payload)


HANDLERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "vpr": _op_vpr, "xfeat": _op_xfeat, "plonk": _op_plonk,
    "geoclip": _op_geoclip, "lightglue": _op_lightglue, "loftr": _op_loftr,
    "streetclip": _op_streetclip, "streetclip_scores": _op_streetclip_scores,
}


def dispatch(op: str, payload: dict[str, Any]) -> dict[str, Any]:
    if op == "ping":
        return {"pong": True}
    handler = HANDLERS.get(op)
    if handler is None:
        raise ValueError(f"unknown op: {op!r}")
    if not isinstance(payload, dict):
        raise TypeError("payload must be an object")
    return handler(payload)


def _parse_request(line: bytes) -> tuple[str, dict[str, Any]]:
    if len(line) > MAX_LINE_BYTES:
        raise ValueError(f"request line exceeds {MAX_LINE_BYTES} bytes")
    request = json.loads(line)
    if not isinstance(request, dict):
        raise TypeError("request is not an object")
    op = request.get("op")
    if not isinstance(op, str):
        raise TypeError("op must be text")
    payload = request.get("payload") or {}
    if not isinstance(payload, dict):
        raise TypeError("payload must be an object")
    return op, payload


def _handle_connection(
    conn: socket.socket, handler: Callable[[str, dict[str, Any]], dict[str, Any]]
) -> None:
    conn.settimeout(REQUEST_TIMEOUT_S)
    with conn.makefile("rwb") as stream:
        line = stream.readline(MAX_LINE_BYTES + 1)
        if not line:
            return
        try:
            op, payload = _parse_request(line)
            response = {"ok": True, "result": handler(op, payload)}
        except Exception as exc:  # noqa: BLE001 - report, never crash the daemon
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        stream.write(json.dumps(response).encode("utf-8") + b"\n")
        stream.flush()


def serve(
    path: Path | str | None = None,
    idle_timeout: float = IDLE_TIMEOUT_S,
    handler: Callable[[str, dict[str, Any]], dict[str, Any]] = dispatch,
) -> None:
    """One request per connection; exit after ``idle_timeout`` quiet seconds."""
    sock_path = Path(path) if path is not None else socket_path()
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    sock_path.unlink(missing_ok=True)  # stale file from a crashed worker
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    server.listen(16)
    server.settimeout(idle_timeout)
    try:
        while True:
            try:
                conn, _ = server.accept()
            except TimeoutError:
                break
            with conn:
                try:
                    _handle_connection(conn, handler)
                except OSError:
                    pass  # client timed out or closed socket; keep daemon alive
    finally:
        server.close()
        sock_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="geo-rails._aidet_worker")
    parser.add_argument("--socket")
    parser.add_argument("--idle", type=float, default=IDLE_TIMEOUT_S)
    args = parser.parse_args(argv)
    idle = float(os.environ.get("GEO_AIDET_IDLE", args.idle))
    serve(args.socket, idle)
    return 0


if __name__ == "__main__":
    sys.exit(main())
