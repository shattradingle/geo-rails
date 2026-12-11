"""GeoCLIP ops for the warm aidet daemon (torch imported lazily, per call)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._aidet_fields import float_field, int_field, str_field
from ._geoclip_types import coord_pairs

BACKEND = "aidet-geoclip-score"


def model_for(cache_dir: str) -> Any:
    """Build the GeoCLIP stack once; the daemon's LRU cache keeps it resident."""
    from ._geoclip_torch import GeoClipModel

    return GeoClipModel(Path(cache_dir))


def op_geoclip(cache: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """Global hotspot prior: gallery softmax over the 100K coordinates."""
    from ._geoclip_torch import predict_local

    image = str_field(payload, "image")
    cache_dir = str_field(payload, "cache_dir")
    model = cache.get(f"geoclip:{cache_dir}", lambda: model_for(cache_dir))
    result = predict_local(
        image,
        int_field(payload, "top_k", 5),
        float_field(payload, "radius_km", 100.0),
        Path(cache_dir),
        model=model,
    )
    return result.to_dict()


def score_coords(
    image: str, coords: tuple[tuple[float, float], ...], root: Path, model: Any
) -> list[float]:
    """Indirection so the op can be tested without importing torch."""
    from ._geoclip_torch import score_coords_local

    return score_coords_local(image, coords, root, model=model)


def op_geoclip_score(cache: Any, payload: dict[str, Any]) -> dict[str, Any]:
    """G3: cosine(image, location encoder) for each board coordinate."""
    image = str_field(payload, "image")
    cache_dir = str_field(payload, "cache_dir")
    pairs = coord_pairs(payload.get("coords"))
    if not pairs:
        return {"backend": BACKEND, "scores": []}
    model = cache.get(f"geoclip:{cache_dir}", lambda: model_for(cache_dir))
    scores = score_coords(image, pairs, Path(cache_dir), model)
    return {"backend": BACKEND, "scores": scores}
