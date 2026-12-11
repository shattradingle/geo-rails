"""CLI entry for ``python -m geo_rails.geoclip``, also used as the aidet worker.

Split out of ``geoclip.py`` so the inference module stays small; the module
imports only inside :func:`geo_rails.geoclip.main`, which avoids a cycle.
"""

from __future__ import annotations

import argparse
import json

from ._geoclip_assets import cache_dir
from ._geoclip_types import GeoClipResult


def _print_result(result: GeoClipResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(result.to_dict()))
        return
    print(f"{result.image}  ({result.backend}, {result.latency_s:.2f}s)")
    for pin in result.hotspots:
        print(
            f"  {pin.lat:.4f},{pin.lon:.4f}  p={pin.probability:.3f}"
            f"  n={pin.count}"
        )


def main(argv: list[str] | None = None) -> int:
    from .geoclip import _infer_local, predict_geoclip

    parser = argparse.ArgumentParser(description="GeoCLIP global geolocation")
    parser.add_argument("image")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--radius-km", type=float, default=100.0)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cache-dir", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            result = _infer_local(
                args.image, args.top_k, args.radius_km, cache_dir(args.cache_dir)
            )
        else:
            result = predict_geoclip(
                args.image, args.top_k, args.radius_km, weights_dir=args.cache_dir
            )
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        if not args.worker:
            print(json.dumps({"error": str(exc)}))
            return 2
        raise
    _print_result(result, args.json)
    return 0
