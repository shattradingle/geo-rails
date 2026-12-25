"""CLI surfaces for satellite stitching and reverse visual search."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from . import cluster, pin, reverse, satellite
from .state import default_work_dir

ENGINES = ("bing", "yandex")


def parse_headings(text: str) -> tuple[int, ...]:
    parts = [v.strip() for v in text.split(",")]
    if not parts or any(not part for part in parts):
        raise pin.CliError(f"headings must be comma-separated integers: {text!r}")
    try:
        return tuple(int(part) % 360 for part in parts)
    except ValueError as exc:
        raise pin.CliError(f"headings must be integers: {text!r}") from exc


def parse_anchor(text: str) -> cluster.Tag:
    key, sep, value = text.partition("=")
    key, value = key.strip(), value.strip()
    if not key or (sep and not value):
        raise pin.CliError(f"anchor must be key[=value]: {text!r}")
    return cluster.Tag(key, value or None)


def parse_near(text: str) -> cluster.Nearby:
    body, sep, radius_text = text.rpartition(":")
    radius: float | None = None
    if sep:
        try:
            radius = float(radius_text)
        except ValueError as exc:
            raise pin.CliError(f"nearby radius must be numeric: {text!r}") from exc
        if radius <= 0:
            raise pin.CliError(f"nearby radius must be positive: {text!r}")
    else:
        body = text
    tag = parse_anchor(body)
    return cluster.Nearby(tag, radius)


def cmd_sat(args: argparse.Namespace) -> int:
    result = satellite.stitch_satellite(
        args.lat,
        args.lon,
        args.out_dir,
        heading=args.heading,
        zoom=args.zoom,
        fallback_zoom=args.fallback_zoom,
        timeout=args.timeout,
    )
    print(json.dumps(asdict(result), indent=2))
    return 0


def cmd_reverse(args: argparse.Namespace) -> int:
    engines = tuple(ENGINES) if args.engine == "all" else (args.engine,)
    payload = reverse.search_all(
        args.image,
        args.out_dir,
        engines=engines,
        timeout=args.timeout,
    )
    print(json.dumps(payload, indent=2))
    return 0 if any(item["status"] == "ok" for item in payload) else 1


def add_parsers(sub: argparse._SubParsersAction) -> None:
    sat = sub.add_parser("sat", help="stitch Esri satellite tiles around a point")
    sat.add_argument("lat", type=float)
    sat.add_argument("lon", type=float)
    sat.add_argument("--out-dir", default=str(default_work_dir("sat")))
    sat.add_argument("--heading", type=float)
    sat.add_argument("--zoom", type=int, default=19)
    sat.add_argument("--fallback-zoom", type=int, default=18)
    sat.add_argument("--timeout", type=float, default=20.0)
    sat.set_defaults(func=cmd_sat)

    rev = sub.add_parser("reverse", help="Yandex/Bing/Lens reverse visual search")
    rev.add_argument("image")
    rev.add_argument("--engine", choices=["bing", "yandex", "lens", "all"], default="all")
    rev.add_argument("--out-dir", default=str(default_work_dir("reverse")))
    rev.add_argument("--timeout", type=float, default=90.0)
    rev.set_defaults(func=cmd_reverse)
