"""CLI surfaces for the physics rails: dish, wall shadow, terminator, facade sun.

Every command prints one JSON document and returns 0 only when the physics found
something usable, so shell pipelines can gate on an empty answer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import dish_physics, wall_shadow
from ._facade_geom import FacadeQuery
from ._facade_osm import query_facade_sun_candidates

if TYPE_CHECKING:
    # argparse has no public alias for the subparser action, and the private one is
    # generic, so the concrete parametrisation only exists for the type checker.
    SubParsers = argparse._SubParsersAction[argparse.ArgumentParser]


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2, default=str))


def _read_rows(raw: str) -> list[dict[str, Any]]:
    """Accept a JSON file path or an inline JSON array of candidate rows."""
    path = Path(raw)
    text = path.read_text(encoding="utf-8") if path.is_file() else raw
    rows = json.loads(text)
    if not isinstance(rows, list) or not rows:
        raise ValueError("--candidates must be a non-empty JSON array of {lat, lon}")
    return rows


def _parse_normals(raw: str | None) -> list[tuple[float, float]] | None:
    """Parse ``150:210,250:290`` facing windows; ``low > high`` wraps north."""
    if not raw:
        return None
    pairs: list[tuple[float, float]] = []
    for chunk in raw.split(","):
        parts = chunk.split(":")
        if len(parts) != 2 or not all(part.strip() for part in parts):
            raise ValueError(f"normal window must be low:high, got {chunk!r}")
        low, high = (part.strip() for part in parts)
        try:
            pairs.append((float(low), float(high)))
        except ValueError as exc:
            raise ValueError(
                f"normal window must be two numbers, got {chunk!r}"
            ) from exc
    return pairs


def cmd_dish(args: argparse.Namespace) -> int:
    result = dish_physics.analyze_dish_on_wall(
        args.lat, args.lon, args.dish_side, args.wall_normal, args.min_el)
    if args.feasible_normals:
        result["feasible_wall_normals"] = dish_physics.feasible_wall_normals_for_dish(
            args.lat, args.lon, args.dish_side, step_deg=args.step_deg, min_el=args.min_el)
    _print(result)
    return 0 if result["compatible_slots"] else 1


def cmd_wall_shadow(args: argparse.Namespace) -> int:
    if args.dx_right is None or args.dy_down is None:
        raise ValueError("wall-shadow needs --dx-right and --dy-down")
    if args.normal is None:
        payload = wall_shadow.feasible_wall_normals_from_shadow_slope(
            args.lat, args.lon, args.date, args.dx_right, args.dy_down,
            args.step_deg, angle_tol_deg=args.tol)
        _print(payload)
        return 0 if payload["intervals"] else 1
    payload = wall_shadow.solve_wall_shadow(
        args.lat, args.lon, args.date, args.normal, args.dx_right, args.dy_down, args.tol)
    _print(payload)
    return 0 if payload["matches"] else 1


def cmd_terminator(args: argparse.Namespace) -> int:
    if args.candidates:
        rows = _read_rows(args.candidates)
        kept = wall_shadow.filter_by_terminator(rows, args.utc, args.min_el)
        _print({"kept": kept, "dropped": len(rows) - len(kept)})
        return 0 if kept else 1
    if args.lat is None or args.lon is None:
        raise ValueError("terminator needs --lat/--lon or --candidates")
    payload = wall_shadow.is_sunlit_at(args.lat, args.lon, args.utc, args.min_el)
    _print(payload)
    return 0 if payload["sunlit"] else 1


def cmd_facade_sun(args: argparse.Namespace) -> int:
    payload = query_facade_sun_candidates(FacadeQuery(
        args.lat, args.lon, radius_m=args.radius,
        target_normals=_parse_normals(args.normals), sun_az_deg=args.sun_az,
        sun_el_deg=args.sun_el, min_edge_m=args.min_edge,
        max_results=args.max_results, timeout=args.timeout))
    _print(payload)
    return 0 if payload["facades"] else 1


def add_physics_parsers(sub: SubParsers) -> None:
    dish = sub.add_parser("dish", help="GEO dish azimuth/elevation/skew on a wall")
    dish.add_argument("--lat", type=float, required=True)
    dish.add_argument("--lon", type=float, required=True)
    dish.add_argument("--dish-side", choices=dish_physics.SIDES, default="any")
    dish.add_argument("--wall-normal", type=float)
    dish.add_argument("--min-el", type=float, default=5.0)
    dish.add_argument("--feasible-normals", action="store_true")
    dish.add_argument("--step-deg", type=float, default=5.0)
    dish.set_defaults(func=cmd_dish)

    shadow = sub.add_parser("wall-shadow", help="solve clock times from a wall shadow")
    shadow.add_argument("--lat", type=float, required=True)
    shadow.add_argument("--lon", type=float, required=True)
    shadow.add_argument("--date", required=True, help="YYYY-MM-DD")
    shadow.add_argument("--dx-right", type=float)
    shadow.add_argument("--dy-down", type=float)
    shadow.add_argument("--normal", type=float)
    shadow.add_argument("--tol", type=float, default=12.0)
    shadow.add_argument("--step-deg", type=float, default=5.0)
    shadow.set_defaults(func=cmd_wall_shadow)

    term = sub.add_parser("terminator", help="day/night terminator filter at an instant")
    term.add_argument("--utc", required=True, help="ISO 8601 timestamp")
    term.add_argument("--lat", type=float)
    term.add_argument("--lon", type=float)
    term.add_argument("--candidates", help="JSON file or inline [{lat, lon}] array")
    term.add_argument("--min-el", type=float, default=-6.0)
    term.set_defaults(func=cmd_terminator)

    facade = sub.add_parser("facade-sun", help="OSM facades facing the sun or a dish")
    facade.add_argument("--lat", type=float, required=True)
    facade.add_argument("--lon", type=float, required=True)
    facade.add_argument("--radius", type=int, default=250)
    facade.add_argument("--normals", help="low:high facing windows, e.g. 150:210")
    facade.add_argument("--sun-az", type=float)
    facade.add_argument("--sun-el", type=float)
    facade.add_argument("--min-edge", type=float, default=5.0)
    facade.add_argument("--max-results", type=int, default=25)
    facade.add_argument("--timeout", type=float, default=25.0)
    facade.set_defaults(func=cmd_facade_sun)
