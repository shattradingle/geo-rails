"""argparse wiring for geo-rails; domain logic lives in pin/loop/cluster/match."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from . import (
    cli_extra,
    cli_v2,
    cluster,
    embed,
    loop,
    match,
    meta,
    overpass,
    pin,
    state,
    streetview,
    video,
)

parse_headings = cli_extra.parse_headings
parse_anchor = cli_extra.parse_anchor
parse_near = cli_extra.parse_near


def _pin_payload(pin_obj: object) -> dict[str, object]:
    if isinstance(pin_obj, cluster.ClusterPin):
        return {
            "label": pin_obj.label,
            "type": pin_obj.osm_type,
            "id": pin_obj.osm_id,
            "lat": pin_obj.lat,
            "lon": pin_obj.lon,
            "bearing_deg": pin_obj.bearing_deg,
            "tightness_m": pin_obj.tightness_m,
            "matched": list(pin_obj.matched),
            "tags": dict(pin_obj.tags),
        }
    cand = pin_obj
    return {
        "label": cand.label,
        "type": cand.osm_type,
        "id": cand.osm_id,
        "lat": cand.lat,
        "lon": cand.lon,
    }


def _cmd_crop(args: argparse.Namespace) -> int:
    from . import crops

    frac = (
        tuple(float(v) for v in args.person_frac.split(","))
        if args.person_frac
        else None
    )
    result = crops.render(args.image, Path(args.out_dir), Path(args.onnx), frac)
    print(json.dumps(result, indent=2))
    return 0


def _cmd_region(args: argparse.Namespace) -> int:
    labels = tuple(v.strip() for v in args.labels.split(",")) if args.labels else None
    result = embed.predict_region(
        args.image,
        labels,
        args.top,
        args.model,
        timeout=args.timeout,
        force_subprocess=args.subprocess,
    )
    payload = {
        "image": result.image,
        "model": result.model,
        "backend": result.backend,
        "latency_s": result.latency_s,
        "predictions": [
            {"label": p.label, "score": p.score} for p in result.predictions
        ],
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_cluster(args: argparse.Namespace) -> int:
    bbox = pin.parse_bbox(args.bbox)
    endpoint = None
    if args.anchor and args.near:
        nearby = [parse_near(item) for item in args.near]
        reply = cluster.fetch_cluster(
            bbox,
            parse_anchor(args.anchor),
            nearby,
            args.radius,
            args.limit,
            timeout=args.timeout,
        )
        candidates, endpoint = reply.pins, reply.endpoint
    else:
        tags = list(args.tag or [])
        if args.anchor:
            tags.insert(0, args.anchor)
        candidates = overpass.fetch_candidates(
            bbox, pin.parse_tags(tags), args.limit, timeout=args.timeout
        )
    payload: dict[str, object] = {
        "pins": [_pin_payload(c) for c in candidates],
        "count": len(candidates),
    }
    if endpoint:
        payload["endpoint"] = endpoint
    print(json.dumps(payload, indent=2))
    return 0 if candidates else 1


def _cmd_streetview(args: argparse.Namespace) -> int:
    result = streetview.capture_streetview(
        args.lat, args.lon, args.heading, args.out, fallback=not args.no_fallback
    )
    print(json.dumps(asdict(result), indent=2))
    return 0 if result.status == "ok" else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = pin.run_verify(
        pin.parse_bbox(args.bbox),
        pin.parse_tags(args.tag),
        args.limit,
        args.out_dir,
        args.heading,
        headings=parse_headings(args.headings),
        timeout=args.timeout,
    )
    print(json.dumps(manifest, indent=2))
    return 0 if any(c["status"] == "ok" for c in manifest["captures"]) else 1


def _cmd_match(args: argparse.Namespace) -> int:
    ranking = match.rank_candidates(
        args.target,
        args.candidates,
        timeout=args.timeout,
        allow_fallback=not args.no_fallback,
        matcher=args.matcher,
    )
    print(json.dumps(ranking[: args.top] if args.top else ranking, indent=2))
    return 0 if ranking and ranking[0]["combined_score"] > 0 else 1


def _cmd_meta(args: argparse.Namespace) -> int:
    if args.list_cues or not args.image:
        cues = meta.list_cues()
        payload = {
            "cues": [
                {
                    "key": cue.key,
                    "values": list(cue.values),
                    "countries": list(cue.countries),
                }
                for cue in cues
            ]
        }
        print(json.dumps(payload, indent=2))
        return 0
    observed = tuple(v.strip() for v in args.cues.split(",")) if args.cues else ()
    result = meta.hierarchical_predict(
        args.image, observed, top=args.top, timeout=args.timeout
    )
    print(json.dumps(result.to_dict(), indent=2))
    return 0 if result.status == "ok" else 1


def _cmd_video(args: argparse.Namespace) -> int:
    result = video.extract_best_frames(
        args.video,
        args.out_dir,
        args.top_k,
        args.fps,
        onnx=args.onnx,
        timeout=args.timeout,
    )
    print(json.dumps(result, indent=2))
    return 0 if result["frames"] else 1


def _cmd_loop(args: argparse.Namespace) -> int:
    if not args.near:
        raise pin.CliError("loop needs at least one --near key[=value][:radius]")
    payload = loop.run_loop(
        args.target,
        pin.parse_bbox(args.bbox),
        parse_anchor(args.anchor),
        [parse_near(item) for item in args.near],
        args.radius,
        args.limit,
        parse_headings(args.headings),
        args.out_dir,
        refine=args.refine,
        timeout=args.timeout,
        matcher=args.matcher,
    )
    print(json.dumps(payload, indent=2))
    return 0 if payload["ranking"] else 1


def _add_discovery_parsers(sub: argparse._SubParsersAction) -> None:
    crop = sub.add_parser("crop", help="person-free crops + masked frame")
    crop.add_argument("image")
    crop.add_argument("--out-dir", default=str(state.default_work_dir()))
    crop.add_argument(
        "--onnx", default=str(state.default_models_dir() / "yolo11n.onnx")
    )
    crop.add_argument("--person-frac")
    crop.set_defaults(func=_cmd_crop)

    region = sub.add_parser("region", help="StreetCLIP zero-shot region ranking")
    region.add_argument("image")
    region.add_argument("--labels", help="comma-separated candidate regions")
    region.add_argument("--top", type=int, default=5)
    region.add_argument("--model", default="geolocal/StreetCLIP")
    region.add_argument("--timeout", type=float, default=900.0)
    region.add_argument("--subprocess", action="store_true")
    region.set_defaults(func=_cmd_region)

    cluster_cmd = sub.add_parser("cluster", help="OSM spatial cluster pins")
    cluster_cmd.add_argument("--bbox", required=True, help="south,west,north,east")
    cluster_cmd.add_argument(
        "--anchor", help="key[=value] anchor, e.g. highway=residential"
    )
    cluster_cmd.add_argument(
        "--near", action="append", help="key[=value][:radius] within radius of anchor"
    )
    cluster_cmd.add_argument("--radius", type=float, default=50.0)
    cluster_cmd.add_argument("--tag", action="append", help="legacy key=value filter")
    cluster_cmd.add_argument("--limit", type=int, default=20)
    cluster_cmd.add_argument("--timeout", type=float, default=90.0)
    cluster_cmd.set_defaults(func=_cmd_cluster)


def _add_capture_parsers(sub: argparse._SubParsersAction) -> None:
    sv = sub.add_parser("streetview", help="one Street View capture")
    sv.add_argument("lat", type=float)
    sv.add_argument("lon", type=float)
    sv.add_argument("--heading", type=int, default=0)
    sv.add_argument("--out")
    sv.add_argument("--no-fallback", action="store_true")
    sv.set_defaults(func=_cmd_streetview)

    verify = sub.add_parser("verify", help="OSM pins -> Street View screenshots")
    verify.add_argument("--bbox", required=True, help="south,west,north,east")
    verify.add_argument("--tag", action="append", required=True, help="key=value")
    verify.add_argument("--limit", type=int, default=5)
    verify.add_argument("--out-dir", default=str(state.default_work_dir("verify")))
    verify.add_argument("--heading", type=int, default=0)
    verify.add_argument(
        "--headings", default="0", help="comma-separated sweep headings"
    )
    verify.add_argument("--timeout", type=float, default=60.0)
    verify.set_defaults(func=_cmd_verify)

    match_cmd = sub.add_parser("match", help="rank Street View PNGs against a target")
    match_cmd.add_argument("--target", required=True)
    match_cmd.add_argument("candidates", nargs="+")
    match_cmd.add_argument("--top", type=int, default=0)
    match_cmd.add_argument("--timeout", type=float, default=300.0)
    match_cmd.add_argument("--no-fallback", action="store_true")
    match_cmd.add_argument(
        "--matcher", choices=["lightglue", "opencv", "auto"], default="lightglue"
    )
    match_cmd.set_defaults(func=_cmd_match)


def _add_pipeline_parsers(sub: argparse._SubParsersAction) -> None:
    loop_cmd = sub.add_parser(
        "loop", help="[legacy v1] cluster -> sweep -> match (prefer 'investigate')"
    )
    loop_cmd.add_argument("--target", required=True)
    loop_cmd.add_argument("--bbox", required=True, help="south,west,north,east")
    loop_cmd.add_argument("--anchor", default="highway=residential")
    loop_cmd.add_argument("--near", action="append")
    loop_cmd.add_argument("--radius", type=float, default=50.0)
    loop_cmd.add_argument("--limit", type=int, default=10)
    loop_cmd.add_argument("--headings", default="0,90,180,270")
    loop_cmd.add_argument("--out-dir", default=str(state.default_work_dir("loop")))
    loop_cmd.add_argument("--refine", action="store_true")
    loop_cmd.add_argument("--timeout", type=float, default=90.0)
    loop_cmd.add_argument(
        "--matcher", choices=["lightglue", "opencv", "auto"], default="lightglue"
    )
    loop_cmd.set_defaults(func=_cmd_loop)

    meta_cmd = sub.add_parser("meta", help="furniture rules + hierarchical region")
    meta_cmd.add_argument("image", nargs="?")
    meta_cmd.add_argument("--list-cues", action="store_true")
    meta_cmd.add_argument("--cues", help="comma-separated key:value cues")
    meta_cmd.add_argument("--top", type=int, default=5)
    meta_cmd.add_argument("--timeout", type=float, default=900.0)
    meta_cmd.set_defaults(func=_cmd_meta)

    video_cmd = sub.add_parser("video", help="best frames + audio from a clip")
    video_cmd.add_argument("video")
    video_cmd.add_argument("--out-dir", default=str(state.default_work_dir("video")))
    video_cmd.add_argument("--top-k", type=int, default=3)
    video_cmd.add_argument("--fps", type=float, default=1.0)
    video_cmd.add_argument(
        "--onnx", default=str(state.default_models_dir() / "yolo11n.onnx")
    )
    video_cmd.add_argument("--timeout", type=float, default=120.0)
    video_cmd.set_defaults(func=_cmd_video)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="geo-rails")
    sub = parser.add_subparsers(dest="command", required=True)
    _add_discovery_parsers(sub)
    cli_extra.add_parsers(sub)
    cli_v2.add_parsers(sub)
    _add_capture_parsers(sub)
    _add_pipeline_parsers(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (
        pin.CliError,
        RuntimeError,
        TimeoutError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}))
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
