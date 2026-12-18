"""GeoJSON, KML and standalone offline HTML investigation report exporters."""

from __future__ import annotations

import base64
import html
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from . import geo_math, photogrammetry, ray_intersect

__all__ = [
    "export_geojson",
    "export_html_report",
    "export_kml",
]


def _ring_geojson_coords(lat: float, lon: float, radius_m: float) -> list[list[float]]:
    pts = photogrammetry.distance_ring_points(lat, lon, max(1.0, radius_m), n_points=48)
    ring = [[round(p[1], 7), round(p[0], 7)] for p in pts]
    ring.append(ring[0])
    return ring


def _fov_fan_coords(
    lat: float, lon: float, heading_deg: float, hfov_deg: float, dist_m: float = 180.0
) -> list[list[float]]:
    left = geo_math.step_along_bearing(lat, lon, (heading_deg - hfov_deg * 0.5) % 360.0, dist_m)
    mid = geo_math.step_along_bearing(lat, lon, heading_deg % 360.0, dist_m)
    right = geo_math.step_along_bearing(lat, lon, (heading_deg + hfov_deg * 0.5) % 360.0, dist_m)
    return [
        [round(lon, 7), round(lat, 7)],
        [round(left[1], 7), round(left[0], 7)],
        [round(mid[1], 7), round(mid[0], 7)],
        [round(right[1], 7), round(right[0], 7)],
        [round(lon, 7), round(lat, 7)],
    ]


def _point_feature(lat: float, lon: float, props: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [round(float(lon), 7), round(float(lat), 7)]},
        "properties": props,
    }


def _winner_features(case_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    lat, lon = case_data.get("lat"), case_data.get("lon")
    if not (
        isinstance(lat, (int, float))
        and isinstance(lon, (int, float))
        and math.isfinite(lat)
        and math.isfinite(lon)
    ):
        return []
    tier = str(case_data.get("tier") or "RING")
    radius_m = case_data.get("error_radius_m")
    out = [
        _point_feature(
            lat, lon,
            {"role": "winner", "tier": tier, "label": str(case_data.get("label") or tier), "error_radius_m": radius_m},
        )
    ]
    if isinstance(radius_m, (int, float)) and math.isfinite(radius_m) and 0 < radius_m <= 100_000:
        out.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [_ring_geojson_coords(lat, lon, float(radius_m))]},
            "properties": {"role": "uncertainty_ring", "radius_m": float(radius_m)},
        })
    heading = case_data.get("heading_deg")
    hfov = float(case_data.get("hfov_deg") or 60.0)
    if isinstance(heading, (int, float)) and math.isfinite(heading):
        out.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [_fov_fan_coords(lat, lon, float(heading), hfov)]},
            "properties": {"role": "camera_fov", "heading_deg": float(heading), "hfov_deg": hfov},
        })
    ellipse = case_data.get("error_ellipse")
    if isinstance(ellipse, Mapping):
        poly = ray_intersect.ellipse_polygon(
            float(lat), float(lon),
            float(ellipse["semi_major_80_m"]), float(ellipse["semi_minor_80_m"]),
            float(ellipse["major_axis_bearing_deg"]),
        )
        coords = [[p[1], p[0]] for p in poly]
        coords.append(coords[0])
        out.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [coords]},
            "properties": {"role": "error_ellipse_80", **dict(ellipse)},
        })
    return out


def _board_and_ray_features(case_data: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cand in case_data.get("candidates") or ():
        if not isinstance(cand, Mapping):
            continue
        clat, clon = cand.get("lat"), cand.get("lon")
        if isinstance(clat, (int, float)) and isinstance(clon, (int, float)):
            out.append(_point_feature(clat, clon, {
                "role": "candidate",
                "id": str(cand.get("id") or ""),
                "label": str(cand.get("label") or ""),
                "status": str(cand.get("status") or "open"),
                "inliers": int(cand.get("inliers") or 0),
                "vpr_sim": float(cand.get("vpr_sim") or 0.0),
            }))
    for ray in case_data.get("rays") or ():
        if isinstance(ray, Mapping) and all(k in ray for k in ("near_lat", "near_lon", "far_lat", "far_lon")):
            out.append({
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(ray["near_lon"]), float(ray["near_lat"])],
                        [float(ray["far_lon"]), float(ray["far_lat"])],
                    ],
                },
                "properties": {"role": "alignment_ray", "name": str(ray.get("name") or "ray")},
            })
    return out


def export_geojson(
    case_data: Mapping[str, Any], out_path: str | Path | None = None
) -> dict[str, Any]:
    """Build an RFC 7946 FeatureCollection for pins, rings, rays, ellipses and FOV."""
    features = _winner_features(case_data) + _board_and_ray_features(case_data)
    fc = {"type": "FeatureCollection", "features": features}
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(fc, indent=2), encoding="utf-8")
    return fc


def _kml_coords(ring: list[list[float]]) -> str:
    return " ".join(f"{pt[0]},{pt[1]},0" for pt in ring)


def export_kml(case_data: Mapping[str, Any], out_path: str | Path | None = None) -> str:
    """Export investigation features to Google Earth KML 2.2."""
    fc = export_geojson(case_data)
    doc_name = xml_escape(str(case_data.get("title") or "geo-rails investigation"))
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        f"<Document><name>{doc_name}</name>",
    ]
    for feat in fc["features"]:
        geom = feat["geometry"]
        props = feat["properties"]
        name = xml_escape(str(props.get("label") or props.get("name") or props.get("role") or "feature"))
        desc = xml_escape(json.dumps(props, sort_keys=True))
        gtype = geom["type"]
        if gtype == "Point":
            lon, lat = geom["coordinates"]
            body = f"<Point><coordinates>{lon},{lat},0</coordinates></Point>"
        elif gtype == "LineString":
            body = f"<LineString><coordinates>{_kml_coords(geom['coordinates'])}</coordinates></LineString>"
        elif gtype == "Polygon":
            outer = _kml_coords(geom["coordinates"][0])
            body = f"<Polygon><outerBoundaryIs><LinearRing><coordinates>{outer}</coordinates></LinearRing></outerBoundaryIs></Polygon>"
        else:
            continue
        parts.append(f"<Placemark><name>{name}</name><description>{desc}</description>{body}</Placemark>")
    parts.append("</Document></kml>")
    text = "\n".join(parts) + "\n"
    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
    return text


def _collect_svg_points(fc: dict[str, Any]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for feat in fc["features"]:
        g = feat["geometry"]
        if g["type"] == "Point":
            pts.append(tuple(g["coordinates"]))
        elif g["type"] == "LineString":
            pts.extend(tuple(p) for p in g["coordinates"])
        elif g["type"] == "Polygon":
            pts.extend(tuple(p) for p in g["coordinates"][0])
    return pts


def _svg_feature_elem(feat: dict[str, Any], proj: Any) -> str:
    g, p = feat["geometry"], feat["properties"]
    role = p.get("role")
    if g["type"] == "Polygon":
        d = " ".join(f"{proj(c[0], c[1])[0]:.1f},{proj(c[0], c[1])[1]:.1f}" for c in g["coordinates"][0])
        stroke = "#f0b429" if role == "error_ellipse_80" else "#38bdf8"
        return f'<polygon points="{d}" fill="{stroke}" fill-opacity="0.14" stroke="{stroke}" stroke-width="2"/>'
    if g["type"] == "LineString":
        d = " ".join(f"{proj(c[0], c[1])[0]:.1f},{proj(c[0], c[1])[1]:.1f}" for c in g["coordinates"])
        return f'<polyline points="{d}" fill="none" stroke="#a78bfa" stroke-width="2" stroke-dasharray="5,3"/>'
    if g["type"] == "Point":
        cx, cy = proj(g["coordinates"][0], g["coordinates"][1])
        color = "#22c55e" if role == "winner" else ("#ef4444" if p.get("status") == "excluded" else "#60a5fa")
        r = 7 if role == "winner" else 4
        label = html.escape(str(p.get("id") or p.get("tier") or ""))[:18]
        return (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{color}" stroke="#0d1117" stroke-width="1.5"/>'
            f'<text x="{cx + 9:.1f}" y="{cy + 4:.1f}" fill="#e6edf3" font-size="11" font-family="monospace">{label}</text>'
        )
    return ""


def _inline_svg_map(fc: dict[str, Any]) -> str:
    pts = _collect_svg_points(fc)
    if not pts:
        return '<svg width="520" height="240"><text x="20" y="40" fill="#999">No coordinates</text></svg>'
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    min_x, max_x, min_y, max_y = min(xs), max(xs), min(ys), max(ys)
    span_x, span_y = max(max_x - min_x, 1e-4), max(max_y - min_y, 1e-4)
    w, h, pad = 560.0, 320.0, 28.0

    def proj(lon: float, lat: float) -> tuple[float, float]:
        return (
            pad + (lon - min_x) / span_x * (w - 2 * pad),
            h - pad - (lat - min_y) / span_y * (h - 2 * pad),
        )

    elems = [f'<svg viewBox="0 0 {int(w)} {int(h)}" width="100%" style="background:#0d1117;border-radius:8px;border:1px solid #30363d">']
    elems.extend(e for feat in fc["features"] if (e := _svg_feature_elem(feat, proj)))
    elems.append("</svg>")
    return "\n".join(elems)


def _img_data_uri(path_val: Any) -> str:
    if not path_val:
        return ""
    p = Path(str(path_val))
    if not p.is_file() or p.stat().st_size > 4_000_000:
        return ""
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def export_html_report(case_data: Mapping[str, Any], out_path: str | Path) -> Path:
    """Write a standalone offline HTML investigation report with SVG map & proof."""
    fc = export_geojson(case_data)
    title = html.escape(str(case_data.get("title") or "geo-rails Investigation Report"))
    tier = html.escape(str(case_data.get("tier") or "UNKNOWN"))
    lat, lon = case_data.get("lat"), case_data.get("lon")
    coord_str = (
        f"{float(lat):.6f}, {float(lon):.6f}"
        if isinstance(lat, (int, float)) and isinstance(lon, (int, float))
        else "N/A"
    )
    links = ""
    if isinstance(lat, (int, float)) and isinstance(lon, (int, float)):
        links = (
            f'<a href="https://www.openstreetmap.org/?mlat={lat:.6f}&mlon={lon:.6f}#map=18/{lat:.6f}/{lon:.6f}">OSM</a> · '
            f'<a href="https://maps.google.com/?q={lat:.6f},{lon:.6f}">Google Maps</a>'
        )
    proof_uri = _img_data_uri(case_data.get("proof_path"))
    proof_html = (
        f'<h2>Visual Proof</h2><img src="{proof_uri}" style="max-width:100%;border-radius:8px;border:1px solid #30363d"/>'
        if proof_uri
        else ""
    )
    rows = []
    for cand in case_data.get("candidates") or ():
        if not isinstance(cand, Mapping):
            continue
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(cand.get('id', '')))}</td>"
            f"<td>{html.escape(str(cand.get('label', '')))}</td>"
            f"<td>{html.escape(str(cand.get('status', '')))}</td>"
            f"<td>{cand.get('lat', '')}, {cand.get('lon', '')}</td>"
            f"<td>{cand.get('inliers', 0)}</td>"
            f"<td>{cand.get('vpr_sim', 0.0)}</td>"
            "</tr>"
        )
    table_html = "".join(rows) or '<tr><td colspan="6">No candidates recorded</td></tr>'
    summary = html.escape(str(case_data.get("summary") or ""))

    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>
body{{background:#0b0f14;color:#e6edf3;font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;}}
h1,h2{{color:#f8fafc;}} a{{color:#38bdf8;}}
.badge{{display:inline-block;padding:4px 10px;border-radius:6px;background:#1f2937;border:1px solid #374151;font-family:monospace;}}
table{{width:100%;border-collapse:collapse;margin-top:12px;font-size:14px;}}
th,td{{border:1px solid #30363d;padding:6px 8px;text-align:left;}} th{{background:#161b22;}}
</style></head><body>
<h1>{title}</h1>
<p><span class="badge">{tier}</span> <code>{coord_str}</code> {links}</p>
<p>{summary}</p>
<h2>Geometry Map (Offline SVG)</h2>
{_inline_svg_map(fc)}
{proof_html}
<h2>Candidates</h2>
<table><thead><tr><th>ID</th><th>Label</th><th>Status</th><th>Coords</th><th>Inliers</th><th>VPR</th></tr></thead>
<tbody>{table_html}</tbody></table>
</body></html>
"""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(doc, encoding="utf-8")
    return dest
