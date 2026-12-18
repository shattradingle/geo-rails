"""Geodesic DBSCAN clustering, distance-aware candidate reranking & paradigm routing.

Implements three state-of-the-art retrieval/fusion primitives from 2025-2026
geolocation systems (bellingcat/geoclustering, GeoRanker NeurIPS 2026, GeoRouter):
- Exact geodesic DBSCAN clustering over candidate coordinates
- Distance-aware cross-source mutual-support reranker (beats single-source outliers)
- Localizability-guided dynamic paradigm router
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from . import geo_math

__all__ = [
    "distance_aware_rerank",
    "geodesic_dbscan",
    "haversine_km",
    "route_paradigm",
]


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres (accurate at global scale)."""
    geo_math._validate_latlon(lat1, lon1)
    geo_math._validate_latlon(lat2, lon2)
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * (geo_math.EARTH_RADIUS_M / 1000.0) * math.asin(min(1.0, math.sqrt(a)))


def _build_neighbors(coords: list[tuple[float, float]], eps_km: float) -> list[list[int]]:
    n = len(coords)
    adj: list[list[int]] = [[i] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if haversine_km(coords[i][0], coords[i][1], coords[j][0], coords[j][1]) <= eps_km:
                adj[i].append(j)
                adj[j].append(i)
    return adj


def _expand_dbscan(adj: list[list[int]], min_samples: int) -> tuple[list[int], int]:
    n = len(adj)
    labels = [-1] * n
    visited = [False] * n
    cid = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        if len(adj[i]) < min_samples:
            continue
        labels[i] = cid
        queue = [nb for nb in adj[i] if nb != i]
        while queue:
            cur = queue.pop()
            if not visited[cur]:
                visited[cur] = True
                if len(adj[cur]) >= min_samples:
                    queue.extend(adj[cur])
            if labels[cur] == -1:
                labels[cur] = cid
        cid += 1
    return labels, cid


def geodesic_dbscan(
    points: Sequence[Mapping[str, Any]],
    *,
    eps_m: float = 500.0,
    min_samples: int = 2,
) -> dict[str, Any]:
    """Cluster candidate points on Earth using exact geodesic DBSCAN."""
    if not math.isfinite(eps_m) or eps_m <= 0.0:
        raise ValueError("eps_m must be finite and positive")
    if min_samples < 1:
        raise ValueError("min_samples must be >= 1")
    coords = [(float(p["lat"]), float(p["lon"])) for p in points]
    for lat, lon in coords:
        geo_math._validate_latlon(lat, lon)

    adj = _build_neighbors(coords, eps_m / 1000.0)
    labels, cluster_total = _expand_dbscan(adj, min_samples)

    clusters: list[dict[str, Any]] = []
    for k in range(cluster_total):
        members = [i for i, lab in enumerate(labels) if lab == k]
        c_lat = sum(coords[i][0] for i in members) / len(members)
        c_lon = sum(coords[i][1] for i in members) / len(members)
        rad_m = max(
            (haversine_km(c_lat, c_lon, coords[i][0], coords[i][1]) * 1000.0 for i in members),
            default=0.0,
        )
        sources = sorted({str(points[i].get("source") or "unknown") for i in members})
        clusters.append(
            {
                "cluster_id": k,
                "lat": round(c_lat, 7),
                "lon": round(c_lon, 7),
                "count": len(members),
                "radius_m": round(rad_m, 1),
                "sources": sources,
                "source_diversity": len(sources),
                "member_indices": members,
            }
        )
    clusters.sort(key=lambda c: (-c["source_diversity"], -c["count"], c["radius_m"]))
    noise = [i for i, lab in enumerate(labels) if lab == -1]
    return {"cluster_count": len(clusters), "clusters": clusters, "noise_indices": noise}


def distance_aware_rerank(
    candidates: Sequence[Mapping[str, Any]],
    *,
    sigma_km: float = 25.0,
    cross_source_weight: float = 0.40,
    same_source_weight: float = 0.10,
) -> list[dict[str, Any]]:
    """Rerank candidates using distance-kernel cross-source mutual support (GeoRanker)."""
    if not math.isfinite(sigma_km) or sigma_km <= 0.0:
        raise ValueError("sigma_km must be positive")
    if not candidates:
        return []
    parsed: list[dict[str, Any]] = []
    for row in candidates:
        lat, lon = float(row["lat"]), float(row["lon"])
        score = float(row.get("score", 0.5))
        geo_math._validate_latlon(lat, lon)
        if not math.isfinite(score):
            raise ValueError("candidate score must be finite")
        parsed.append({**dict(row), "lat": lat, "lon": lon, "score": score})

    two_s2 = 2.0 * sigma_km * sigma_km
    out: list[dict[str, Any]] = []
    for i, ci in enumerate(parsed):
        src_i = str(ci.get("source") or "unknown")
        support = 0.0
        agreeing_sources: set[str] = {src_i}
        for j, cj in enumerate(parsed):
            if i == j:
                continue
            dist_km = haversine_km(ci["lat"], ci["lon"], cj["lat"], cj["lon"])
            kernel = math.exp(-(dist_km * dist_km) / two_s2)
            if kernel < 1e-4:
                continue
            src_j = str(cj.get("source") or "unknown")
            weight = cross_source_weight if src_j != src_i else same_source_weight
            support += weight * max(0.0, cj["score"]) * kernel
            if dist_km <= sigma_km * 1.5:
                agreeing_sources.add(src_j)
        fused = ci["score"] + support
        out.append(
            {
                **ci,
                "support_bonus": round(support, 5),
                "fused_score": round(fused, 5),
                "agreeing_sources": sorted(agreeing_sources),
            }
        )
    out.sort(key=lambda r: (-r["fused_score"], -len(r["agreeing_sources"])))
    return out


def route_paradigm(
    *,
    localizability: float | None = None,
    ocr_hits: int = 0,
    is_indoor: bool = False,
    has_mountain_skyline: bool = False,
    has_street_furniture: bool = False,
    has_gps_exif: bool = False,
) -> dict[str, Any]:
    """Select the optimal geolocation execution paradigm (GeoRouter-style dynamic routing)."""
    if has_gps_exif:
        return {
            "paradigm": "exif_verify",
            "rails": ["forensics", "street", "match"],
            "reason": "EXIF GPS present; verify directly against street view before trusting.",
        }
    if is_indoor:
        return {
            "paradigm": "indoor_forensics",
            "rails": ["forensics", "decode_codes", "standards_filter", "indoor", "reverse"],
            "reason": "Indoor scene; prioritize QR/GS1/standards intersection and reflection/reference checks.",
        }
    if ocr_hits >= 2:
        return {
            "paradigm": "exact_text_first",
            "rails": ["ocr", "nominatim", "web_search", "street", "match"],
            "reason": "Dense readable signage; resolve exact toponyms/businesses before broad visual search.",
        }
    if has_mountain_skyline and not has_street_furniture:
        return {
            "paradigm": "terrain_skyline",
            "rails": ["plonk", "osm_corridor", "skyline", "sat_scan", "ray_intersect"],
            "reason": "Prominent terrain horizon without urban signage; run DEM corridor scan + roll-aware skyline fit.",
        }
    if localizability is not None and localizability >= 0.65:
        return {
            "paradigm": "street_vpr_snap",
            "rails": ["plonk", "geoclip", "street", "match", "spot_snap"],
            "reason": "High localizability prior; focus on fast street-view VPR + LightGlue/XFeat snap.",
        }
    return {
        "paradigm": "broad_hybrid_search",
        "rails": ["forensics", "cues_auto", "plonk", "geoclip", "overpass_intersect", "street", "match"],
        "reason": "Low-clue scene; combine global priors, street furniture, and OSM spatial intersections.",
    }
