"""geo-rails: Autonomous visual geolocation engine with deterministic geometric proof."""

from __future__ import annotations

from .celestial import (
    moon_illumination,
    moon_position,
    solar_twilight_times,
    solve_lat_from_day_length,
)
from .doctor import run_doctor
from .evidence_bayes import BayesianLedger, EvidenceItem
from .export import export_geojson, export_html_report, export_kml
from .forensics import (
    analyze_image_forensics,
    parse_filename_metadata,
    scan_provenance_markers,
    utc_offset_longitude_band,
)
from .geo_math import bearing_between, distance_m, step_along_bearing
from .geo_ranker import (
    distance_aware_rerank,
    geodesic_dbscan,
    haversine_km,
    route_paradigm,
)
from .indoor_clues import (
    classify_image_pair,
    decode_codes_from_image,
    filter_countries_by_standards,
    interpret_code_payload,
)
from .osm_corridor import (
    find_line_intersections,
    sample_corridor_points,
    scan_road_geometry,
)
from .photogrammetry import (
    convert_datum,
    distance_from_size,
    predict_landmarks_in_frame,
    size_from_distance,
    solve_camera_from_spacing,
)
from .ray_intersect import (
    AlignmentRay,
    SightingRay,
    ellipse_polygon,
    intersect_alignment_rays,
)
from .shadow_finder import filter_candidates_by_shadow, find_shadow_bands
from .skyline import (
    match_skyline,
    match_skyline_roll,
    rank_skyline_sites,
    scan_terrain_corridor,
)
from .wayback import (
    WaybackRelease,
    compare_historical_tiles,
    fetch_wayback_catalog,
    fetch_wayback_timeline,
    select_wayback_releases,
)

__version__ = "0.16.0"

__all__ = [
    "AlignmentRay",
    "BayesianLedger",
    "EvidenceItem",
    "SightingRay",
    "WaybackRelease",
    "__version__",
    "analyze_image_forensics",
    "bearing_between",
    "classify_image_pair",
    "compare_historical_tiles",
    "convert_datum",
    "decode_codes_from_image",
    "distance_aware_rerank",
    "distance_from_size",
    "distance_m",
    "ellipse_polygon",
    "export_geojson",
    "export_html_report",
    "export_kml",
    "fetch_wayback_catalog",
    "fetch_wayback_timeline",
    "filter_candidates_by_shadow",
    "filter_countries_by_standards",
    "find_line_intersections",
    "find_shadow_bands",
    "geodesic_dbscan",
    "haversine_km",
    "interpret_code_payload",
    "intersect_alignment_rays",
    "match_skyline",
    "match_skyline_roll",
    "moon_illumination",
    "moon_position",
    "parse_filename_metadata",
    "predict_landmarks_in_frame",
    "rank_skyline_sites",
    "route_paradigm",
    "run_doctor",
    "sample_corridor_points",
    "scan_provenance_markers",
    "scan_road_geometry",
    "scan_terrain_corridor",
    "select_wayback_releases",
    "size_from_distance",
    "solar_twilight_times",
    "solve_camera_from_spacing",
    "solve_lat_from_day_length",
    "step_along_bearing",
    "utc_offset_longitude_band",
]
