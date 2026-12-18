"""geo-rails: Autonomous visual geolocation engine with deterministic geometric proof."""

from __future__ import annotations

from .doctor import run_doctor
from .evidence_bayes import BayesianLedger, EvidenceItem
from .export import export_geojson, export_html_report, export_kml
from .geo_math import bearing_between, distance_m, step_along_bearing
from .indoor_clues import (
    classify_image_pair,
    decode_codes_from_image,
    filter_countries_by_standards,
    interpret_code_payload,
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

__version__ = "0.15.0"

__all__ = [
    "AlignmentRay",
    "BayesianLedger",
    "EvidenceItem",
    "SightingRay",
    "__version__",
    "bearing_between",
    "classify_image_pair",
    "convert_datum",
    "decode_codes_from_image",
    "distance_from_size",
    "distance_m",
    "ellipse_polygon",
    "export_geojson",
    "export_html_report",
    "export_kml",
    "filter_candidates_by_shadow",
    "filter_countries_by_standards",
    "find_shadow_bands",
    "interpret_code_payload",
    "intersect_alignment_rays",
    "match_skyline",
    "match_skyline_roll",
    "predict_landmarks_in_frame",
    "rank_skyline_sites",
    "run_doctor",
    "scan_terrain_corridor",
    "size_from_distance",
    "solve_camera_from_spacing",
    "step_along_bearing",
]
