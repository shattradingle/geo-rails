"""geo-rails: Autonomous visual geolocation engine with deterministic geometric proof.

Exports use PEP 562 lazy loading so lightweight PyTorch worker venvs
(which may omit ``requests`` or ``cv2``) can import internal submodules cleanly.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "0.16.0"

_EXPORTS: dict[str, tuple[str, str]] = {
    "AlignmentRay": (".ray_intersect", "AlignmentRay"),
    "BayesianLedger": (".evidence_bayes", "BayesianLedger"),
    "EvidenceItem": (".evidence_bayes", "EvidenceItem"),
    "SightingRay": (".ray_intersect", "SightingRay"),
    "WaybackRelease": (".wayback", "WaybackRelease"),
    "analyze_image_forensics": (".forensics", "analyze_image_forensics"),
    "bearing_between": (".geo_math", "bearing_between"),
    "calibrate_from_image": (".camera_calib", "calibrate_from_image"),
    "calibrate_from_vps": (".camera_calib", "calibrate_from_vps"),
    "classify_image_pair": (".indoor_clues", "classify_image_pair"),
    "compare_historical_tiles": (".wayback", "compare_historical_tiles"),
    "convert_datum": (".photogrammetry", "convert_datum"),
    "decode_codes_from_image": (".indoor_clues", "decode_codes_from_image"),
    "distance_aware_rerank": (".geo_ranker", "distance_aware_rerank"),
    "distance_from_size": (".photogrammetry", "distance_from_size"),
    "distance_m": (".geo_math", "distance_m"),
    "ellipse_polygon": (".ray_intersect", "ellipse_polygon"),
    "export_geojson": (".export", "export_geojson"),
    "export_html_report": (".export", "export_html_report"),
    "export_kml": (".export", "export_kml"),
    "fetch_wayback_catalog": (".wayback", "fetch_wayback_catalog"),
    "fetch_wayback_timeline": (".wayback", "fetch_wayback_timeline"),
    "filter_candidates_by_shadow": (".shadow_finder", "filter_candidates_by_shadow"),
    "filter_countries_by_standards": (".indoor_clues", "filter_countries_by_standards"),
    "find_line_intersections": (".osm_corridor", "find_line_intersections"),
    "find_shadow_bands": (".shadow_finder", "find_shadow_bands"),
    "geodesic_dbscan": (".geo_ranker", "geodesic_dbscan"),
    "haversine_km": (".geo_ranker", "haversine_km"),
    "interpret_code_payload": (".indoor_clues", "interpret_code_payload"),
    "intersect_alignment_rays": (".ray_intersect", "intersect_alignment_rays"),
    "intersect_segments": (".camera_calib", "intersect_segments"),
    "match_skyline": (".skyline", "match_skyline"),
    "match_skyline_roll": (".skyline", "match_skyline_roll"),
    "moon_illumination": (".celestial", "moon_illumination"),
    "moon_position": (".celestial", "moon_position"),
    "parse_filename_metadata": (".forensics", "parse_filename_metadata"),
    "predict_landmarks_in_frame": (".photogrammetry", "predict_landmarks_in_frame"),
    "rank_skyline_sites": (".skyline", "rank_skyline_sites"),
    "route_paradigm": (".geo_ranker", "route_paradigm"),
    "run_doctor": (".doctor", "run_doctor"),
    "sample_corridor_points": (".osm_corridor", "sample_corridor_points"),
    "scan_provenance_markers": (".forensics", "scan_provenance_markers"),
    "scan_road_geometry": (".osm_corridor", "scan_road_geometry"),
    "scan_terrain_corridor": (".skyline", "scan_terrain_corridor"),
    "select_wayback_releases": (".wayback", "select_wayback_releases"),
    "size_from_distance": (".photogrammetry", "size_from_distance"),
    "solar_twilight_times": (".celestial", "solar_twilight_times"),
    "solve_camera_from_spacing": (".photogrammetry", "solve_camera_from_spacing"),
    "solve_lat_from_day_length": (".celestial", "solve_lat_from_day_length"),
    "solve_trajectory": (".trajectory", "solve_trajectory"),
    "step_along_bearing": (".geo_math", "step_along_bearing"),
    "utc_offset_longitude_band": (".forensics", "utc_offset_longitude_band"),
}

__all__ = ["__version__", *sorted(_EXPORTS)]


def __getattr__(name: str) -> Any:
    spec = _EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = spec
    module = importlib.import_module(mod_name, __name__)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
