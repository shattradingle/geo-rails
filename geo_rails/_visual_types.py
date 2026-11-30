"""Typed argument and outcome shapes shared by the visual detective tools."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StreetArgs:
    lat: float
    lon: float
    radius_m: float
    max_views: int
    candidate_id: str
    pitch: float = 0.0
    fov: float = 90.0


@dataclass(frozen=True)
class MatchArgs:
    query_image: str
    candidate_images: tuple[str, ...]
    candidate_id: str
    timeout: float
    auto_mask: bool


@dataclass(frozen=True)
class MatchOutcome:
    ranking: list[dict[str, object]]
    inliers: int
    decision: str
    artifact: str
    score: float
