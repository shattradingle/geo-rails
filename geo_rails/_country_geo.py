"""Offline 42-country bounding-box matcher for eliminated-region filtering and prior weighting."""

from __future__ import annotations

import math
from collections.abc import Mapping

Box = tuple[float, float, float, float]  # (min_lat, min_lon, max_lat, max_lon)

# Tight mainland sub-boxes aligned with furniture_meta.json (42 countries).
COUNTRY_BOXES: Mapping[str, tuple[Box, ...]] = {
    "United Kingdom": ((49.9, -6.4, 58.8, 1.8), (54.0, -8.2, 55.3, -5.4)),
    "Ireland": ((51.4, -10.5, 55.4, -6.0),),
    "France": ((42.3, -4.8, 51.1, 8.2),),
    "Germany": ((47.27, 5.87, 55.06, 15.04),),
    "Netherlands": ((50.75, 3.35, 53.55, 7.22),),
    "Belgium": ((49.50, 2.54, 51.51, 6.41),),
    "Switzerland": ((45.82, 5.96, 47.81, 10.49),),
    "Austria": ((46.37, 9.53, 49.02, 17.16),),
    "Spain": ((36.0, -9.3, 43.8, 3.3),),
    "Portugal": ((36.96, -9.5, 42.15, -6.19),),
    "Italy": ((36.6, 6.6, 47.1, 18.5),),
    "Poland": ((49.0, 14.1, 54.85, 24.15),),
    "Czechia": ((48.55, 12.09, 51.06, 18.86),),
    "Hungary": ((45.74, 16.11, 48.59, 22.90),),
    "Romania": ((43.62, 20.26, 48.27, 29.71),),
    "Croatia": ((42.39, 13.49, 46.55, 19.43),),
    "Greece": ((34.8, 19.37, 41.75, 29.65),),
    "Turkey": ((35.8, 26.0, 42.1, 44.8),),
    "Denmark": ((54.56, 8.07, 57.75, 12.70),),
    "Norway": ((57.96, 4.5, 65.5, 12.5), (65.0, 11.5, 71.2, 31.1)),
    "Sweden": ((55.34, 11.1, 62.5, 19.2), (62.5, 12.0, 69.06, 24.17)),
    "Finland": ((59.8, 20.5, 70.09, 31.59),),
    "Iceland": ((63.3, -24.5, 66.55, -13.5),),
    "Estonia": ((57.51, 21.77, 59.68, 28.21),),
    "Latvia": ((55.67, 20.97, 58.09, 28.24),),
    "Lithuania": ((53.90, 20.95, 56.45, 26.84),),
    "Russia": ((41.2, 27.0, 77.7, 179.9),),
    "United States": (
        (24.5, -124.8, 49.0, -66.9),
        (51.2, -179.1, 71.4, -129.9),
        (18.9, -160.3, 22.3, -154.8),
    ),
    "Canada": ((41.7, -141.0, 70.0, -52.6),),
    "Mexico": ((14.5, -117.1, 32.72, -86.7),),
    "Brazil": ((-33.75, -73.99, 5.27, -34.79),),
    "Colombia": ((-4.23, -79.0, 12.46, -66.87),),
    "Peru": ((-18.35, -81.33, -0.04, -68.65),),
    "Chile": ((-55.9, -75.6, -17.5, -66.4),),
    "Argentina": ((-55.1, -73.6, -21.78, -53.64),),
    "South Africa": ((-34.84, 16.45, -22.13, 32.89),),
    "Japan": ((24.0, 122.9, 45.55, 145.82),),
    "South Korea": ((33.11, 124.6, 38.61, 130.92),),
    "Taiwan": ((21.89, 120.03, 25.30, 122.01),),
    "Thailand": ((5.61, 97.34, 20.46, 105.64),),
    "Australia": ((-43.65, 113.3, -10.68, 153.64),),
    "New Zealand": ((-47.29, 166.4, -34.39, 178.57),),
}


def countries_at(lat: float, lon: float) -> tuple[str, ...]:
    """Return every country whose mainland box(es) contain (lat, lon)."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return ()
    return tuple(
        country
        for country, boxes in COUNTRY_BOXES.items()
        if any(min_lat <= lat <= max_lat and min_lon <= lon <= max_lon
               for min_lat, min_lon, max_lat, max_lon in boxes)
    )


def eliminated_country_at(lat: float, lon: float, eliminated: set[str]) -> str | None:
    """Return a label only when ALL matching countries at (lat, lon) are eliminated."""
    if not eliminated:
        return None
    hits = countries_at(lat, lon)
    if not hits:
        return None
    if all(country in eliminated for country in hits):
        return ", ".join(hits)
    return None


def country_plausibility(lat: float, lon: float, meta_scores: Mapping[str, float]) -> float:
    """Return strongest StreetCLIP country score among countries containing (lat, lon)."""
    if not meta_scores:
        return 0.0
    hits = countries_at(lat, lon)
    if not hits:
        return 0.0
    return max((float(meta_scores.get(country, 0.0)) for country in hits), default=0.0)


COUNTRY_ISO2: Mapping[str, str] = {
    "United Kingdom": "gb", "Ireland": "ie", "France": "fr", "Germany": "de",
    "Netherlands": "nl", "Belgium": "be", "Switzerland": "ch", "Austria": "at",
    "Spain": "es", "Portugal": "pt", "Italy": "it", "Poland": "pl",
    "Czechia": "cz", "Hungary": "hu", "Romania": "ro", "Croatia": "hr",
    "Greece": "gr", "Turkey": "tr", "Denmark": "dk", "Norway": "no",
    "Sweden": "se", "Finland": "fi", "Iceland": "is", "Estonia": "ee",
    "Latvia": "lv", "Lithuania": "lt", "Russia": "ru", "United States": "us",
    "Canada": "ca", "Mexico": "mx", "Brazil": "br", "Colombia": "co",
    "Peru": "pe", "Chile": "cl", "Argentina": "ar", "South Africa": "za",
    "Japan": "jp", "South Korea": "kr", "Taiwan": "tw", "Thailand": "th",
    "Australia": "au", "New Zealand": "nz",
}


def iso2_set(names: list[str] | tuple[str, ...] | set[str]) -> frozenset[str]:
    """Convert canonical country names (e.g. from meta/cues) to lowercase ISO2 codes."""
    return frozenset(COUNTRY_ISO2[n] for n in names if n in COUNTRY_ISO2)
