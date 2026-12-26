"""Optional StreetCLIP prior from catalog coordinates and a pinned GeoNames snapshot."""

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import _zeroshot, streetclip

# Only read the two JSON resources. No wheel installation or code imports.
GEONAMES_SHA256 = "a6bed16ccd0bcfe6a822541ef8fb3192fe40e14905c2cdef1f51a13232585329"
SHORTLIST_SIZE = 32


def _xyz(coords):
    lat, lon = np.deg2rad(coords).T
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))


@lru_cache(maxsize=1)
def _city_labels(wheel: Path, coords: tuple) -> tuple[str, ...]:
    with wheel.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != GEONAMES_SHA256:
            raise ValueError("expected the pinned geonamescache 3.0.0 wheel")
        with ZipFile(stream) as data:
            cities = list(json.loads(data.read("geonamescache/data/cities15000.json")).values())
            countries = json.loads(data.read("geonamescache/data/countries.json"))
    points = _xyz([(c["latitude"], c["longitude"]) for c in cities])
    population = np.array([c["population"] for c in cities])
    names = [f"{c['name']}, {countries[c['countrycode']]['name']}" for c in cities]
    return _assign_labels(coords, points, population, names)


def _assign_labels(coords, points, population, names):
    # Prefer the main city over adjacent suburbs. Chord distance handles the
    # antimeridian and is within a metre of arc distance at this 50 km cutoff.
    # The difference along any single axis bounds chord distance from
    # below. Search a slightly wider z band to keep cutoff rounding harmless.
    order = np.argsort(points[:, 2])
    z = points[order, 2]
    query = _xyz(coords)
    lo = np.searchsorted(z, query[:, 2] - 51 / 6371)
    hi = np.searchsorted(z, query[:, 2] + 51 / 6371)
    labels = []
    for point, start, stop in zip(query, lo, hi, strict=True):
        if start == stop:
            labels.append("")
            continue
        # Restore catalog order so equal weights keep the first city.
        indices = np.sort(order[start:stop])
        km2 = np.maximum(0, 2 - 2 * (points[indices] @ point)) * 6371**2
        weights = np.where(km2 <= 50**2, population[indices] / (100 + km2), 0)
        j = int(weights.argmax())
        labels.append(names[indices[j]] if weights[j] > 0 else "")
    return tuple(labels)


def _shortlist(ranked, labels, eligible):
    # Check each city's first eligible view, without decoding the entire catalog.
    shortlist = []
    for _, _, row in ranked:
        label = labels[row[1], row[2]]
        if label and label not in shortlist and eligible(row[0], row[4]):
            shortlist.append(label)
            if len(shortlist) == SHORTLIST_SIZE:
                break
    return shortlist


def rerank(
    query: Path, ranked: list, threshold: float, wheel: Path, *,
    eligible, bonuses=None, visual_weight: float = 0.65,
) -> list:
    """Adjust weak hits only. City names never supply a new pin or match evidence."""
    if not ranked:
        return ranked
    coords = tuple((row[1], row[2]) for _, _, row in ranked)
    unique = tuple(sorted(set(coords)))
    labels = dict(zip(unique, _city_labels(wheel, unique), strict=True))
    shortlist = _shortlist(ranked, labels, eligible)
    if len(shortlist) < 2:
        return ranked
    prompts = streetclip.build_prompts(shortlist)
    probs = _zeroshot.score_prompts(query, prompts, timeout=15)
    if not math.isclose(sum(probs), 1.0, abs_tol=1e-5):
        raise ValueError("invalid StreetCLIP probability mass")
    # Center on uniform probability and undo the CLIP logit scale. An unscored
    # area stays neutral. A single text prompt cannot supply geometric proof.
    prior = {name: math.log(max(p, 1e-12) * len(shortlist)) / 100
             for name, p in zip(shortlist, probs, strict=True)}

    def key(item):
        visual, geo, row = item
        if visual >= threshold:
            return (0, -visual)
        bonus = prior.get(labels[row[1], row[2]], 0.0)
        fused = bonuses.get(row[4], 0.0) if bonuses else 0.0
        return (1, -geo - visual_weight * visual - fused - bonus)

    return sorted(ranked, key=key)
