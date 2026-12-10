"""Spatial-consensus spot-snap pick: chain-store / repeated-facade aliasing."""

from __future__ import annotations

from geo_rails._snap_consensus import consensus_pick
from geo_rails._spot_snap import SnapView, SnapWinner

BASE = (51.5000, -0.1000)
FAR = (51.5300, -0.1000)  # ~3.3 km north: a lookalike chain store


def _w(lat: float, lon: float, inliers: int, pano: str, decision: str = "PLAUSIBLE") -> SnapWinner:
    view = SnapView(f"/x/{pano}.jpg", lat, lon, 0.0, pano)
    return SnapWinner(view, inliers, 0.5, 0.5, decision)


def test_empty_returns_none() -> None:
    assert consensus_pick([]) is None


def test_hard_lock_top1_is_kept_even_if_cluster_exists() -> None:
    top = _w(*FAR, 40, "far", "LOCK")
    cluster = [_w(BASE[0] + i * 1e-4, BASE[1], 20, f"b{i}") for i in range(3)]
    assert consensus_pick([top, *cluster]) is top


def test_lone_lookalike_loses_to_supported_cluster() -> None:
    top = _w(*FAR, 18, "far")  # one strong-ish frame, no neighbours
    cluster = [_w(BASE[0] + i * 1e-4, BASE[1], 14, f"b{i}") for i in range(3)]  # within ~22 m
    pick = consensus_pick([top, *cluster])
    assert pick is not top
    assert pick is not None and pick.view.panoid in {"b0", "b1", "b2"}


def test_headings_of_one_pano_do_not_fake_a_cluster() -> None:
    top = _w(*FAR, 18, "far")
    same_pano = [_w(*BASE, 14, "b0") for _ in range(4)]  # 4 headings, one panorama
    assert consensus_pick([top, *same_pano]) is top


def test_thin_margin_keeps_top1() -> None:
    top = _w(*FAR, 30, "far")  # sqrt(30)=5.48
    pair = [_w(*BASE, 9, "b0"), _w(BASE[0] + 1e-4, BASE[1], 9, "b1")]  # 3+3=6.0 < 5.48*1.25
    assert consensus_pick([top, *pair]) is top


def test_below_min_inliers_frames_are_ignored() -> None:
    top = _w(*FAR, 10, "far")
    weak = [_w(BASE[0] + i * 1e-4, BASE[1], 3, f"b{i}") for i in range(5)]
    assert consensus_pick([top, *weak]) is top
