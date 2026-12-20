"""A batched match can consume views staged by a preceding tool."""

from threading import Event

import pytest

from geo_rails import detective as det
from geo_rails._detective_tools_visual import parse_match
from geo_rails._visual_types import resolve_match_candidates


@pytest.mark.parametrize("source", ["street", "street_walk", "offstreet", "planning_photos"])
def test_match_waits_for_staging_but_independent_lookup_runs(tmp_path, monkeypatch, source):
    ctx = det.ToolContext(tmp_path / "query", tmp_path, det.Board(tmp_path / "board"))
    view = tmp_path / "ref.jpg"
    view.touch()
    independent = Event()
    matching = Event()

    def dispatch(name, args, context):
        if name == source:
            assert independent.wait(2)
            matching.wait(0.05)
            context.candidate_views["h01"] = [str(view)]
        elif name == "match":
            matching.set()
            paths, substituted = resolve_match_candidates(parse_match(args), context)
            assert paths == [str(view)] and substituted
        else:
            independent.set()
        return det.ToolResult(name, True, {})

    monkeypatch.setattr(det, "dispatch", dispatch)
    batch = [det.Action("", source, {}), det.Action("", "match", {"candidate_id": "h01"}),
             det.Action("", "nominatim", {})]
    results = det._execute(batch, ctx)
    assert [r.action for r in results] == [a.action for a in batch]
    assert all(r.ok for r in results)


def test_failed_staging_never_supplies_fake_views(tmp_path, monkeypatch):
    ctx = det.ToolContext(tmp_path / "query", tmp_path, det.Board(tmp_path / "board"))
    original = det.dispatch

    def dispatch(name, args, context):
        if name == "street":
            raise OSError("lookup failed")
        return original(name, args, context)

    monkeypatch.setattr(det, "dispatch", dispatch)
    batch = [det.Action("", "street", {}), det.Action("", "match", {"candidate_id": "h01"})]
    results = det._execute(batch, ctx)
    assert not any(r.ok for r in results)
    assert "lookup failed" in results[0].to_dict()["error"]
    assert "candidate_images must not be empty" in results[1].to_dict()["error"]


def test_explicit_images_do_not_wait_for_street(tmp_path, monkeypatch):
    ctx = det.ToolContext(tmp_path / "query", tmp_path, det.Board(tmp_path / "board"))
    started = Event()

    def dispatch(name, _args, _context):
        if name == "street":
            assert started.wait(2)
        else:
            started.set()
        return det.ToolResult(name, True, {})

    monkeypatch.setattr(det, "dispatch", dispatch)
    batch = [det.Action("", "street", {}), det.Action("", "match", {"candidate_images": ["ref"]})]
    assert all(r.ok for r in det._execute(batch, ctx))
