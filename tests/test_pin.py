import json

import pytest

from geo_rails import pin
from geo_rails.overpass import Candidate
from geo_rails.visual import CaptureResult


def test_parse_bbox_good_and_bad():
    assert pin.parse_bbox("51.58,-0.08,51.59,-0.06") == (51.58, -0.08, 51.59, -0.06)
    for bad in ("51.58,-0.08,51.59", "north,west,south,east", "51.6,-0.08,51.5,-0.06"):
        with pytest.raises(pin.CliError):
            pin.parse_bbox(bad)


def test_parse_tags_good_and_bad():
    assert pin.parse_tags(["amenity=bank", "shop=bank"]) == (
        ("amenity", "bank"),
        ("shop", "bank"),
    )
    with pytest.raises(pin.CliError):
        pin.parse_tags([])
    with pytest.raises(pin.CliError):
        pin.parse_tags(["amenity"])
    with pytest.raises(pin.CliError):
        pin.parse_tags(["=bank"])


def test_pin_filename_is_stable():
    cand = Candidate("node", 42, 51.5, -0.1)
    assert pin.pin_filename(3, cand) == "03_node_42.png"


def test_run_verify_keeps_partial_failure(tmp_path, monkeypatch):
    cands = (
        Candidate("node", 1, 51.585, -0.070),
        Candidate("way", 2, 51.586, -0.071),
    )
    monkeypatch.setattr(pin.overpass, "fetch_candidates", lambda *a, **k: cands)

    def fake_capture(lat, lon, heading, out, **_kw):
        if lat >= 51.586:
            raise RuntimeError("browser died")
        return CaptureResult("ok", str(out), 900, 600, 55.0, "ggpht_thumbnail")

    monkeypatch.setattr(pin.streetview, "capture_streetview", fake_capture)
    manifest = pin.run_verify(
        (51.58, -0.08, 51.59, -0.06), (("amenity", "bank"),), 2, tmp_path
    )
    assert [c["status"] for c in manifest["captures"]] == ["ok", "error"]
    assert "browser died" in manifest["captures"][1]["error"]
    saved = json.loads((tmp_path / "verify.json").read_text())
    assert saved["captures"][0]["osm_id"] == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_run_verify_no_candidates(tmp_path, monkeypatch):
    monkeypatch.setattr(pin.overpass, "fetch_candidates", lambda *a, **k: ())
    with pytest.raises(pin.CliError):
        pin.run_verify(
            (51.58, -0.08, 51.59, -0.06), (("amenity", "bank"),), 2, tmp_path
        )


def test_atomic_json_roundtrip(tmp_path):
    target = tmp_path / "deep" / "state.json"
    pin.atomic_json(target, {"a": 1})
    assert json.loads(target.read_text()) == {"a": 1}
    assert not list(target.parent.glob(".*.json"))


def test_parser_requires_tags_for_verify():
    with pytest.raises(SystemExit):
        pin.main(["verify", "--bbox", "51.58,-0.08,51.59,-0.06"])


def test_main_reports_cli_error(capsys):
    assert pin.main(["cluster", "--bbox", "bad", "--tag", "amenity=bank"]) == 2
    assert "CliError" in capsys.readouterr().out
