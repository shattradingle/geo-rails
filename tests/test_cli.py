import json

import pytest

from geo_rails import cli, cli_extra, cluster, pin
from geo_rails.overpass import Candidate


def test_parse_headings_and_anchor():
    assert cli.parse_headings("0, 90, 360") == (0, 90, 0)
    assert cli.parse_anchor("highway=residential") == cluster.Tag(
        "highway", "residential"
    )
    assert cli.parse_anchor("highway") == cluster.Tag("highway", None)
    assert cli.parse_near("natural=tree:30") == cluster.Nearby(
        cluster.Tag("natural", "tree"), 30
    )
    assert cli.parse_near("natural=tree") == cluster.Nearby(
        cluster.Tag("natural", "tree"), None
    )
    for bad in ("", "=x", "a="):
        with pytest.raises(pin.CliError):
            cli.parse_anchor(bad)
    for bad in ("0,,", "x", "0,y"):
        with pytest.raises(pin.CliError):
            cli.parse_headings(bad)
    with pytest.raises(pin.CliError):
        cli.parse_near("natural=tree:abc")
    with pytest.raises(pin.CliError):
        cli.parse_near("natural=tree:0")


def test_cluster_command_uses_spatial_query(capsys, monkeypatch):
    reply = cluster.ClusterReply(
        (
            cluster.ClusterPin(
                "way",
                7,
                51.58,
                -0.07,
                12.5,
                (("highway", "residential"),),
                8.0,
                ("natural",),
            ),
        ),
        cluster.PRIMARY,
        0.3,
    )
    seen = {}

    def fetch(bbox, anchor, nearby, radius, limit, **kwargs):
        seen.update(bbox=bbox, anchor=anchor, nearby=nearby, radius=radius, limit=limit)
        return reply

    monkeypatch.setattr(cli.cluster, "fetch_cluster", fetch)
    code = cli.main(
        [
            "cluster",
            "--bbox",
            "51.575,-0.085,51.595,-0.055",
            "--anchor",
            "highway=residential",
            "--near",
            "natural=tree:30",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["count"] == 1
    assert payload["endpoint"] == cluster.PRIMARY
    assert payload["pins"][0]["bearing_deg"] == 12.5
    assert seen["anchor"] == cluster.Tag("highway", "residential")
    assert seen["radius"] == 50.0


def test_cluster_command_legacy_tag_path(capsys, monkeypatch):
    cand = Candidate("node", 3, 51.58, -0.07, (("amenity", "bank"),))
    monkeypatch.setattr(cli.overpass, "fetch_candidates", lambda *a, **k: (cand,))
    code = cli.main(
        ["cluster", "--bbox", "51.575,-0.085,51.595,-0.055", "--tag", "amenity=bank"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["pins"][0]["label"] == "node/3"
    assert "endpoint" not in payload


def test_match_command_prints_ranking(capsys, monkeypatch):
    ranking = [
        {"path": "a.png", "combined_score": 0.9},
        {"path": "b.png", "combined_score": 0.1},
    ]
    monkeypatch.setattr(cli.match, "rank_candidates", lambda *a, **k: ranking)
    code = cli.main(["match", "--target", "t.png", "a.png", "b.png", "--top", "1"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert len(payload) == 1 and payload[0]["path"] == "a.png"


def test_match_command_reports_no_score(capsys, monkeypatch):
    monkeypatch.setattr(cli.match, "rank_candidates", lambda *a, **k: [])
    assert cli.main(["match", "--target", "t.png", "a.png"]) == 1
    assert json.loads(capsys.readouterr().out) == []


def test_loop_command_requires_near_and_calls_runner(capsys, monkeypatch):
    code = cli.main(["loop", "--target", "t.png", "--bbox", "51.58,-0.07,51.59,-0.06"])
    assert code == 2 and "CliError" in capsys.readouterr().out
    seen = {}

    def run(*args, **kwargs):
        seen["args"] = args
        return {"ranking": [{"path": "x", "combined_score": 1}]}

    monkeypatch.setattr(cli.loop, "run_loop", run)
    code = cli.main(
        [
            "loop",
            "--target",
            "t.png",
            "--bbox",
            "51.58,-0.07,51.59,-0.06",
            "--near",
            "natural=tree:30",
            "--refine",
        ]
    )
    assert code == 0
    assert seen["args"][2] == cluster.Tag("highway", "residential")
    assert seen["args"][3] == [cluster.Nearby(cluster.Tag("natural", "tree"), 30)]
    assert seen["args"][4] == 50.0
    assert json.loads(capsys.readouterr().out)["ranking"][0]["path"] == "x"


def test_verify_command_passes_headings(capsys, monkeypatch):
    seen = {}

    def verify(bbox, tags, limit, out_dir, heading, **kwargs):
        seen.update(headings=kwargs["headings"], heading=heading)
        return {"captures": [{"status": "ok"}]}

    monkeypatch.setattr(cli.pin, "run_verify", verify)
    code = cli.main(
        [
            "verify",
            "--bbox",
            "51.58,-0.07,51.59,-0.06",
            "--tag",
            "amenity=bank",
            "--headings",
            "0,90,180,270",
        ]
    )
    assert code == 0
    assert seen["headings"] == (0, 90, 180, 270)


def test_streetview_command_reports_capture(capsys, monkeypatch):
    from geo_rails.visual import CaptureResult

    monkeypatch.setattr(
        cli.streetview,
        "capture_streetview",
        lambda *a, **k: CaptureResult("ok", "x.png", 900, 600, 44.0),
    )
    assert cli.main(["streetview", "51.58", "-0.07"]) == 0
    assert json.loads(capsys.readouterr().out)["stddev"] == 44.0


def test_main_reports_command_errors(capsys, monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("rail broke")

    monkeypatch.setattr(cli.match, "rank_candidates", boom)
    assert cli.main(["match", "--target", "t.png", "a.png"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert "RuntimeError: rail broke" in payload["error"]


def test_run_verify_multi_heading_partial_failure(tmp_path, monkeypatch):
    cands = (Candidate("node", 1, 51.585, -0.070),)
    monkeypatch.setattr(pin.overpass, "fetch_candidates", lambda *a, **k: cands)
    monkeypatch.setattr(
        pin.sweep,
        "capture_pins_sweep",
        lambda points, headings, out_dir, **kw: (_pin_with_error(points[0][0]),),
    )
    manifest = pin.run_verify(
        (51.58, -0.08, 51.59, -0.06),
        (("amenity", "bank"),),
        1,
        tmp_path,
        headings=(0, 90),
    )
    assert manifest["headings"] == [0, 90]
    assert manifest["captures"][0]["status"] == "blank"
    assert "ok=0" in manifest["captures"][0]["detail"]


def _pin_with_error(label):
    from geo_rails import sweep

    return sweep.SweepPin(
        label,
        51.585,
        -0.07,
        (
            sweep.SweepShot(0, "blank", "a.png", 0.0),
            sweep.SweepShot(90, "blank", "b.png", 0.0),
        ),
    )


def test_run_verify_multi_heading_browser_failure(tmp_path, monkeypatch):
    cands = (Candidate("node", 1, 51.585, -0.070),)
    monkeypatch.setattr(pin.overpass, "fetch_candidates", lambda *a, **k: cands)

    def boom(*_a, **_k):
        raise RuntimeError("browser died")

    monkeypatch.setattr(pin.sweep, "capture_pins_sweep", boom)
    manifest = pin.run_verify(
        (51.58, -0.08, 51.59, -0.06),
        (("amenity", "bank"),),
        1,
        tmp_path,
        headings=(0, 90),
    )
    assert manifest["captures"][0]["status"] == "error"
    assert "browser died" in manifest["captures"][0]["error"]


def test_sat_command_prints_result(capsys, monkeypatch):
    from geo_rails import satellite

    result = satellite.SatResult(
        51.585, -0.07, 19, 19, "a.png", "b.png", 768, 768, 44.0, 0.2, False
    )
    monkeypatch.setattr(cli_extra.satellite, "stitch_satellite", lambda *a, **k: result)
    assert cli.main(["sat", "51.585", "-0.070", "--heading", "45"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["zoom"] == 19 and payload["width"] == 768


def test_reverse_command_reports_blocked(capsys, monkeypatch):
    payload = [{"engine": "bing", "status": "blocked_captcha", "image": "x.png"}]
    seen = {}

    def search_all(image, out_dir, **kwargs):
        seen.update(image=image, engines=kwargs["engines"])
        return payload

    monkeypatch.setattr(cli_extra.reverse, "search_all", search_all)
    assert cli.main(["reverse", "x.png", "--engine", "bing"]) == 1
    assert seen["engines"] == ("bing",)
    assert json.loads(capsys.readouterr().out)[0]["status"] == "blocked_captcha"


def test_match_command_forwards_matcher(capsys, monkeypatch):
    seen = {}
    monkeypatch.setattr(
        cli.match,
        "rank_candidates",
        lambda *a, **k: seen.update(k) or [{"combined_score": 1}],
    )
    assert cli.main(["match", "--target", "t.png", "a.png", "--matcher", "opencv"]) == 0
    assert seen["matcher"] == "opencv"
