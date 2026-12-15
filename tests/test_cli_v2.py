import argparse
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from geo_rails import cli, cli_v2, cues_auto, sat_scan, solver

V2 = ("intake", "geoclip", "plonk", "street", "sun", "skyline", "pose",
      "sat-scan", "cues", "board", "solve")


def test_help_registers_v1_and_v2_subcommands():
    parser = cli.build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    expected = set(V2) | {"crop", "region", "cluster", "sat", "reverse",
                          "streetview", "verify", "match", "loop", "meta", "video"}
    assert expected <= set(sub.choices)


def test_intake_prior_and_street_dispatch(capsys, monkeypatch):
    monkeypatch.setattr(cli_v2.ocr_anchor, "extract_and_resolve",
                        lambda *a, **k: {"pins": [], "lines": ["SHOP"]})
    assert cli.main(["intake", "x.png"]) == 0
    assert json.loads(capsys.readouterr().out)["lines"] == ["SHOP"]

    class Result:
        hotspots = (object(),)
        backend = "fake"
        latency_s = 0.1

        def to_dict(self):
            return {"hotspots": [1], "backend": self.backend}

    monkeypatch.setattr(cli_v2.geoclip, "predict_geoclip",
                        lambda *a, **k: Result())
    assert cli.main(["geoclip", "x.png"]) == 0
    assert json.loads(capsys.readouterr().out)["hotspots"] == [1]

    monkeypatch.setattr(cli_v2.plonk, "predict_plonk", lambda *a, **k: Result())
    assert cli.main(["plonk", "x.png"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == "fake"

    monkeypatch.setattr(cli_v2.street_api, "fetch_street_views",
                        lambda *a, **k: [{"status": "ok", "path": "a.jpg"}])
    assert cli.main(["street", "51.5", "-0.1", "--out-dir", "/tmp/x"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["status"] == "ok"


def test_physics_cues_and_scan_dispatch(capsys, monkeypatch):
    assert cli.main(["sun", "--lat", "51.5", "--lon", "-0.1",
                     "--date", "2026-06-21"]) == 0
    assert "azimuth_deg" in json.loads(capsys.readouterr().out)

    class Grid:
        zoom = 11
        elevations = np.zeros((2, 2))

    monkeypatch.setattr(cli_v2.skyline, "fetch_dem_mosaic", lambda *a, **k: Grid())
    monkeypatch.setattr(cli_v2.skyline, "raycast_horizon",
                        lambda *a, **k: np.array([0.0, 1.0, 2.0]))
    assert cli.main(["skyline", "--lat", "51.5", "--lon", "-0.1"]) == 0
    assert json.loads(capsys.readouterr().out)["horizon_max_deg"] == 2.0

    monkeypatch.setattr(cli_v2.pose, "solve_pose",
                        lambda *a, **k: {"reproj_rms_px": 1.0, "lat": 51.5})
    marks = json.dumps([["A", 1, 2, 51.5, -0.1, 10], ["B", 3, 4, 51.6, -0.2, 12],
                        ["C", 5, 6, 51.7, -0.3, 14], ["D", 7, 8, 51.8, -0.4, 16]])
    assert cli.main(["pose", "--landmarks", marks, "--width", "800",
                     "--height", "600"]) == 0
    assert json.loads(capsys.readouterr().out)["lat"] == 51.5

    cell = sat_scan.CellScore(51.5, -0.1, (0, 0, 1, 1), 0.9, 0.2, "t.png", 17, 1, 2)
    monkeypatch.setattr(cli_v2.sat_scan, "scan_bbox", lambda *a, **k: (cell,))
    assert cli.main(["sat-scan", "--bbox", "51.4,-0.2,51.6,0.0", "--query", "pier"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["score"] == 0.9

    detection = cues_auto.Detection("plates", "white_front_yellow_rear",
                                    0.9, 0.2, "", 1.0)
    extraction = cues_auto.CueExtraction("x.png", (detection,), (), {}, {})
    monkeypatch.setattr(cli_v2.cues_auto, "extract_visual_cues",
                        lambda *a, **k: extraction)
    assert cli.main(["cues", "x.png"]) == 0
    assert json.loads(capsys.readouterr().out)["hard_cues"][0]["value"] == "white_front_yellow_rear"


def test_board_and_solve_dispatch(capsys, monkeypatch, tmp_path):
    path = tmp_path / "board.json"
    assert cli.main(["board", "--path", str(path), "--add", "c1", "Lab",
                     "51.5", "-0.1"]) == 1
    final = json.loads(capsys.readouterr().out)["final"]
    assert final["tier"] == "ABSTAIN"
    assert final["top_hypothesis"] == "c1"

    def fake_solve(*args, **kwargs):
        return {"decision": {"tier": "STRONG"}, "final": {"winner": "c1"},
                "warnings": []}

    monkeypatch.setattr(cli_v2.solver, "solve_media", fake_solve)
    assert cli.main(["solve", "x.png", "--out-dir", str(tmp_path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["decision"]["tier"] == "STRONG"
    assert payload["solve_json"].endswith("solve.json")


def test_solve_without_out_dir_uses_per_image_dir(capsys, monkeypatch, tmp_path):
    image = tmp_path / "query.png"
    Image.new("RGB", (8, 8), (5, 5, 5)).save(image)
    seen = {}

    def fake_solve(media, out_dir, **kwargs):
        seen["out_dir"] = Path(out_dir)
        return {"decision": {"tier": "WEAK"}, "final": {"winner": "h01"},
                "warnings": []}

    monkeypatch.setattr(cli_v2.solver, "solve_media", fake_solve)
    assert cli.main(["solve", str(image)]) == 0
    payload = json.loads(capsys.readouterr().out)
    expected = solver.default_out_dir(image)
    assert seen["out_dir"] == expected
    assert payload["solve_json"] == str(expected / "solve.json")


def test_sun_requires_shadow_hit(capsys, monkeypatch):
    monkeypatch.setattr(cli_v2.chronoloc, "solve_time_from_shadow",
                        lambda *a, **k: [])
    code = cli.main(["sun", "--lat", "51.5", "--lon", "-0.1", "--date",
                     "2026-06-21", "--shadow-bearing", "45"])
    assert code == 1 and json.loads(capsys.readouterr().out)["windows"] == []


def test_bad_landmarks_is_loud():
    with pytest.raises(TypeError):
        cli_v2._landmarks('[{"px": 1}]')
