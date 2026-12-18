"""Tests for GeoJSON/KML/HTML export, doctor readiness check, MCP server and CLI v3."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

from PIL import Image

import geo_rails
from geo_rails import doctor, export, mcp_server, pin


def _sample_case(tmp_path):
    proof = tmp_path / "proof.png"
    Image.new("RGB", (120, 80), (40, 90, 140)).save(proof)
    return {
        "title": "Test Case — Potsdam",
        "tier": "CONFIRMED",
        "label": "Potsdam Square",
        "lat": 52.3988,
        "lon": 13.0585,
        "heading_deg": 42.0,
        "hfov_deg": 60.0,
        "error_radius_m": 18.0,
        "error_ellipse": {
            "semi_major_80_m": 12.5,
            "semi_minor_80_m": 6.0,
            "major_axis_bearing_deg": 35.0,
        },
        "summary": "Verified via 4-ray intersection and street-view LightGlue lock.",
        "proof_path": str(proof),
        "candidates": [
            {"id": "h1", "label": "Potsdam Square", "status": "confirmed", "lat": 52.3988, "lon": 13.0585, "inliers": 62, "vpr_sim": 0.91},
            {"id": "h2", "label": "Rival Plaza", "status": "excluded", "lat": 52.4010, "lon": 13.0620, "inliers": 2, "vpr_sim": 0.31},
        ],
        "rays": [
            {"name": "spire", "near_lat": 52.3995, "near_lon": 13.0592, "far_lat": 52.4015, "far_lon": 13.0612}
        ],
    }


def test_export_geojson_kml_and_html(tmp_path):
    case = _sample_case(tmp_path)
    gj_path = tmp_path / "out.geojson"
    fc = export.export_geojson(case, gj_path)
    assert gj_path.is_file()
    roles = {f["properties"]["role"] for f in fc["features"]}
    assert {"winner", "uncertainty_ring", "camera_fov", "error_ellipse_80", "candidate", "alignment_ray"} == roles

    kml_path = tmp_path / "out.kml"
    kml_text = export.export_kml(case, kml_path)
    assert kml_path.is_file()
    root = ET.fromstring(kml_text)
    assert root.tag.endswith("kml")

    html_path = tmp_path / "report.html"
    export.export_html_report(case, html_path)
    content = html_path.read_text(encoding="utf-8")
    assert "<svg " in content
    assert "data:image/png;base64," in content
    assert "Potsdam Square" in content


def test_doctor_offline_report_and_secret_safety(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-do-not-print")
    rep = doctor.run_doctor(check_network=False, cache_dir=tmp_path)
    assert rep["ok"] is True
    assert rep["env_configured"]["OPENROUTER_API_KEY"] is True
    assert "sk-secret-do-not-print" not in json.dumps(rep)


def test_mcp_server_protocol_and_tools():
    init = mcp_server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init["result"]["serverInfo"]["name"] == "geo-rails"
    assert mcp_server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    listed = mcp_server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {"geo_doctor", "geo_shadow_finder", "geo_ray_intersect", "geo_standards_filter", "geo_decode_codes"}.issubset(names)

    call = mcp_server.handle_request({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "geo_standards_filter",
            "arguments": {"plug": "G", "drive_side": "left", "currency": "GBP"},
        },
    })
    assert call["result"]["isError"] is False
    parsed = json.loads(call["result"]["content"][0]["text"])
    assert [m["iso2"] for m in parsed["matches"]] == ["GB"]

    err_call = mcp_server.handle_request({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "nonexistent_tool", "arguments": {}},
    })
    assert err_call["result"]["isError"] is True

    # Non-object JSON-RPC payloads must return -32600 instead of raising AttributeError.
    bad_req = mcp_server.handle_request(["not", "an", "object"])
    assert bad_req["error"]["code"] == -32600
    bad_params = mcp_server.handle_request({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": "bad"})
    assert bad_params["error"]["code"] == -32602


def test_cli_v3_and_top_level_sdk_exports(capsys):
    assert hasattr(geo_rails, "find_shadow_bands")
    assert hasattr(geo_rails, "intersect_alignment_rays")
    assert hasattr(geo_rails, "BayesianLedger")
    parser = pin.build_parser()
    args = parser.parse_args(["standards", "--plug", "G", "--currency", "GBP"])
    rc = args.func(args)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["count"] == 1 and out["matches"][0]["iso2"] == "GB"


def test_detective_dispatch_v3_tools(tmp_path):
    from geo_rails import _detective_tools as dt
    from geo_rails.board import Board

    img = tmp_path / "q.jpg"
    Image.new("RGB", (640, 480), (100, 120, 140)).save(img)
    ctx = dt.ToolContext(
        query_image=img,
        out_dir=tmp_path,
        board=Board(tmp_path / "board.json", reset=True),
        image_size=(640, 480),
    )
    r_std = dt.dispatch("standards_filter", {"plug": "G", "drive_side": "left", "currency": "GBP"}, ctx)
    assert r_std.ok and r_std.payload["iso2"] == ["GB"]

    r_code = dt.dispatch("decode_codes", {"payload": "4901234567894"}, ctx)
    assert r_code.ok and r_code.payload["codes"][0]["countries"] == ["JP"]

    r_ray = dt.dispatch(
        "ray_intersect",
        {
            "rays": [
                {"name": "a", "lat": 51.501, "lon": -0.12, "bearing_deg": 0.0},
                {"name": "b", "lat": 51.500, "lon": -0.119, "bearing_deg": 90.0},
            ]
        },
        ctx,
    )
    assert r_ray.ok and r_ray.payload["candidate_id"] in ctx.board.candidates
