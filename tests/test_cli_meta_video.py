import json

from geo_rails import cli, meta


def test_meta_list_cues_command(capsys, monkeypatch):
    monkeypatch.setattr(
        cli.meta,
        "list_cues",
        lambda: (meta.Cue("driving_side", ("left", "right"), ("UK",)),),
    )
    code = cli.main(["meta", "--list-cues"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["cues"][0]["key"] == "driving_side"
    assert payload["cues"][0]["values"] == ["left", "right"]


def test_meta_predict_passes_cues(capsys, monkeypatch):
    seen = {}

    def fake(image, cues, **kwargs):
        seen.update(image=image, cues=cues, top=kwargs["top"])
        return meta.HierarchicalResult(image, cues, (), (), (), (), 0.2, "ok")

    monkeypatch.setattr(cli.meta, "hierarchical_predict", fake)
    code = cli.main(
        ["meta", "x.png", "--cues", "driving_side:left,road_lines:white_edge"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert seen["cues"] == ("driving_side:left", "road_lines:white_edge")
    assert payload["status"] == "ok"


def test_meta_predict_abstention_exits_one(capsys, monkeypatch):
    monkeypatch.setattr(
        cli.meta,
        "hierarchical_predict",
        lambda image, cues, **_k: meta.HierarchicalResult(
            image, cues, (), (), (), (), 0.1, "unpinnable"
        ),
    )
    assert cli.main(["meta", "x.png", "--cues", "driving_side:left"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "unpinnable"


def test_video_command_passes_options(capsys, monkeypatch):
    seen = {}

    def fake(video, out_dir, top_k, fps, **kwargs):
        seen.update(
            video=video, out_dir=out_dir, top_k=top_k, fps=fps, onnx=kwargs["onnx"]
        )
        return {"frames": [{"rank": 1}], "audio": {"status": "absent"}}

    monkeypatch.setattr(cli.video, "extract_best_frames", fake)
    code = cli.main(
        ["video", "clip.mp4", "--out-dir", "/tmp/out", "--top-k", "2", "--fps", "2"]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert seen == {
        "video": "clip.mp4",
        "out_dir": "/tmp/out",
        "top_k": 2,
        "fps": 2.0,
        "onnx": str(cli.Path.home() / "tmp/geo/models/yolo11n.onnx"),
    }
    assert payload["frames"][0]["rank"] == 1
