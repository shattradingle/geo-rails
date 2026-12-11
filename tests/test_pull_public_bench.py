"""Offline tests for the A6 public benchmark puller (mocked HF boundary)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from scripts import _bench_io as bench_io
from scripts import pull_public_bench as pb

PNG = b"\x89PNG\r\n\x1a\nfake-image"
JPEG = b"\xff\xd8\xff\xe0fake-jpeg"
GEOVISTA = "LibraTree/GeoVistaBench"
MAPBENCH = "GD-ML/MAPBench-V2"
GEOVISTA_FILES = (".gitattributes", "README.md", "payload.parquet",
                  "data/test/data-00000-of-00001.parquet", "dataset_info.json",
                  "preview_image/aa/panorama-aa.jpg")
MAPBENCH_FILES = ("README.md", "test_metadata_v2.jsonl",
                  "train_metadata_v2_sample6k.jsonl", "images/aa.jpg")


class FakeDeps:
    def __init__(self, rows: list[dict[str, Any]], *, fail: set[str] | None = None,
                 files: tuple[str, ...] = ("data/train.jsonl",)):
        self.rows = rows
        self.fail = fail or set()
        self.files = list(files)
        self.fetched: list[str] = []
        self.requested: list[str] = []

    def list_files(self, repo: str) -> list[str]:
        return self.files

    def load_rows(self, repo: str, name: str) -> list[dict[str, Any]]:
        self.requested.append(name)
        return self.rows

    def fetch_image(self, repo: str, ref: str, dest: Path) -> int:
        if ref in self.fail:
            raise OSError(f"fake image download failed: {ref}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"jpeg-bytes")
        self.fetched.append(ref)
        return len(b"jpeg-bytes")


class RepoDeps:
    def __init__(self, mapping: dict[str, dict[str, Any]]):
        self.mapping = mapping
        self.requested: dict[str, str] = {}

    def list_files(self, repo: str) -> list[str]:
        return self.mapping[repo].get("files", ["data/train.jsonl"])

    def load_rows(self, repo: str, name: str) -> list[dict[str, Any]]:
        self.requested[repo] = name
        behaviour = self.mapping[repo]
        if "error" in behaviour:
            raise OSError(behaviour["error"])
        return behaviour["rows"]

    def fetch_image(self, repo: str, ref: str, dest: Path) -> int:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"jpeg-bytes")
        return len(b"jpeg-bytes")


def _rows() -> list[dict[str, Any]]:
    return [
        {"id": "a01", "image": "images/a01.jpg", "lat": 51.5, "lon": -0.12,
         "country": "gb"},
        {"id": "a02", "image": {"path": "images/a02.png"},
         "latitude": 48.85, "longitude": 2.35},
        {"id": "a03", "image": "images/a03.jpg", "gt_lat": 35.68, "gt_lon": 139.69},
        {"id": "a04", "image": "images/a04.jpg", "gt_lat": -33.87, "gt_lon": 151.21},
        {"id": "a05", "image": "images/a05.jpg", "gt_lat": 40.71, "gt_lon": -74.0},
        {"id": "a06", "image": "images/a06.jpg", "gt_lat": -1.29, "gt_lon": 36.82},
        {"id": "bad1", "image": "images/bad1.jpg", "lat": 999.0, "lon": 0.0},
        {"id": "bad2", "image": "images/bad2.jpg", "gt_lat": 10.0},
        {"id": "bad3", "gt_lat": 1.0, "gt_lon": 2.0},
    ]


def _manifest_ids(path: Path) -> list[str]:
    return [json.loads(line)["id"] for line in path.read_text().splitlines() if line]


def _patch_listing(monkeypatch: pytest.MonkeyPatch,
                   responses: dict[str, Any]) -> list[str]:
    """Swap the SSRF-guarded GET for canned HF payloads, recording each URL."""
    calls: list[str] = []

    def fake_get(http: Any, url: str, **kwargs: Any) -> tuple[Any, bytes]:
        calls.append(url)
        payload = responses[url]
        if isinstance(payload, Exception):
            raise payload
        return object(), json.dumps(payload).encode("utf-8")

    monkeypatch.setattr(bench_io, "safe_get", fake_get)
    return calls


def test_list_remote_files_reads_siblings_because_tree_truncates(
        monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {"siblings": [{"rfilename": "data/test/data-00000-of-00001.parquet"},
                            {"rfilename": "dataset_info.json"},
                            {"rfilename": "preview_image/aa/panorama-aa.jpg"},
                            {"no_rfilename": True}]}
    calls = _patch_listing(monkeypatch, {bench_io.API_INFO.format(repo=GEOVISTA): payload})
    files = bench_io.list_remote_files(GEOVISTA)
    assert list(files) == ["data/test/data-00000-of-00001.parquet",
                           "dataset_info.json",
                           "preview_image/aa/panorama-aa.jpg"]
    assert calls == [bench_io.API_INFO.format(repo=GEOVISTA)]


def test_list_remote_files_falls_back_to_tree_without_siblings(
        monkeypatch: pytest.MonkeyPatch) -> None:
    tree = [{"type": "file", "path": "data/test.jsonl"},
            {"type": "directory", "path": "data"}, {"type": "file"}]
    calls = _patch_listing(monkeypatch, {
        bench_io.API_INFO.format(repo=GEOVISTA): {"id": "LibraTree/GeoVistaBench"},
        bench_io.API_TREE.format(repo=GEOVISTA): tree,
    })
    assert list(bench_io.list_remote_files(GEOVISTA)) == ["data/test.jsonl"]
    assert calls[-1] == bench_io.API_TREE.format(repo=GEOVISTA)


def test_list_remote_files_empty_listing_is_loud(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_listing(monkeypatch, {
        bench_io.API_INFO.format(repo=GEOVISTA): {"siblings": []},
        bench_io.API_TREE.format(repo=GEOVISTA): [],
    })
    with pytest.raises(OSError, match="no files"):
        bench_io.list_remote_files(GEOVISTA)


def test_list_remote_files_network_failure_names_repo(
        monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_listing(monkeypatch, {
        bench_io.API_INFO.format(repo=GEOVISTA):
            requests.RequestException("connection reset"),
    })
    with pytest.raises(OSError, match=GEOVISTA):
        bench_io.list_remote_files(GEOVISTA)


def test_metadata_filename_ignores_schema_sidecars() -> None:
    assert pb.metadata_filename(list(GEOVISTA_FILES)) == \
        "data/test/data-00000-of-00001.parquet"
    with pytest.raises(ValueError, match="metadata"):
        pb.metadata_filename(["dataset_info.json", "config.json", "README.md"])


def test_metadata_filename_prefers_test_split_over_train_sample() -> None:
    assert pb.metadata_filename(list(MAPBENCH_FILES)) == "test_metadata_v2.jsonl"
    assert pb.metadata_filename(
        ["train_metadata_v2_sample6k.jsonl", "test_metadata_v2.jsonl"]) == \
        "test_metadata_v2.jsonl"


def test_metadata_filename_prefers_jsonl_then_parquet() -> None:
    files = ["images/a01.jpg", "data/train.parquet", "data/train.jsonl"]
    assert pb.metadata_filename(files) == "data/train.jsonl"
    assert pb.metadata_filename(["x.parquet"]) == "x.parquet"
    with pytest.raises(ValueError, match="metadata"):
        pb.metadata_filename(["images/a01.jpg"])


def test_parse_item_reads_geovistabench_center_lonlat_as_lon_lat() -> None:
    row = {"id": "gv1", "prompt": "where?", "data_type": "urban",
           "preview": {"bytes": PNG, "path": None},
           "raw_image_path": "preview_image/aa/panorama-aa.jpg",
           "metadata": json.dumps({"center_lonlat": [116.397, 39.908],
                                   "location": "Beijing"})}
    item = pb.parse_item(row, source=GEOVISTA, fallback_id="fallback")
    assert (item.lat, item.lon) == (39.908, 116.397)
    assert item.image_bytes == PNG
    assert item.image_ref == ""
    assert "beijing" in item.tags


def test_parse_item_reads_geovistabench_preview_path_without_bytes() -> None:
    row = {"id": "gv2", "preview": {"bytes": None, "path": "images/gv2.jpg"},
           "metadata": {"center_lonlat": [-0.1276, 51.5072]}}
    item = pb.parse_item(row, source=GEOVISTA, fallback_id="f")
    assert item.image_ref == "images/gv2.jpg"
    assert (item.lat, item.lon) == (51.5072, -0.1276)
    assert item.stratum.startswith("lat+30")


def test_parse_item_reads_mapbench_v2_flat_columns() -> None:
    row = {"image": "images/552c.jpg", "country": "China", "city": "Xiamen",
           "latitude": 24.460466, "longitude": 118.091659}
    item = pb.parse_item(row, source=MAPBENCH, fallback_id="f")
    assert (item.lat, item.lon) == (24.460466, 118.091659)
    assert item.image_ref == "images/552c.jpg"
    assert item.tags[:1] == (item.stratum,)
    assert {"china", "xiamen"} <= set(item.tags)


def test_parse_item_rejects_malformed_metadata_json() -> None:
    row = {"id": "gv3", "image": "x.jpg", "metadata": "{not json"}
    with pytest.raises(ValueError, match="not valid JSON"):
        pb.parse_item(row, source=GEOVISTA, fallback_id="f")


def test_parse_item_rejects_out_of_range_center_lonlat() -> None:
    row = {"id": "gv4", "image": "x.jpg",
           "metadata": json.dumps({"center_lonlat": [200.0, 0.0]})}
    with pytest.raises(ValueError, match="gt_lon"):
        pb.parse_item(row, source=GEOVISTA, fallback_id="f")


def test_stratify_spreads_across_geo_buckets() -> None:
    coords = [(51.5, -0.12), (48.0, 2.0), (35.0, 139.0), (-33.0, 151.0)]
    items = [pb.parse_item({"id": f"i{index}", "image": f"img{index}.jpg", "lat": lat,
                            "lon": lon}, source="s", fallback_id=f"f{index}")
             for index, (lat, lon) in enumerate(coords)]
    picked = pb.stratify(items, 3)
    assert len(picked) == 3
    assert len({item.stratum for item in picked}) == 3
    assert [item.id for item in pb.stratify(items, 3)] == [item.id for item in picked]


@pytest.mark.parametrize(("lat", "lon"), [
    (999.0, 0.0), (-91.0, 0.0), (0.0, 181.0), (float("nan"), 0.0),
])
def test_parse_item_rejects_bad_coordinates(lat: float, lon: float) -> None:
    with pytest.raises((TypeError, ValueError)):
        pb.parse_item({"id": "x", "image": "a.jpg", "lat": lat, "lon": lon},
                      source="s", fallback_id="f")


def test_fetch_manifest_writes_valid_rows_and_rejects_bad_coords(tmp_path: Path) -> None:
    deps = FakeDeps(_rows())
    result = pb.fetch_manifest(tmp_path / "bench", limit=3, repos=("fake/ds",),
                               deps=deps)
    assert result["ok"] is True
    assert result["rows"] == 3
    assert result["rejected_rows"] == 3
    assert result["repo"] == "fake/ds"

    from scripts.eval_blind import load_manifest

    rows = load_manifest(result["manifest"])
    ids = {row.id for row in rows}
    assert "bad1" not in ids and "bad2" not in ids and "bad3" not in ids
    for row in rows:
        assert row.image.startswith("images/")
        assert (tmp_path / "bench" / row.image).is_file()
        assert row.source == "fake/ds"
        assert row.tags


def test_pull_is_deterministic_across_runs(tmp_path: Path) -> None:
    first = pb.fetch_manifest(tmp_path / "one", limit=4, repos=("fake/ds",),
                              deps=FakeDeps(_rows()))
    second = pb.fetch_manifest(tmp_path / "two", limit=4, repos=("fake/ds",),
                               deps=FakeDeps(_rows()))
    assert _manifest_ids(Path(first["manifest"])) == _manifest_ids(Path(second["manifest"]))
    assert pb.validate_manifest(first["manifest"])["rows"] == 4


def test_partial_image_failure_keeps_good_rows(tmp_path: Path) -> None:
    deps = FakeDeps(_rows(), fail={"images/a01.jpg"})
    result = pb.fetch_manifest(tmp_path / "partial", limit=6, repos=("fake/ds",),
                               deps=deps)
    assert result["image_failures"] == 1
    assert result["rows"] == 5
    assert "images/a01.jpg" not in deps.fetched


def test_all_images_failing_is_loud(tmp_path: Path) -> None:
    refs = {row.get("image") if isinstance(row.get("image"), str) else ""
            for row in _rows()}
    deps = FakeDeps(_rows(), fail=refs | {"images/a02.png"})
    with pytest.raises(RuntimeError, match="every image download failed"):
        pb.fetch_manifest(tmp_path / "dead", limit=2, repos=("fake/ds",), deps=deps)


def test_falls_back_to_second_repo(tmp_path: Path) -> None:
    deps = RepoDeps({
        "first/ds": {"error": "dataset is offline"},
        "second/ds": {"rows": _rows()},
    })
    result = pb.fetch_manifest(tmp_path / "fallback", limit=2,
                               repos=("first/ds", "second/ds"), deps=deps)
    assert result["repo"] == "second/ds"
    assert result["rows"] == 2
    assert any("first/ds" in failure for failure in result["prior_failures"])


def test_inline_image_bytes_are_written_with_sniffed_suffix(tmp_path: Path) -> None:
    rows = [{"id": "bin1", "image": PNG, "lat": 1.0, "lon": 2.0}]
    result = pb.fetch_manifest(tmp_path / "inline", limit=1, repos=("fake/ds",),
                               deps=FakeDeps(rows))
    row = json.loads(Path(result["manifest"]).read_text().splitlines()[0])
    assert row["image"].endswith(".png")
    assert (tmp_path / "inline" / row["image"]).read_bytes() == PNG


def test_manifest_skips_schema_json_and_uses_test_metadata(tmp_path: Path) -> None:
    rows = [{"image": "images/aa.jpg", "country": "China", "city": "Xiamen",
             "latitude": 24.46, "longitude": 118.09},
            {"image": "images/bb.jpg", "country": "Wales", "city": "Cardiff",
             "latitude": 51.48, "longitude": -3.18},
            {"image": "images/cc.jpg", "latitude": 500.0, "longitude": 0.0}]
    deps = FakeDeps(rows, files=MAPBENCH_FILES)
    result = pb.fetch_manifest(tmp_path / "mapbench", limit=2, repos=(MAPBENCH,),
                               deps=deps)
    assert deps.requested == ["test_metadata_v2.jsonl"]
    assert result["rows"] == 2
    assert result["rejected_rows"] == 1


def test_parse_item_merges_flat_and_nested_sources() -> None:
    row = {"id": "m1", "image": "x.jpg", "lat": 51.5,
           "metadata": json.dumps({"lon": -0.12})}
    item = pb.parse_item(row, source=GEOVISTA, fallback_id="f")
    assert (item.lat, item.lon) == (51.5, -0.12)


def test_parse_item_accepts_json_string_lonlat_pair() -> None:
    row = {"id": "m2", "image": "x.jpg",
           "metadata": {"center_lonlat": "[2.35, 48.85]"}}
    item = pb.parse_item(row, source=GEOVISTA, fallback_id="f")
    assert (item.lat, item.lon) == (48.85, 2.35)


def test_fetch_manifest_prefers_parquet_over_dataset_info(tmp_path: Path) -> None:
    rows = [{"id": "gv1", "data_type": "urban",
             "preview": {"bytes": JPEG, "path": None},
             "metadata": json.dumps({"center_lonlat": [116.397, 39.908]})}]
    deps = FakeDeps(rows, files=GEOVISTA_FILES)
    result = pb.fetch_manifest(tmp_path / "geo", limit=1, repos=(GEOVISTA,), deps=deps)
    assert deps.requested == ["data/test/data-00000-of-00001.parquet"]
    row = json.loads(Path(result["manifest"]).read_text().splitlines()[0])
    assert (row["gt_lat"], row["gt_lon"]) == (39.908, 116.397)
    assert row["image"].endswith(".jpg")
