"""Network boundary for the public benchmark puller: timed, code-free HF reads."""

from __future__ import annotations

import importlib
import json
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from geo_rails._offstreet_safe import safe_get

API_INFO = "https://huggingface.co/api/datasets/{repo}"
API_TREE = "https://huggingface.co/api/datasets/{repo}/tree/main?recursive=1"
NET_TIMEOUT = 30.0
MAX_IMAGE_BYTES = 25_000_000
MAX_LISTING_BYTES = 8_000_000


@dataclass(frozen=True)
class Deps:
    """Injectable network boundary: tests swap all three callables."""

    list_files: Callable[[str], Sequence[str]]
    load_rows: Callable[[str, str], Sequence[Mapping[str, Any]]]
    fetch_image: Callable[[str, str, Path], int]


def write_bytes(dest: Path, data: bytes) -> int:
    """Small atomic file write used for metadata, manifests and images."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.",
                                         delete=False)
    try:
        with handle:
            handle.write(data)
        os.replace(handle.name, dest)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
    return len(data)


def _listing_json(repo: str, url: str, http: requests.Session) -> Any:
    try:
        _, data = safe_get(http, url, timeout=NET_TIMEOUT, max_bytes=MAX_LISTING_BYTES)
    except (requests.RequestException, OSError, ValueError) as exc:
        raise OSError(f"dataset listing failed for {repo} ({url}): {exc}") from exc
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{repo}: listing is not JSON: {exc}") from exc


def _sibling_files(repo: str, http: requests.Session) -> list[str]:
    """Full file list from /api/datasets/{repo}; the tree caps at 1000 entries."""
    payload = _listing_json(repo, API_INFO.format(repo=repo), http)
    if not isinstance(payload, Mapping):
        raise TypeError(f"{repo}: dataset info must be a JSON object")
    siblings = payload.get("siblings")
    if not isinstance(siblings, list):
        return []
    names: list[str] = []
    for entry in siblings:
        name = entry.get("rfilename") if isinstance(entry, Mapping) else None
        if isinstance(name, str) and name:
            names.append(name)
    return names


def _tree_files(repo: str, http: requests.Session) -> list[str]:
    payload = _listing_json(repo, API_TREE.format(repo=repo), http)
    if not isinstance(payload, list):
        raise TypeError(f"{repo}: dataset tree must be a list")
    return [str(entry["path"]) for entry in payload
            if isinstance(entry, Mapping) and entry.get("type") == "file"
            and isinstance(entry.get("path"), str)]


def list_remote_files(repo: str) -> Sequence[str]:
    """Siblings first; the recursive tree can spend its 1000 entries on dirs only."""
    with requests.Session() as http:
        files = _sibling_files(repo, http)
        if not files:
            files = _tree_files(repo, http)
    if not files:
        raise OSError(f"{repo}: dataset listing returned no files")
    return files


def parse_metadata(path: Path, name: str) -> list[Mapping[str, Any]]:
    suffix = name.lower().rsplit(".", 1)[-1]
    if suffix in {"json", "jsonl"}:
        text = path.read_text(encoding="utf-8")
        rows: Any = None
        if suffix == "jsonl":
            rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
            if isinstance(payload, list):
                rows = payload
            elif isinstance(payload, Mapping):
                rows = payload.get("data") or payload.get("rows")
        if not isinstance(rows, list):
            raise TypeError(f"{name}: metadata root must be a row list")
        return [row for row in rows if isinstance(row, Mapping)]
    try:
        parquet: Any = importlib.import_module("pyarrow.parquet")
    except ImportError as exc:  # pragma: no cover - parquet support is optional
        raise RuntimeError(
            f"{name} is parquet and pyarrow is not installed; install pyarrow "
            "or pick a repo with jsonl/json metadata") from exc
    return [row for row in parquet.read_table(path).to_pylist()
            if isinstance(row, Mapping)]


def _hub() -> tuple[Any, Any]:
    """Import the optional HF client late so listing/parsing work without it."""
    try:
        return (importlib.import_module("huggingface_hub"),
                importlib.import_module("huggingface_hub.errors"))
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "huggingface_hub is required to download dataset files; install it "
            "with `pip install huggingface_hub`") from exc


def hub_download(repo: str, filename: str) -> Path:
    hub, hub_errors = _hub()
    try:
        cached = hub.hf_hub_download(repo, filename, repo_type="dataset",
                                     etag_timeout=NET_TIMEOUT)
    except hub_errors.GatedRepoError as exc:
        raise RuntimeError(
            f"{repo} is gated: accept its terms at https://huggingface.co/datasets/{repo} "
            "before pulling (no bypass attempted)") from exc
    except (OSError, hub_errors.EntryNotFoundError, ValueError) as exc:
        raise OSError(f"{repo}/{filename} download failed: {exc}") from exc
    return Path(cached)


def load_remote_rows(repo: str, filename: str) -> Sequence[Mapping[str, Any]]:
    return parse_metadata(hub_download(repo, filename), filename)


def fetch_remote_image(repo: str, ref: str, dest: Path) -> int:
    if ref.startswith(("http://", "https://")):
        with requests.Session() as http:
            try:
                _, data = safe_get(http, ref, timeout=NET_TIMEOUT,
                                   max_bytes=MAX_IMAGE_BYTES)
            except (requests.RequestException, OSError, ValueError) as exc:
                raise OSError(f"image download failed {ref}: {exc}") from exc
        if not data:
            raise ValueError(f"image empty or over {MAX_IMAGE_BYTES} bytes: {ref}")
        return write_bytes(dest, data)
    return write_bytes(dest, hub_download(repo, ref).read_bytes())


def real_deps() -> Deps:
    return Deps(list_remote_files, load_remote_rows, fetch_remote_image)
