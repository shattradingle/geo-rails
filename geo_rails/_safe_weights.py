"""Zero-pickle security gate for auto-pulling open-source geo/VPR weights."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

HF_API_BASE = "https://huggingface.co/api/models"
HF_RESOLVE_BASE = "https://huggingface.co"
MAX_MODEL_BYTES = 2 * 1024**3  # 2.0 GiB disk/RAM safety ceiling
MAX_HEADER_BYTES = 16 * 1024 * 1024  # 16 MiB safetensors header cap
ALLOWED_WEIGHT_EXTS = frozenset({".safetensors"})
ALLOWED_META_EXTS = frozenset({".json", ".txt", ".md"})
FORBIDDEN_EXTS = frozenset({
    ".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib", ".npy", ".npz",
    ".py", ".pyc", ".sh", ".so", ".dll", ".dylib", ".exe", ".zip",
})
ALLOWED_DTYPES = frozenset({
    "F64", "F32", "F16", "BF16", "F8_E4M3", "F8_E5M2",
    "I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL",
})
PICKLE_MAGICS = (b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05", b"PK\x03\x04")
UNSAFE_DIFF_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"trust_remote_code\s*=\s*True"), "forbidden trust_remote_code=True"),
    (re.compile(r"\bpickle\.(?:load|loads|Unpickler)\b"), "forbidden pickle execution"),
    (re.compile(r"\btorch\.load\s*\("), "use safetensors instead of torch.load"),
    (re.compile(r"subprocess\.[a-zA-Z_]+\([^)]*shell\s*=\s*True"), "forbidden shell=True"),
    (re.compile(r"\bos\.(?:system|popen)\s*\("), "forbidden shell execution"),
    (re.compile(r"\bctypes\b"), "forbidden ctypes FFI"),
    (re.compile(r"\b__import__\s*\("), "forbidden dynamic __import__"),
    (re.compile(r"(?<![.\w])(?:eval|exec)\s*\("), "forbidden dynamic eval/exec"),
)
HF_REPO_RE = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")


class UnsafeWeightError(ValueError):
    """Raised whenever a repo, checkpoint, or patch violates zero-malware rules."""


@dataclass(frozen=True)
class RepoFileSpec:
    filename: str
    size_bytes: int
    sha256: str | None = None


@dataclass(frozen=True)
class RepoInspection:
    repo_id: str
    weight_files: tuple[RepoFileSpec, ...]
    meta_files: tuple[RepoFileSpec, ...]
    total_bytes: int


def is_pickle_or_archive(prefix: bytes) -> bool:
    """Detect Python pickle protocol streams or PyTorch zip checkpoints."""
    return any(prefix.startswith(magic) for magic in PICKLE_MAGICS)


def _validate_tensor_entry(name: str, entry: Any, data_len: int) -> None:
    if name == "__metadata__":
        if not isinstance(entry, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in entry.items()
        ):
            raise UnsafeWeightError("safetensors __metadata__ must map str -> str")
        return
    if not isinstance(entry, dict):
        raise UnsafeWeightError(f"tensor {name!r} metadata is not an object")
    dtype = entry.get("dtype")
    if dtype not in ALLOWED_DTYPES:
        raise UnsafeWeightError(f"tensor {name!r} has unsupported dtype {dtype!r}")
    shape = entry.get("shape")
    if not isinstance(shape, list) or not all(
        isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape
    ):
        raise UnsafeWeightError(f"tensor {name!r} has invalid shape {shape!r}")
    offsets = entry.get("data_offsets")
    if (not isinstance(offsets, list) or len(offsets) != 2
            or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)):
        raise UnsafeWeightError(f"tensor {name!r} has invalid data_offsets")
    start, end = offsets
    if start < 0 or end < start or end > data_len:
        raise UnsafeWeightError(f"tensor {name!r} offsets [{start}, {end}] exceed {data_len}")


def verify_safetensors(path: str | Path) -> dict[str, Any]:
    """Validate safetensors binary structure without deserializing executable objects."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"weight file missing: {target}")
    file_size = target.stat().st_size
    if file_size < 10:
        raise UnsafeWeightError(f"{target.name}: file too small to be valid safetensors")
    with target.open("rb") as fh:
        prefix = fh.read(8)
        if is_pickle_or_archive(prefix):
            raise UnsafeWeightError(f"{target.name}: pickle/zip payload disguised as safetensors")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len <= 0 or header_len > MAX_HEADER_BYTES or 8 + header_len > file_size:
            raise UnsafeWeightError(f"{target.name}: invalid safetensors header_len={header_len}")
        raw_header = fh.read(header_len)
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise UnsafeWeightError(f"{target.name}: malformed safetensors JSON header") from exc
    if not isinstance(header, dict):
        raise UnsafeWeightError(f"{target.name}: header JSON must be an object")
    data_len = file_size - 8 - header_len
    for name, entry in header.items():
        _validate_tensor_entry(str(name), entry, data_len)
    return header


def _classify_siblings(repo_id: str, raw_siblings: Any) -> RepoInspection:
    if not isinstance(raw_siblings, list) or not raw_siblings:
        raise UnsafeWeightError(f"{repo_id}: HF repo lists no files")
    weights: list[RepoFileSpec] = []
    meta: list[RepoFileSpec] = []
    total_bytes = 0
    for item in raw_siblings:
        if not isinstance(item, dict):
            continue
        rname = str(item.get("rfilename") or "")
        if not rname or rname.startswith("/") or ".." in Path(rname).parts:
            raise UnsafeWeightError(f"{repo_id}: unsafe path {rname!r}")
        ext = Path(rname).suffix.lower()
        if ext in {".py", ".sh", ".so", ".dll", ".dylib", ".exe", ".pkl", ".pickle"}:
            raise UnsafeWeightError(f"{repo_id}: executable/pickle file {rname!r} rejected")
        size = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
        sha = (item.get("lfs") or {}).get("sha256")
        if ext in ALLOWED_WEIGHT_EXTS:
            weights.append(RepoFileSpec(rname, size, str(sha) if sha else None))
            total_bytes += size
        elif ext in ALLOWED_META_EXTS and "/" not in rname:
            meta.append(RepoFileSpec(rname, size, str(sha) if sha else None))
            total_bytes += size
    if not weights:
        raise UnsafeWeightError(f"{repo_id}: no .safetensors weights available (refusing pickle formats)")
    if total_bytes > MAX_MODEL_BYTES:
        raise UnsafeWeightError(
            f"{repo_id}: total bytes {total_bytes} exceeds limit {MAX_MODEL_BYTES}",
        )
    return RepoInspection(repo_id, tuple(weights), tuple(meta), total_bytes)


def inspect_hf_repo(
    repo_id: str,
    *,
    timeout: float = 20.0,
    session: requests.Session | None = None,
) -> RepoInspection:
    """Verify via HF metadata API that a repo serves clean .safetensors <= 2 GiB."""
    if not HF_REPO_RE.match(repo_id):
        raise UnsafeWeightError(f"invalid HuggingFace repo id: {repo_id!r}")
    client = session or requests
    resp = client.get(f"{HF_API_BASE}/{repo_id}", params={"blobs": "true"}, timeout=timeout)
    if resp.status_code != 200:
        raise UnsafeWeightError(f"{repo_id}: HF API HTTP {resp.status_code}")
    payload = resp.json()
    if not isinstance(payload, dict):
        raise UnsafeWeightError(f"{repo_id}: non-object HF API payload")
    cfg = payload.get("config")
    if isinstance(cfg, dict) and cfg.get("auto_map"):
        raise UnsafeWeightError(f"{repo_id}: config declares auto_map (remote code execution)")
    return _classify_siblings(repo_id, payload.get("siblings"))


def _stream_to_handle(
    handle: Any, url: str, dest: Path, expected_sha256: str | None,
    timeout: float, client: Any, max_bytes: int,
) -> None:
    hasher = hashlib.sha256()
    seen = 0
    with handle, client.get(url, stream=True, timeout=timeout) as resp:
        if resp.status_code != 200:
            raise UnsafeWeightError(f"download HTTP {resp.status_code} for {url}")
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if not chunk:
                continue
            seen += len(chunk)
            if seen > max_bytes:
                raise UnsafeWeightError(f"download exceeded {max_bytes} bytes: {dest.name}")
            hasher.update(chunk)
            handle.write(chunk)
    if expected_sha256 and hasher.hexdigest().lower() != expected_sha256.lower():
        raise UnsafeWeightError(f"SHA256 mismatch on {dest.name}")


def _download_verified(
    url: str, dest: Path, expected_sha256: str | None, timeout: float,
    client: Any, max_bytes: int,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=dest.parent, prefix=f".{dest.name}.", delete=False)
    try:
        _stream_to_handle(handle, url, dest, expected_sha256, timeout, client, max_bytes)
        os.replace(handle.name, dest)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def _verify_staged_file(out_file: Path, repo_id: str) -> None:
    if out_file.suffix.lower() == ".safetensors":
        verify_safetensors(out_file)
    elif out_file.name == "config.json":
        cfg = json.loads(out_file.read_text(encoding="utf-8"))
        if isinstance(cfg, dict) and cfg.get("auto_map"):
            raise UnsafeWeightError(f"{repo_id}: config.json contains auto_map")


def pull_safe_hf_repo(
    repo_id: str,
    models_root: str | Path | None = None,
    *,
    timeout: float = 120.0,
    session: requests.Session | None = None,
) -> Path:
    """Download and verify an allowlisted safetensors repo into an isolated subdir."""
    spec = inspect_hf_repo(repo_id, timeout=min(timeout, 20.0), session=session)
    slug = repo_id.replace("/", "__")
    root = (
        Path(models_root)
        if models_root is not None
        else Path(os.environ.get("GEO_RAILS_MODELS_DIR", "./models/geo_rails_lab"))
    )
    target = root.expanduser() / slug
    stage = target.with_name(f".{slug}.staging")
    shutil.rmtree(stage, ignore_errors=True)
    client = session or requests
    try:
        for file_spec in (*spec.meta_files, *spec.weight_files):
            url = f"{HF_RESOLVE_BASE}/{repo_id}/resolve/main/{file_spec.filename}"
            out_file = stage / file_spec.filename
            _download_verified(url, out_file, file_spec.sha256, timeout, client, MAX_MODEL_BYTES)
            _verify_staged_file(out_file, repo_id)
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(stage, target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return target


LOCKED_HARNESS_PATHS = frozenset({
    "geo_rails/_safe_weights.py",
    "geo_rails/lab_score.py",
    "geo_rails/lab_budget.py",
    "geo_rails/lab_loop.py",
    "scripts/eval_blind.py",
    "scripts/replay_lab.py",
    "scripts/pull_exam.py",
    "scripts/auto_improve.py",
})


def audit_patch_safety(diff_text: str) -> list[str]:
    """Inspect modified/deleted headers and added lines for malware or tampering."""
    findings: list[str] = []
    current_file = "<diff>"
    for line in diff_text.splitlines():
        if line.startswith(("+++ b/", "--- a/")):
            path = line[6:].strip()
            if path in LOCKED_HARNESS_PATHS:
                findings.append(f"{path}: locked harness/verifier file cannot be modified or deleted")
            if line.startswith("+++ b/"):
                current_file = path
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        added = line[1:]
        if any(ext in added.lower() for ext in (".ckpt", ".pkl", ".pickle")):
            findings.append(f"{current_file}: references forbidden checkpoint extension")
        for pattern, msg in UNSAFE_DIFF_PATTERNS:
            if pattern.search(added):
                findings.append(f"{current_file}: {msg}")
    return findings
