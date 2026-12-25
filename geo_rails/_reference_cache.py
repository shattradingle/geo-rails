"""Fast exact float32 memmap cache for MegaLoc SQLite reference indexes."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

CACHE_VERSION = 1
_MAX_MEM_ENTRIES = 2
_MEM_CACHE: dict[Path, tuple[tuple[int, int, int], tuple[int, int | None], list[tuple], np.ndarray]] = {}


def sidecar_paths(index: Path) -> tuple[Path, Path]:
    """Return (vector_npy_path, metadata_json_path) next to the SQLite index."""
    return (
        index.with_name(f"{index.name}.vec.npy"),
        index.with_name(f"{index.name}.rows.json"),
    )


def _stat_key(index: Path) -> tuple[int, int, int]:
    st = index.stat()
    return (st.st_size, st.st_mtime_ns, st.st_ino)


def _sql_stamp(index: Path) -> tuple[int, int | None]:
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        count, max_rowid = db.execute("SELECT count(*), max(rowid) FROM megaloc_v1").fetchone()
    return int(count), None if max_rowid is None else int(max_rowid)


def _store_mem(
    resolved: Path,
    sk: tuple[int, int, int],
    stamp: tuple[int, int | None],
    rows: list[tuple],
    matrix: np.ndarray,
) -> None:
    if resolved not in _MEM_CACHE and len(_MEM_CACHE) >= _MAX_MEM_ENTRIES:
        _MEM_CACHE.pop(next(iter(_MEM_CACHE)))
    _MEM_CACHE[resolved] = (sk, stamp, rows, matrix)


def _load_sidecar(
    index: Path,
    sk: tuple[int, int, int],
    stamp: tuple[int, int | None],
) -> tuple[list[tuple], np.ndarray] | None:
    vec_path, meta_path = sidecar_paths(index)
    if not (vec_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            not isinstance(meta, dict)
            or meta.get("version") != CACHE_VERSION
            or meta.get("stat") != list(sk)
            or meta.get("sql_stamp") != list(stamp)
        ):
            return None
        raw_rows = meta.get("rows")
        if not isinstance(raw_rows, list) or len(raw_rows) != stamp[0]:
            return None
        rows = [tuple(r) for r in raw_rows]
        matrix = np.load(vec_path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if matrix.ndim != 2 or matrix.dtype != np.dtype("<f4") or matrix.shape[0] != len(rows):
        return None
    return rows, matrix


def _build_from_sqlite(index: Path) -> tuple[list[tuple], np.ndarray]:
    rows: list[tuple] = []
    vectors: list[np.ndarray] = []
    with closing(sqlite3.connect(index.as_uri() + "?mode=ro", uri=True)) as db:
        cursor = db.execute("SELECT path,lat,lon,source,digest,vector FROM megaloc_v1 ORDER BY rowid")
        for row in cursor:
            rows.append(row[:-1])
            vectors.append(np.frombuffer(row[-1], dtype="<f4"))
    if not vectors:
        return [], np.empty((0, 0), dtype="<f4")
    matrix = np.ascontiguousarray(np.stack(vectors), dtype="<f4")
    if not np.isfinite(matrix).all():
        raise ValueError("invalid reference descriptor")
    return rows, matrix


def _write_sidecar(
    index: Path,
    sk: tuple[int, int, int],
    stamp: tuple[int, int | None],
    rows: list[tuple],
    matrix: np.ndarray,
) -> None:
    vec_path, meta_path = sidecar_paths(index)
    meta = {
        "version": CACHE_VERSION,
        "stat": list(sk),
        "sql_stamp": list(stamp),
        "rows": [list(r) for r in rows],
    }
    try:
        with TemporaryDirectory(dir=index.parent) as folder:
            tmp_vec = Path(folder) / "vec.npy"
            tmp_meta = Path(folder) / "rows.json"
            np.save(tmp_vec, matrix, allow_pickle=False)
            tmp_meta.write_text(json.dumps(meta, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp_vec, vec_path)
            os.replace(tmp_meta, meta_path)
    except OSError:
        # Read-only catalog directories fall back gracefully to in-memory matrix.
        return


def invalidate(index: Path | None = None) -> None:
    """Drop in-process cache entries (for tests or explicit reloads)."""
    if index is None:
        _MEM_CACHE.clear()
    else:
        _MEM_CACHE.pop(index.resolve(), None)


def load_index(index: Path, *, persist: bool = True) -> tuple[list[tuple], np.ndarray]:
    """Load exact float32 vectors and row metadata with automatic invalidation."""
    resolved = index.resolve()
    sk = _stat_key(resolved)
    cached = _MEM_CACHE.get(resolved)
    if cached is not None and cached[0] == sk:
        return cached[2], cached[3]

    stamp = _sql_stamp(resolved)
    sidecar = _load_sidecar(resolved, sk, stamp)
    if sidecar is not None:
        rows, matrix = sidecar
        _store_mem(resolved, sk, stamp, rows, matrix)
        return rows, matrix

    rows, matrix = _build_from_sqlite(resolved)
    if persist:
        _write_sidecar(resolved, sk, stamp, rows, matrix)
    _store_mem(resolved, sk, stamp, rows, matrix)
    return rows, matrix


def visual_scores(index: Path, vector: np.ndarray, *, persist: bool = True) -> tuple[list[tuple], list[float]]:
    """Compute exact dot-product similarities against the cached float32 matrix."""
    rows, matrix = load_index(index, persist=persist)
    if not rows:
        return [], []
    query = np.asarray(vector, dtype="<f4")
    if query.ndim != 1 or query.size != matrix.shape[1]:
        raise ValueError("invalid reference descriptor")
    scores = matrix @ query
    if not np.isfinite(scores).all():
        raise ValueError("invalid reference descriptor")
    return rows, scores.tolist()
