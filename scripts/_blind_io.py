"""Blind-benchmark image materialisation: safe downloads and atomic small writes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import requests

MAX_IMAGE_BYTES = 25_000_000


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", delete=False)
    try:
        with handle:
            handle.write(text)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def download_image(url: str, work: Path, timeout: float) -> Path:
    from geo_rails._offstreet_safe import safe_get

    suffix = Path(url.split("?")[0]).suffix or ".jpg"
    dest = work / f"image{suffix}"
    try:
        with requests.Session() as http:
            _, data = safe_get(http, url, timeout=timeout, max_bytes=MAX_IMAGE_BYTES)
    except (requests.RequestException, OSError, ValueError) as exc:
        raise OSError(f"blind image download failed {url}: {exc}") from exc
    if not data:
        raise ValueError(f"blind image empty or exceeded {MAX_IMAGE_BYTES} bytes: {url}")
    handle = tempfile.NamedTemporaryFile(dir=work, suffix=suffix, delete=False)
    try:
        with handle:
            handle.write(data)
        os.replace(handle.name, dest)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise
    return dest


def _materialise(image: str, base: Path, work: Path, timeout: float) -> Path:
    if image.startswith(("http://", "https://")):
        return download_image(image, work, timeout)
    path = Path(image).expanduser()
    if not path.is_absolute():
        path = base / path
    if not path.is_file():
        raise FileNotFoundError(f"blind image missing: {path}")
    return path
