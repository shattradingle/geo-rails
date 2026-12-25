"""Environment, dependency, asset and optional network health check (`geo-rails doctor`)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import requests

__all__ = ["NETWORK_PROBES", "run_doctor"]

_REQUIRED_PKGS = ("numpy", "PIL", "requests")
_OPTIONAL_PKGS = (
    "cv2",
    "torch",
    "transformers",
    "rapidocr_onnxruntime",
    "curl_cffi",
    "playwright",
    "streetlevel",
    "faster_whisper",
)
_BUNDLED_FILES = (
    "data/furniture_meta.json",
    "data/plonkit_meta.json",
    "data/clues/calling_codes.json",
    "data/clues/driving_side.json",
)
_ENV_KEYS = ("OPENROUTER_API_KEY", "SERPAPI_API_KEY", "MAPILLARY_TOKEN", "GEO_LLM_ROLES_PATH")

NETWORK_PROBES: dict[str, str] = {
    "nominatim": "https://nominatim.openstreetmap.org/status.php",
    "panoramax": "https://api.panoramax.xyz/api",
    "terrarium_dem": "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/0/0/0.png",
    "overpass": "https://overpass-api.de/api/status",
}


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _check_cache_dir(cache_dir: Path) -> tuple[bool, str]:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".doctor_", delete=True) as fh:
            fh.write(b"ok")
    except OSError as exc:
        return False, str(exc)
    return True, str(cache_dir)


def _probe_network(timeout: float, session: requests.Session | None) -> dict[str, dict[str, Any]]:
    client = session or requests.Session()
    results: dict[str, dict[str, Any]] = {}
    try:
        for name, url in NETWORK_PROBES.items():
            try:
                resp = client.get(url, headers={"User-Agent": "geo-rails-doctor/1.0"}, timeout=timeout)
                results[name] = {"ok": resp.status_code < 400, "status": resp.status_code}
            except requests.RequestException as exc:
                results[name] = {"ok": False, "error": type(exc).__name__}
    finally:
        if session is None:
            client.close()
    return results


def _collect_issues(
    py_ok: bool,
    req_pkgs: dict[str, bool],
    opt_pkgs: dict[str, bool],
    assets: dict[str, bool],
    cache_ok: bool,
    cache_detail: str,
    env_present: dict[str, bool],
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    if not py_ok:
        errors.append(f"python>=3.12 required, found {sys.version.split()[0]}")
    errors.extend(f"missing required package: {n}" for n, ok in req_pkgs.items() if not ok)
    errors.extend(f"missing bundled dataset: {rel}" for rel, ok in assets.items() if not ok)
    if not cache_ok:
        errors.append(f"cache dir not writable: {cache_detail}")
    warnings = [f"optional capability unavailable: {n}" for n, ok in opt_pkgs.items() if not ok]
    if not env_present["MAPILLARY_TOKEN"]:
        warnings.append("MAPILLARY_TOKEN unset (Mapillary street rail disabled)")
    return errors, warnings


def _env_present() -> dict[str, bool]:
    present = {key: bool(os.environ.get(key, "").strip()) for key in _ENV_KEYS}
    if not present["MAPILLARY_TOKEN"]:
        from . import mapillary
        present["MAPILLARY_TOKEN"] = bool(mapillary.resolve_token())
    return present


def run_doctor(
    *,
    check_network: bool = False,
    timeout: float = 5.0,
    cache_dir: Path | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Run local readiness checks (never prints secrets or uploads photos)."""
    pkg_root = Path(__file__).resolve().parent
    py_ok = sys.version_info >= (3, 12)
    req_pkgs = {name: _has_module(name) for name in _REQUIRED_PKGS}
    opt_pkgs = {name: _has_module(name) for name in _OPTIONAL_PKGS}
    assets = {rel: (pkg_root / rel).is_file() for rel in _BUNDLED_FILES}
    cache_ok, cache_detail = _check_cache_dir(cache_dir or (Path.home() / ".cache" / "geo_rails"))
    env_present = _env_present()
    errors, warnings = _collect_issues(
        py_ok, req_pkgs, opt_pkgs, assets, cache_ok, cache_detail, env_present
    )

    report: dict[str, Any] = {
        "ok": len(errors) == 0,
        "python": sys.version.split()[0],
        "required_packages": req_pkgs,
        "optional_packages": opt_pkgs,
        "bundled_assets": assets,
        "cache": {"ok": cache_ok, "path": cache_detail},
        "env_configured": env_present,
        "errors": errors,
        "warnings": warnings,
    }
    if check_network:
        report["network"] = _probe_network(timeout, session)
    return report
