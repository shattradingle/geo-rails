"""Live check on a local photo set: OCR priors/noise plus zero-shot scene cues.

Runs the shipped OCR noise filter and the shipped cue extractor with offline HF
weights, printing one compact line per photo so a regression is visible at a
glance.  The photo set is supplied by the caller (``--media`` or the
``GEO_EVAL_PHOTOS`` environment variable), so no private path lives in the repo.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

# Running this file directly must find the package without PYTHONPATH=.  The
# package imports stay lazy (below, inside the report helpers) so this bootstrap
# runs before the first one, and no lint suppression is needed to hide it.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MEDIA_ENV_VARS = ("GEO_EVAL_PHOTOS", "TT_MEDIA")
DEFAULT_COUNT = 9


@dataclass(frozen=True)
class PhotoSet:
    """A manifest and the photo files it names, validated before any OCR runs."""

    root: Path
    files: tuple[Path, ...]

    def selected(self, indices: list[int] | None, count: int) -> list[Path]:
        """Photos at 1-based manifest positions, or the first ``count`` photos."""
        if indices:
            out_of_range = [i for i in indices if not 1 <= i <= len(self.files)]
            if out_of_range:
                raise ValueError(
                    f"index out of range 1..{len(self.files)}: {out_of_range}"
                )
            return [self.files[i - 1] for i in indices]
        if count <= 0:
            raise ValueError(f"count must be positive: {count}")
        return list(self.files[:count])


def _photo_set(root: Path) -> PhotoSet:
    """Parse the manifest at the boundary; a bad shape fails before any I/O storm."""
    manifest_path = root / "manifest.json"
    if not root.is_dir():
        raise FileNotFoundError(f"media dir missing: {root}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"manifest is not JSON: {manifest_path}: {exc}") from exc
    rows = manifest.get("photos") if isinstance(manifest, dict) else None
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"manifest has no photos list: {manifest_path}")
    files: list[Path] = []
    for index, row in enumerate(rows):
        name = row.get("file") if isinstance(row, dict) else None
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"manifest photo {index} has no file name: {row!r}")
        files.append(root / name)
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"manifest points at missing photos: {missing[:3]}")
    return PhotoSet(root, tuple(files))


def _describe_ocr(path: Path) -> str:
    from geo_rails._ocr_clues import extract_clues
    from geo_rails._ocr_noise import filter_ocr_lines
    from geo_rails.ocr_anchor import ocr_image

    lines = [row.text for row in ocr_image(path)]
    clean, noise = filter_ocr_lines(lines)
    bundle = extract_clues(clean)
    kinds = sorted({clue.kind for clue in bundle.clues})
    return (
        f"ocr lines={len(lines)} clean={len(clean)} noise={len(noise)} "
        f"priors={bundle.country_priors} clues={kinds} queries={len(bundle.queries)}"
    )


def _describe_cues(path: Path) -> str:
    from geo_rails.cues_auto import extract_visual_cues

    result = extract_visual_cues(path)
    scene = result.scene_context
    typology = [row.get("label") for row in result.typology]
    hard = [f"{row.trait}={row.value}" for row in result.hard_cues]
    soft = [f"{row.trait}={row.value}" for row in result.soft_cues]
    return (
        f"cues context={scene['context']} gate_road={scene['gate_road']} "
        f"typology={typology} hard={hard[:6]} soft={soft[:6]}"
    )


def _media_root(cli_value: str | None) -> Path:
    """Resolve the photo set from the flag first, then the environment."""
    if cli_value:
        return Path(cli_value).expanduser()
    for name in MEDIA_ENV_VARS:
        if os.environ.get(name):
            return Path(os.environ[name]).expanduser()
    raise ValueError(
        "no photo set: pass --media DIR or set " + " or ".join(MEDIA_ENV_VARS)
    )


def _parse_indices(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    try:
        indices = [int(chunk) for chunk in raw.split(",") if chunk.strip()]
    except ValueError as exc:
        raise ValueError(f"--indices must be comma separated integers: {raw!r}") from exc
    if not indices:
        raise ValueError(f"--indices is empty: {raw!r}")
    return indices


def _parser() -> argparse.ArgumentParser:
    summary = (__doc__ or "").splitlines()[0]
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("--media", help="photo set directory containing manifest.json")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help=f"first N photos (default {DEFAULT_COUNT})")
    parser.add_argument("--indices", help="1-based manifest positions, e.g. 10,12,34")
    return parser


def main(argv: list[str]) -> int:
    args = _parser().parse_args(argv[1:])
    photos = _photo_set(_media_root(args.media)).selected(
        _parse_indices(args.indices), args.count
    )
    for position, path in enumerate(photos, 1):
        print(f"#{position} {path.name}")
        print(f"  {_describe_ocr(path)}")
        print(f"  {_describe_cues(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
