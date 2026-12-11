"""Report shaping and printing for the offline G3 eval.

Kept apart from the eval orchestration so the numbers can be formatted (and the
JSON written atomically) without loading a board or a model.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

UNDER_1KM_M, UNDER_25KM_M = 1000.0, 25_000.0


def pct(count: int, total: int) -> float:
    return round(100.0 * count / total, 2) if total else 0.0


def summarise(distances: Sequence[float | None]) -> dict[str, object]:
    located = sorted(value for value in distances if value is not None)
    return {
        "n": len(distances),
        "located": len(located),
        "median_m": round(located[len(located) // 2], 1) if located else None,
        "under_1km_pct": pct(sum(v <= UNDER_1KM_M for v in located), len(distances)),
        "under_25km_pct": pct(sum(v <= UNDER_25KM_M for v in located), len(distances)),
    }


def atomic_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    )
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def print_report(report: dict[str, Any]) -> None:
    base: dict[str, Any] = report["baseline"]
    g3: dict[str, Any] = report["g3_reranked"]
    skipped: list[Any] = report["skipped"]
    changed: list[dict[str, Any]] = report["changed"]
    print(f"cases={report['cases']} skipped={len(skipped)}")
    print(f"baseline   median_m={base['median_m']} <1km={base['under_1km_pct']}% "
          f"<25km={base['under_25km_pct']}%")
    print(f"g3_reranked median_m={g3['median_m']} <1km={g3['under_1km_pct']}% "
          f"<25km={g3['under_25km_pct']}%")
    print(f"changed_pins={report['changed_pins']}")
    for item in changed[:20]:
        print(f"  {item['id']}: {item['from']} -> {item['to']} "
              f"({item['baseline_m']}m -> {item['reranked_m']}m)")


def print_sweep(report: dict[str, Any]) -> None:
    print(f"cases={report['cases']} skipped={len(report['skipped'])}")
    print(report["header"])
    for line in report["rows"]:
        print(line)
