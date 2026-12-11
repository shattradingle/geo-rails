"""Grid search over the G3 gates, scored against ground truth.

Pure bookkeeping: the caller supplies the baseline and gated distances per case
and gets a per-configuration tally of pins that moved closer versus farther.
No board loading, no scoring, no network — the eval script owns all of that.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product

from ._detective_gate import _pick
from ._g3_calibrate import (
    DEFAULT_MIN_MARGIN,
    DEFAULT_MIN_SEP_KM,
    DEFAULT_PRIORS_ONLY,
    gated_g3_scores,
)
from .board import Board, Candidate

PRIORS_ONLY_OPTIONS = (False, True)
MARGIN_OPTIONS = (0.0, 0.03, 0.06, 0.10)
SEP_KM_OPTIONS = (0.0, 100.0, 500.0, 1000.0)


@dataclass(frozen=True)
class GateConfig:
    priors_only: bool = DEFAULT_PRIORS_ONLY
    min_margin: float = DEFAULT_MIN_MARGIN
    min_sep_km: float = DEFAULT_MIN_SEP_KM

    def options(self) -> dict[str, float | bool]:
        return {"priors_only": self.priors_only, "min_margin": self.min_margin,
                "min_sep_km": self.min_sep_km}

    def label(self) -> str:
        return (f"priors_only={self.priors_only!s:<5} "
                f"min_margin={self.min_margin:<5} min_sep_km={self.min_sep_km:<6}")


def sweep_configs() -> tuple[GateConfig, ...]:
    """Full grid; booleans first so the cheapest gate reads at the top."""
    return tuple(
        GateConfig(priors_only, margin, sep_km)
        for priors_only, margin, sep_km in product(
            PRIORS_ONLY_OPTIONS, MARGIN_OPTIONS, SEP_KM_OPTIONS)
    )


def pick_with_gate(
    board: Board, scores: Mapping[str, float], config: GateConfig,
) -> Candidate | None:
    """The gate's pin once the configured G3 gate has had its say."""
    gated = gated_g3_scores(
        board, scores, priors_only=config.priors_only,
        min_margin=config.min_margin, min_sep_km=config.min_sep_km,
    )
    return _pick(board, None, gated or None)


@dataclass
class GateTally:
    config: GateConfig
    cases: int = 0
    wins: int = 0
    losses: int = 0
    changed_pins: int = 0
    max_regression_km: float = 0.0
    unlocated: int = field(default=0)

    @property
    def net(self) -> int:
        return self.wins - self.losses

    def add(self, baseline_m: float | None, gated_m: float | None) -> None:
        """Score one case; a pin lost to an abstention counts as a loss."""
        self.cases += 1
        if baseline_m is None or gated_m is None:
            self.unlocated += 1
            if baseline_m is not None:
                self.losses += 1
            return
        if gated_m < baseline_m:
            self.wins += 1
        elif gated_m > baseline_m:
            self.losses += 1
            self.max_regression_km = max(
                self.max_regression_km, (gated_m - baseline_m) / 1000.0)
        else:
            return
        self.changed_pins += 1

    def to_dict(self) -> dict[str, object]:
        return {**self.config.options(), "cases": self.cases,
                "changed_pins": self.changed_pins, "wins": self.wins,
                "losses": self.losses, "net": self.net, "unlocated": self.unlocated,
                "max_regression_km": round(self.max_regression_km, 3)}

    def header(self) -> str:
        return ("priors_only min_margin min_sep_km  cases  moved  wins  losses"
                "    net  unlocated  max_regression_km")

    def row(self) -> str:
        return (f"{self.config.priors_only!s:<11} {self.config.min_margin:<10.2f}"
                f" {self.config.min_sep_km:<10.1f} {self.cases:>5} "
                f"{self.changed_pins:>6} {self.wins:>5} {self.losses:>7} "
                f"{self.net:>6} {self.unlocated:>10} "
                f"{self.max_regression_km:>16.3f}")


def tally_grid(
    distances: Sequence[tuple[float | None, float | None]],
    configs: Sequence[GateConfig] | None = None,
) -> list[GateTally]:
    """Fold per-case (baseline_m, gated_m) pairs into one tally per config."""
    tallies = {config: GateTally(config) for config in (configs or sweep_configs())}
    for baseline_m, gated_m in distances:
        for tally in tallies.values():
            tally.add(baseline_m, gated_m)
    return list(tallies.values())
