"""Shared wall-clock deadline helpers for Turn-0 intake and detective batches."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager
from contextvars import ContextVar

DEFAULT_QUERY_DEADLINE_S = 300.0
_ACTIVE_DEADLINE: ContextVar[float | None] = ContextVar(
    "geo_rails_query_deadline", default=None
)


def resolve_query_deadline_s(explicit: float | None = None) -> float | None:
    """Return wall-clock query budget in seconds, or None when explicitly <= 0."""
    raw: float | str | None = explicit
    if raw is None:
        env = os.environ.get("GEO_RAILS_QUERY_DEADLINE_S", "").strip()
        if not env:
            return DEFAULT_QUERY_DEADLINE_S
        raw = env
    if isinstance(raw, bool):
        raise TypeError("query deadline must be a finite number")
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("query deadline must be a finite number") from exc
    if not math.isfinite(value):
        raise ValueError("query deadline must be a finite number")
    return None if value <= 0.0 else value


def current_deadline() -> float | None:
    return _ACTIVE_DEADLINE.get()


@contextmanager
def bind_deadline(deadline: float | None) -> Iterator[None]:
    token = _ACTIVE_DEADLINE.set(deadline)
    try:
        yield
    finally:
        _ACTIVE_DEADLINE.reset(token)


def remaining_s(deadline: float | None) -> float | None:
    if deadline is None:
        return None
    return max(0.0, deadline - time.monotonic())


def expired(deadline: float | None) -> bool:
    return deadline is not None and time.monotonic() >= deadline


def await_future[T](fut: Future[T], deadline: float | None) -> tuple[bool, T | None]:
    """Wait for ``fut`` up to ``deadline``; returns ``(completed, value)``."""
    rem = remaining_s(deadline)
    if rem is not None and rem <= 0.0 and not fut.done():
        return False, None
    try:
        return True, fut.result(timeout=rem)
    except FuturesTimeoutError:
        return False, None


def shutdown_pool(pool: ThreadPoolExecutor, timed_out: bool) -> None:
    """Never block caller shutdown on stalled network or worker threads."""
    pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
