"""Overpass negative filters: subtract features the frame proves cannot be there.

A school polygon inside the annulus is noise when the photo shows a working
quarry road, and subtracting it stops the intersection collapsing onto the wrong
block.  Expressions reuse the intersection parser, so the same injection guard,
tag grammar and `nw` scoping apply; at most two exclusions may be chained.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from ._overpass_ql import parse_expression

MAX_EXCLUSIONS = 2
_SET_NAME = re.compile(r"[a-z_][a-z0-9_]{0,30}")


def _set_name(cand_var: str) -> str:
    """Set names land in the query text, so only a plain identifier is allowed."""
    if not isinstance(cand_var, str) or not _SET_NAME.fullmatch(cand_var):
        raise ValueError(f"unsafe Overpass set name: {cand_var!r}")
    return cand_var


def _scope(within_m: float, cand_var: str) -> str:
    if isinstance(within_m, bool) or not isinstance(within_m, int | float):
        raise TypeError(f"within_m must be numeric: {within_m!r}")
    if not math.isfinite(within_m) or within_m <= 0.0:
        raise ValueError(f"within_m must be positive: {within_m}")
    return f"(around.{cand_var}:{within_m:.0f})"


def build_exclusion_ql(
    expressions: Sequence[str], within_m: float, cand_var: str = "cand",
) -> str:
    """Set-subtraction statement that rewrites ``cand_var`` in place.

    First collect nearby excluded features. Subtract candidates within range
    of those features, since the features themselves have different OSM IDs.
    """
    name = _set_name(cand_var)
    if isinstance(expressions, str) or not isinstance(expressions, Sequence):
        raise TypeError(f"exclusions must be a sequence of expressions: {expressions!r}")
    if not expressions:
        return ""
    if len(expressions) > MAX_EXCLUSIONS:
        raise ValueError(
            f"at most {MAX_EXCLUSIONS} exclusions allowed: got {len(expressions)}")
    scope = _scope(within_m, name)
    body = "".join(f"{parse_expression(item).union_ql(scope)};" for item in expressions)
    nearby = "excluded" if name != "excluded" else "excluded_alt"
    return (
        f"({body})->.{nearby};"
        f"(.{name}; - nwr.{name}{_scope(within_m, nearby)};)->.{name};"
    )
