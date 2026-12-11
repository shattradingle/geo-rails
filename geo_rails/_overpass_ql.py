"""Tag-expression QL: parse `k=v|v2|k2=v3` and render it as Overpass QL text.

Lives on its own so both the intersection query builder and the negative
exclusion builder can share one injection guard without an import cycle.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TagPart:
    key: str
    value: str | None

    def ql(self, scope: str = "") -> str:
        # Restrict base element scans to nodes/ways so huge multipolygon relations don't time out Overpass.
        prefix = "nw" if scope else "nwr"
        if self.value is None:
            return f'{prefix}["{self.key}"]{scope}'
        return f'{prefix}["{self.key}"="{self.value}"]{scope}'


@dataclass(frozen=True)
class TagExpression:
    parts: tuple[TagPart, ...]

    def ql(self) -> str:
        return "".join(part.ql() for part in self.parts)

    def union_ql(self, scope: str) -> str:
        if len(self.parts) == 1:
            return self.parts[0].ql(scope)
        body = "".join(f"{part.ql(scope)};" for part in self.parts)
        return f"({body})"


def _safe(text: str, label: str) -> str:
    if not text or '"' in text or "\\" in text:
        raise ValueError(f"unsafe {label}: {text!r}")
    return text


def parse_expression(expression: str) -> TagExpression:
    """Parse `k=v|v2|k2=v3`; bare alternatives inherit the previous key."""
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError(f"empty feature expression: {expression!r}")
    parts: list[TagPart] = []
    current_key: str | None = None
    for token in expression.split("|"):
        token = token.strip()
        if not token:
            raise ValueError(f"empty alternative in {expression!r}")
        if "=" in token:
            key, value = token.split("=", 1)
            key, value = _safe(key.strip(), "OSM key"), _safe(value.strip(), "value")
            current_key = key
            parts.append(TagPart(key, value))
        elif current_key is not None:
            parts.append(TagPart(current_key, _safe(token, "value")))
        else:
            current_key = _safe(token, "OSM key")
            parts.append(TagPart(current_key, None))
    return TagExpression(tuple(parts))
