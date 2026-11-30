"""Shared street-imagery error type, kept tiny to avoid import cycles."""


class StreetApiError(RuntimeError):
    """A source replied with something that cannot be used."""
