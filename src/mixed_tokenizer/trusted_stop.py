"""Trusted plaintext-stop to mixed-carrier conversion."""

from __future__ import annotations

from .permutation import BytePermutation
from .transport import bytes_to_carrier, carrier_to_bytes


def stop_to_carrier(
    stop: str | list[str] | None, permutation: BytePermutation
) -> str | list[str] | None:
    """Preserve native stop shape while mapping exact UTF-8 bytes.

    The cloud sees only PUA carrier strings. No plaintext stop is retained in
    the returned request object, and no Unicode normalization is performed.
    """
    if stop is None:
        return None
    many = isinstance(stop, list)
    values = stop if many else [stop]
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise TypeError("stop must be a string, list of strings, or null")
    if any(not value for value in values):
        raise ValueError("stop strings must not be empty")
    converted = [
        bytes_to_carrier(permutation.apply(value.encode("utf-8"))) for value in values
    ]
    return converted if many else converted[0]


def stop_from_carrier(
    stop: str | list[str] | None, permutation: BytePermutation
) -> str | list[str] | None:
    """Restore exact native UTF-8 stop strings at the trusted output edge."""
    if stop is None:
        return None
    many = isinstance(stop, list)
    values = stop if many else [stop]
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise TypeError("stop must be a string, list of strings, or null")
    if any(not value for value in values):
        raise ValueError("stop strings must not be empty")
    converted = [
        permutation.restore(carrier_to_bytes(value)).decode("utf-8")
        for value in values
    ]
    return converted if many else converted[0]
