"""Trusted, offline byte permutations; the runtime tokenizer does not import this.

This substitution preserves order and length. It is obfuscation, not encryption:
unchanged public token IDs and a reference vocabulary can reveal the plaintext.
"""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass, field
from uuid import UUID


@dataclass(frozen=True, slots=True)
class BytePermutation:
    """A bijection of all 256 byte values, including NUL and invalid UTF-8 bytes."""

    table: bytes = field(repr=False)
    _inverse: bytes = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.table, bytes):
            raise TypeError("permutation table must be immutable bytes")
        if len(self.table) != 256 or len(set(self.table)) != 256:
            raise ValueError("permutation must contain each byte value exactly once")
        inverse = bytearray(256)
        for original, mapped in enumerate(self.table):
            inverse[mapped] = original
        object.__setattr__(self, "_inverse", bytes(inverse))

    @classmethod
    def random(cls) -> BytePermutation:
        """Draw an unbiased Fisher-Yates permutation using OS-backed randomness.

        Fixed points are legal: a bijection does not require every byte to move.
        Deterministic mappings belong in the test fixtures, not a production seed.
        """
        table = list(range(256))
        for right in range(255, 0, -1):
            left = secrets.randbelow(right + 1)
            table[left], table[right] = table[right], table[left]
        return cls(bytes(table))

    def apply(self, data: bytes) -> bytes:
        """Substitute bytes without decoding, normalization or replacement."""
        if not isinstance(data, bytes):
            raise TypeError("input must be bytes")
        return data.translate(self.table)

    def restore(self, data: bytes) -> bytes:
        """Invert the substitution; UTF-8 decoding is a separate later step."""
        if not isinstance(data, bytes):
            raise TypeError("input must be bytes")
        return data.translate(self._inverse)

    def commitment(self, profile_id: str) -> str:
        """Bind this table to a profile without publishing the table itself.

        The public digest catches a mismatched private table even if its labels
        were copied from another export. It does not authenticate a replaced
        runtime artifact; callers still need its expected digest/source.
        """
        domain = b"mixed-byte-permutation-v1\0"
        return hashlib.sha256(domain + UUID(profile_id).bytes + self.table).hexdigest()
