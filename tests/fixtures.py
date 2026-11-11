"""Public, reproducible S3 test permutations; never production secrets.

The P6--P8 stream and Fisher--Yates recipe are fixed by the approved S3
specification.  This module is deliberately independent of permutation.random.
"""

from __future__ import annotations

import hashlib

from mixed_tokenizer.permutation import BytePermutation


class SHA256Stream:
    """S3 UTF8(seed)||NUL||uint64_be(counter), consumed as uint32_be words."""

    def __init__(self, seed: str) -> None:
        self._prefix = seed.encode("utf-8") + b"\x00"
        self._counter = 0
        self._buffer = b""

    def word(self) -> int:
        if not self._buffer:
            self._buffer = hashlib.sha256(
                self._prefix + self._counter.to_bytes(8, "big")
            ).digest()
            self._counter += 1
        result = int.from_bytes(self._buffer[:4], "big")
        self._buffer = self._buffer[4:]
        return result

    def draw(self, n: int) -> int:
        if type(n) is not int or not 1 <= n <= 1 << 32:
            raise ValueError("draw bound must be in [1, 2**32]")
        limit = ((1 << 32) // n) * n
        while True:
            value = self.word()
            if value < limit:
                return value % n


def seeded_table(seed: str) -> bytes:
    stream = SHA256Stream(seed)
    values = list(range(256))
    for right in range(255, 0, -1):
        left = stream.draw(right + 1)
        values[left], values[right] = values[right], values[left]
    return bytes(values)


def _complete_partial(assignments: dict[int, int]) -> bytes:
    if len(set(assignments.values())) != len(assignments):
        raise ValueError("partial mapping must be injective")
    remaining_sources = [value for value in range(256) if value not in assignments]
    targets = set(assignments.values())
    remaining_targets = [value for value in range(256) if value not in targets]
    complete = dict(assignments)
    complete.update(zip(remaining_sources, remaining_targets))
    return bytes(complete[value] for value in range(256))


def swap_table(first: int, second: int) -> bytes:
    values = list(range(256))
    values[first], values[second] = values[second], values[first]
    return bytes(values)


def profile_tables() -> dict[str, bytes]:
    """Return fresh P0--P10 tables in the approved, stable profile order."""
    return {
        "P0": bytes(range(256)),
        "P1": bytes(value ^ 0x80 for value in range(256)),
        "P2": bytes(255 - value for value in range(256)),
        "P3": bytes((value + 1) % 256 for value in range(256)),
        "P4": _complete_partial({0x61: 0x01, 0x62: 0xC8, 0x63: 0x02, 0x22: 0x00}),
        "P5": _complete_partial({0xC3: 0x00, 0xA9: 0xFF}),
        "P6": seeded_table("S3-20261108-A"),
        "P7": seeded_table("S3-20261108-B"),
        "P8": seeded_table("S3-20261108-C"),
        "P9": swap_table(0x0A, 0x0D),
        "P10": swap_table(0x61, 0xFF),
    }


def permutations() -> dict[str, BytePermutation]:
    return {name: BytePermutation(table) for name, table in profile_tables().items()}
