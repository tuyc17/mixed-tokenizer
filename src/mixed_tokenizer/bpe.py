"""Deterministic byte BPE for one already prepared input segment.

This module deliberately knows nothing about Unicode, a tokenizer's text
normalizer, special-token recognition, or the byte permutation.  Its caller
supplies the vocabulary and merge rules in the byte representation to encode,
and preserves the segment boundaries produced by the trusted frontend.

The supported BPE mode has no dropout, unknown-token fallback, subword prefix,
end-of-word suffix, or ``ignore_merges`` shortcut.  Every nonempty segment starts
as single-byte tokens, even when its complete byte string is in the vocabulary.
Merge rank controls priority; it need not equal the resulting token ID.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import heappop, heappush
from types import MappingProxyType

__all__ = ["ByteBPE", "MergeRule"]


def _require_nonnegative_int(value: object, field: str) -> None:
    """Reject booleans as well as negative or non-integer IDs and ranks."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{field} must be an integer")
    if value < 0:
        raise ValueError(f"{field} must be nonnegative")


@dataclass(frozen=True, slots=True)
class MergeRule:
    """One ranked merge of two adjacent vocabulary entries.

    ``left`` and ``right`` are byte strings in the same representation as the
    input vocabulary.  ``result_id`` must name their concatenation in that
    vocabulary.  Lower ``rank`` wins; when the same pair occurs more than once,
    its leftmost currently adjacent occurrence wins.  Different rules must
    have distinct ranks, just as entries in an ordered native merge list do.

    Local field validation happens here.  Vocabulary membership, concatenation
    identity, and duplicate pair/rank checks happen when constructing ByteBPE.
    """

    left: bytes
    right: bytes
    rank: int
    result_id: int

    def __post_init__(self) -> None:
        for field, value in (("left", self.left), ("right", self.right)):
            if not isinstance(value, bytes):
                raise TypeError(f"merge {field} must be bytes")
            if not value:
                raise ValueError(f"merge {field} must be nonempty")
        _require_nonnegative_int(self.rank, "merge rank")
        _require_nonnegative_int(self.result_id, "merge result_id")


class ByteBPE:
    """Encode prepared bytes using an immutable vocabulary/rule snapshot.

    Vocabulary IDs must be unique nonnegative integers.  Each rule's operands
    and concatenated result must exist in the vocabulary, and its result ID
    must agree with that entry.  Duplicate pairs or ranks are rejected rather
    than silently overwritten.

    A small vocabulary is allowed so the same implementation can encode toy
    fixtures.  ``encode_segment`` rejects a segment containing a missing initial
    single-byte token before performing any merges.  A production profile for
    arbitrary byte input must separately require all 256 single-byte entries.

    Configuration is copied and reduced to read-only ID lookup tables.  No
    per-request state is retained, so concurrent calls do not share a merge
    heap or mutable token history.  No native tokenizer library is required.
    """

    def __init__(
        self,
        vocab_by_bytes: Mapping[bytes, int],
        merge_rules: Iterable[MergeRule],
    ) -> None:
        if not isinstance(vocab_by_bytes, Mapping):
            raise TypeError("vocab_by_bytes must be a mapping")

        # Snapshot first: later changes to the caller's dictionary must not
        # change token IDs or rule validation for this instance.
        vocab = dict(vocab_by_bytes)
        seen_ids: set[int] = set()
        initial_ids: list[int | None] = [None] * 256
        for token_bytes, token_id in vocab.items():
            if not isinstance(token_bytes, bytes):
                raise TypeError("vocabulary keys must be bytes")
            if not token_bytes:
                raise ValueError("empty vocabulary entries are unsupported")
            _require_nonnegative_int(token_id, "vocabulary token ID")
            if token_id in seen_ids:
                raise ValueError("vocabulary token IDs must be unique")
            seen_ids.add(token_id)
            if len(token_bytes) == 1:
                initial_ids[token_bytes[0]] = token_id

        # After validation, runtime pair lookup needs only IDs.  This also
        # avoids repeatedly concatenating growing byte strings during merges.
        merges: dict[tuple[int, int], tuple[int, int]] = {}
        seen_ranks: set[int] = set()
        for rule_index, rule in enumerate(merge_rules):
            if not isinstance(rule, MergeRule):
                raise TypeError("merge_rules must contain MergeRule objects")
            if rule.left not in vocab or rule.right not in vocab:
                raise ValueError(
                    f"merge rule {rule_index} has an operand outside the vocabulary"
                )
            combined = rule.left + rule.right
            if combined not in vocab:
                raise ValueError(
                    f"merge rule {rule_index} has no concatenated vocabulary entry"
                )
            if vocab[combined] != rule.result_id:
                raise ValueError(
                    f"merge rule {rule_index} has an inconsistent result_id"
                )
            pair = (vocab[rule.left], vocab[rule.right])
            if pair in merges:
                raise ValueError(f"merge rule {rule_index} duplicates a pair")
            if rule.rank in seen_ranks:
                raise ValueError(f"merge rule {rule_index} duplicates a rank")
            merges[pair] = (rule.rank, rule.result_id)
            seen_ranks.add(rule.rank)

        self._initial_ids = tuple(initial_ids)
        self._merges = MappingProxyType(merges)

    def encode_segment(self, data: bytes) -> list[int]:
        """Return token IDs for exactly one byte segment.

        The active tokens form a doubly linked list backed by arrays.  A node's
        index is its original byte position.  A merge keeps the left node and
        removes the right, so ordering live node indices always means ordering
        the remaining tokens from left to right.

        The heap orders candidates by ``(rank, left_position)``.  Merging a
        pair changes at most two adjacent pairs: its left neighbor and its new
        right neighbor.  Only those pairs need to be queued again.  Older heap
        entries remain in place, but carry both node versions and the expected
        right neighbor.  A pop is usable only if both nodes are still live,
        unchanged, and adjacent.  This prevents a candidate from consuming a
        removed token, or applying an obsolete rule after a neighboring merge.

        At most ``n - 1`` merges and O(n) heap entries are produced for n input
        bytes, giving O(n log n) time and O(n) working storage.  Empty bytes
        yield an empty list.  Strings, bytearray, and memoryview are rejected;
        the caller must provide an explicit, immutable byte segment.

        Raises:
            TypeError: ``data`` is not bytes.
            ValueError: an input byte has no initial single-byte vocabulary ID.
        """
        if not isinstance(data, bytes):
            raise TypeError("data must be bytes")
        if not data:
            return []

        # Check every initial symbol before changing the token sequence.  An
        # absent byte cannot be repaired by a larger vocabulary entry or by
        # silently dropping/replacing input.  Errors avoid echoing input bytes.
        token_ids: list[int] = []
        for offset, byte in enumerate(data):
            token_id = self._initial_ids[byte]
            if token_id is None:
                raise ValueError(
                    f"input byte at offset {offset} has no initial vocabulary entry"
                )
            token_ids.append(token_id)

        length = len(token_ids)
        previous = [position - 1 for position in range(length)]
        following = [position + 1 for position in range(length)]
        following[-1] = -1
        alive = [True] * length
        versions = [0] * length

        # Fields after rank/left_position are validation data, not meaningful
        # tie breakers: at most one unchanged neighbor pair at a position can
        # be valid at a time.  No rule priority is inferred from result_id.
        heap: list[tuple[int, int, int, int, int, int]] = []

        def queue_pair(left: int) -> None:
            if left == -1:
                return
            right = following[left]
            if right == -1:
                return
            rule = self._merges.get((token_ids[left], token_ids[right]))
            if rule is not None:
                rank, result_id = rule
                heappush(
                    heap,
                    (rank, left, right, versions[left], versions[right], result_id),
                )

        for left in range(length - 1):
            queue_pair(left)

        while heap:
            _, left, right, left_version, right_version, result_id = heappop(heap)
            if (
                not alive[left]
                or not alive[right]
                or following[left] != right
                or versions[left] != left_version
                or versions[right] != right_version
            ):
                continue

            # Retaining the left node preserves its original position for
            # future leftmost tie breaking.  Its changed version invalidates
            # old candidates on either side; the removed right node invalidates
            # any candidate that still mentions it.
            successor = following[right]
            token_ids[left] = result_id
            versions[left] += 1
            alive[right] = False
            versions[right] += 1
            following[left] = successor
            if successor != -1:
                previous[successor] = left
            previous[right] = -1
            following[right] = -1

            queue_pair(previous[left])
            queue_pair(left)

        result: list[int] = []
        current = 0
        while current != -1:
            result.append(token_ids[current])
            current = following[current]
        return result
