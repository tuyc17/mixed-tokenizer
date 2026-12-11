"""Bound-carrier Kimi-K3 reasoning parser for the mixed runtime.

Only the native reasoner is adapted here.  No tool parser is registered or
provided; tool parsing remains explicitly outside this module's scope.
"""

from __future__ import annotations

from collections.abc import Sequence

import regex as re
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser

from .legacy_bindings import LegacyLiteralBinder, validate_legacy_parser_bindings

__all__ = ["MixedKimiK3ReasoningParser"]


class MixedKimiK3ReasoningParser(KimiK3ReasoningParser):
    """Reuse native Kimi-K3 logic with trusted carrier markers and ID tuples."""

    def __init__(self, tokenizer, *args, **kwargs) -> None:
        try:
            self._legacy_binder = LegacyLiteralBinder(tokenizer, "kimi_k3")
            validate_legacy_parser_bindings(
                tokenizer.mixed, tokenizer.legacy_parser_bindings
            )
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(
                "kimi_k3: malformed legacy token-sequence bindings"
            ) from exc
        super().__init__(tokenizer, *args, **kwargs)

    @property
    def reasoning_start_token_ids(self) -> tuple[int, ...]:
        return self._legacy_binder.ids("think_open")

    @property
    def reasoning_end_token_ids(self) -> tuple[int, ...]:
        return self._legacy_binder.ids("think_close")

    def _marker_literal(self, role: str) -> str:
        return self._legacy_binder.carrier(role)

    def _encode_marker(self, tokenizer, role: str, marker: str) -> Sequence[int]:
        # Never pass native plaintext through MixedVllmTokenizer.encode().
        del tokenizer, marker
        return self._legacy_binder.ids(role)

    def _compile_marker_regex(self, role: str, marker: str):
        # Carrier spellings are literal bytes, not native XTML with optional
        # added-token whitespace. Escape them before rebuilding every matcher.
        del role
        return re.compile(re.escape(marker))
