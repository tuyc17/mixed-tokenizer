"""Carrier-aware legacy reasoning parser for MiniMax-M3."""

from vllm.reasoning.minimax_m3_reasoning_parser import MiniMaxM3ReasoningParser

from .legacy_bindings import LegacyLiteralBinder


class MixedMiniMaxM3ReasoningParser(MiniMaxM3ReasoningParser):
    """Run the native MiniMax-M3 state machine on mixed byte-carrier text."""

    def __init__(self, tokenizer, *args, **kwargs):
        self._legacy_binder = LegacyLiteralBinder(tokenizer, "minimax_m3")
        start_token_id = self._legacy_binder.atomic_id("think_start")
        end_token_id = self._legacy_binder.atomic_id("think_end")
        super().__init__(tokenizer, *args, **kwargs)
        if (self.start_token_id, self.end_token_id) != (
            start_token_id,
            end_token_id,
        ):
            raise ValueError("MiniMax-M3 carrier IDs differ from legacy bindings")

    @property
    def reasoning_start_token_ids(self) -> tuple[int, ...]:
        return self._legacy_binder.ids("think_start")

    @property
    def reasoning_end_token_ids(self) -> tuple[int, ...]:
        return self._legacy_binder.ids("think_end")

    @property
    def start_token(self) -> str:
        return self._legacy_binder.carrier("think_start")

    @property
    def end_token(self) -> str:
        return self._legacy_binder.carrier("think_end")

    def _encode_marker(self, marker: str) -> tuple[int, ...]:
        if marker == self.start_token:
            return self._legacy_binder.ids("think_start")
        if marker == self.end_token:
            return self._legacy_binder.ids("think_end")
        raise ValueError("unknown MiniMax-M3 reasoning marker")

    def _encode_text(self, text: str) -> list[int]:
        return list(self._legacy_binder.encode_carrier(text))
