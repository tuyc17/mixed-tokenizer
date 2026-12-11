"""P2 native sequence-aware reasoning-end and speculative gate tests."""

from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

from vllm.parser.deepseek_v4 import (
    DSML_THINK_END,
    DSML_THINK_START,
    DSML_TOOL_START,
    DeepSeekV4Parser,
    deepseek_v4_config,
)
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine, ReasoningEnd
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.engine.registered_adapters import DeepSeekV4ParserReasoningAdapter
from vllm.v1.structured_output import StructuredOutputManager


class SequenceTokenizer:
    """A minimal tokenizer whose encode result must pass exact decode."""

    def __init__(self, vocab, pieces):
        self._vocab = dict(vocab)
        self._pieces = list(pieces)

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text, **kwargs):
        return [token_id for token_id, _ in self._pieces]

    def decode(self, ids, skip_special_tokens=False):
        del skip_special_tokens
        by_id = dict(self._pieces)
        return "".join(by_id.get(token_id, f"?{token_id}?") for token_id in ids)


class GrammarProbe:
    def __init__(self):
        self.accepted = []

    def accept_tokens(self, request_id, token_ids):
        self.accepted.append((request_id, list(token_ids)))
        return True


class ExplicitEndParser(ParserEngine):
    pass


ExplicitEndReasoningAdapter, _ = make_adapters(ExplicitEndParser)


class SequenceReasoningTests(unittest.TestCase):
    def dsml_parser(self):
        tokenizer = SequenceTokenizer(
            {DSML_THINK_START: 50, DSML_THINK_END: 51},
            [(60, "<｜DSML｜"), (61, "tool_calls>")],
        )
        self.assertEqual("".join(text for _, text in tokenizer._pieces), DSML_TOOL_START)
        return DeepSeekV4Parser(
            tokenizer, chat_template_kwargs={"thinking": True}
        )

    def test_implicit_multi_token_dsml_marker_is_atomic_to_the_gate(self):
        parser = self.dsml_parser()
        self.assertEqual(
            parser._reasoning_end_token_sequences["TOOL_START"], ((60, 61),)
        )
        self.assertFalse(parser.is_reasoning_end([50, 7, 60]))
        self.assertTrue(parser.is_reasoning_end([50, 7, 60, 61]))
        self.assertEqual(
            parser.find_reasoning_end([7, 60, 61, 62]),
            ReasoningEnd(1, True, 2),
        )
        self.assertEqual(parser.extract_content_ids([50, 7, 60, 61, 62]), [60, 61, 62])
        # A new reasoning start after an old exit reopens the current turn.
        self.assertFalse(parser.is_reasoning_end([50, 60, 61, 50, 8]))

    def test_implicit_sequence_constraint_bounds_and_draft_rollback(self):
        manager = StructuredOutputManager.__new__(StructuredOutputManager)
        parser = self.dsml_parser()
        manager.tokenizer = parser.model_tokenizer
        manager.reasoner_cls = DeepSeekV4ParserReasoningAdapter
        manager.enable_in_reasoning = False
        manager._mixed_backend = "xgrammar"
        grammar = GrammarProbe()
        structured = SimpleNamespace(
            reasoner=None,
            reasoning_parser_kwargs={"chat_template_kwargs": {"thinking": True}},
            reasoning_ended=None,
            grammar=grammar,
        )
        request = SimpleNamespace(
            request_id="sequence-gate",
            prompt_token_ids=[50],
            all_token_ids=[50],
            structured_output_request=structured,
            use_structured_output=True,
        )
        bounds = manager._get_constraint_bounds(request, [60, 61, 62])
        self.assertEqual((bounds.grammar_start, bounds.constraint_start), (0, 2))
        self.assertFalse(structured.reasoning_ended)

        # Merely proposing the marker does not commit it. A rejected draft can
        # be replaced by ordinary reasoning without advancing the grammar.
        request.all_token_ids.append(8)
        self.assertTrue(manager.accept_tokens(request, [8]))
        self.assertFalse(structured.reasoning_ended)
        self.assertEqual(grammar.accepted, [])
        request.all_token_ids.extend([60, 61])
        self.assertTrue(manager.accept_tokens(request, [60, 61]))
        self.assertTrue(structured.reasoning_ended)
        self.assertEqual(grammar.accepted, [("sequence-gate", [60, 61])])

    def test_explicit_multi_token_end_starts_after_the_whole_marker(self):
        config = ParserEngineConfig(
            name="explicit-sequence-test",
            initial_state=ParserState.REASONING,
            wait_for_reasoning=True,
            terminals={"THINK_START": "<s>", "THINK_END": "<e>"},
            token_id_terminals={"THINK_START": "<s>", "THINK_END": "<e>"},
            transitions={
                (ParserState.REASONING, "THINK_END"): Transition(
                    ParserState.CONTENT, (EventType.REASONING_END,)
                )
            },
        )
        tokenizer = SequenceTokenizer({"<s>": 50}, [(60, "<"), (61, "e>")])
        parser = ExplicitEndParser(tokenizer, parser_engine_config=config)
        self.assertEqual(parser.reasoning_end_token_ids, frozenset())
        self.assertEqual(
            parser.find_reasoning_end([7, 60, 61, 62]),
            ReasoningEnd(1, False, 2),
        )
        self.assertEqual(parser.extract_content_ids([50, 7, 60, 61, 62]), [62])

        manager = StructuredOutputManager.__new__(StructuredOutputManager)
        manager.tokenizer = tokenizer
        manager.reasoner_cls = ExplicitEndReasoningAdapter
        manager.enable_in_reasoning = False
        manager._mixed_backend = None
        structured = SimpleNamespace(
            reasoner=None,
            reasoning_parser_kwargs={"parser_engine_config": config},
            reasoning_ended=None,
            grammar=GrammarProbe(),
        )
        request = SimpleNamespace(
            request_id="explicit-sequence",
            prompt_token_ids=[50],
            all_token_ids=[50],
            structured_output_request=structured,
            use_structured_output=True,
        )
        bounds = manager._get_constraint_bounds(request, [60, 61, 62])
        self.assertEqual((bounds.grammar_start, bounds.constraint_start), (2, 2))

    def test_invalid_prebound_sequences_fail_closed(self):
        config = deepseek_v4_config(True)
        tokenizer = SequenceTokenizer(
            {DSML_THINK_START: 50, DSML_THINK_END: 51}, []
        )
        bad_alias_count = replace(
            config, token_id_terminal_sequences={"TOOL_START": ((60, 61),)}
        )
        with self.assertRaisesRegex(ValueError, "alias count"):
            ExplicitEndParser(tokenizer, parser_engine_config=bad_alias_count)
        bad_extra = replace(
            config, token_id_terminal_sequences={"NOT_AN_EXIT": ((60,),)}
        )
        with self.assertRaisesRegex(ValueError, "non-reasoning terminal"):
            ExplicitEndParser(tokenizer, parser_engine_config=bad_extra)

    def test_native_cached_config_is_not_mutated(self):
        config = deepseek_v4_config(thinking=True)
        parser = self.dsml_parser()
        self.assertIs(parser.parser_engine_config, config)
        self.assertEqual(config.token_id_terminal_sequences, {})
        self.assertIn("TOOL_START", parser._reasoning_end_token_sequences)

    def test_parser_engine_plugin_registrations(self):
        from mixed_tokenizer.vllm_plugin import register
        from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
        from vllm.tool_parsers import ToolParserManager

        register()
        expected = {
            "mixed_qwen3": "MixedQwen3",
            "mixed_glm47": "MixedGlm47Moe",
            "mixed_deepseek_v4": "MixedDeepSeekV4",
            "mixed_deepseek_v41": "MixedDeepSeekV41",
            "mixed_kimi_k2": "MixedKimiK2",
        }
        for name, prefix in expected.items():
            with self.subTest(parser=name):
                reasoning = ReasoningParserManager.get_reasoning_parser(name)
                tool = ToolParserManager.get_tool_parser(name)
                self.assertTrue(reasoning.__name__.startswith(prefix))
                self.assertTrue(tool.__name__.startswith(prefix))
        legacy = {
            "mixed_kimi_k3": ("MixedKimiK3ReasoningParser", "MixedKimiK3ToolParser"),
            "mixed_minimax_m3": ("MixedMiniMaxM3ReasoningParser", "MixedMinimaxM3ToolAdapter"),
        }
        for name, (reasoning_name, tool_name) in legacy.items():
            with self.subTest(parser=name):
                self.assertEqual(
                    ReasoningParserManager.get_reasoning_parser(name).__name__,
                    reasoning_name,
                )
                self.assertEqual(
                    ToolParserManager.get_tool_parser(name).__name__, tool_name
                )


if __name__ == "__main__":
    unittest.main()
