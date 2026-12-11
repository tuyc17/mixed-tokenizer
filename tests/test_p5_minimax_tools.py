"""P5 MiniMax-M3 required/named structural tags on real dual backends."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import xgrammar as xgr
from llguidance import LLMatcher
from llguidance.hf import from_tokenizer
from tokenizers import Tokenizer
from transformers import TokenizersBackend

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.carrier_tools import prepare_parser_tools, restore_carrier_spans
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.grammar_build import (
    build_grammar,
    build_profile,
    reference_tokenizer_info,
    source_grammar,
)
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler, validate_mixed_handle
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.parser_bindings import build_parser_terminal_bindings
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.trusted_constraints import GrammarSpec, tools_spec
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_minimax_m3_tools import MixedMinimaxM3ToolAdapter
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.registered_adapters import MinimaxM3ParserToolAdapter
from vllm.parser.minimax_m3 import NAMESPACE, TOOL_CALL_END, TOOL_CALL_START
from vllm.tool_parsers.structural_tag_registry import get_model_structural_tag
from vllm.v1.structured_output.structural_tag import serialize_modern_structural_tag

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/presearch-nine-v2/minimax-m3/bundle"
SOURCE = ROOT.parent / "model-materials/MiniMax-M3"
UNICODE = "Zürich 東京 🚀"

PARAMETERS = {
    "type": "object",
    "properties": {
        "user_id": {"type": "integer"},
        "note": {"type": "string"},
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sku": {"type": "string"},
                    "quantity": {"type": "integer"},
                },
                "required": ["sku", "quantity"],
                "additionalProperties": False,
            },
        },
        "active": {"type": "boolean"},
        "rating": {"type": "number"},
    },
    "required": ["user_id", "note", "lines"],
    "additionalProperties": False,
}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "create_order",
            "description": "private schema and tool metadata",
            "parameters": PARAMETERS,
            "strict": True,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    },
]
EXPECTED = {
    "user_id": 42,
    "note": UNICODE,
    "lines": [
        {"sku": "book-001", "quantity": 2},
        {"sku": "笔", "quantity": 3},
    ],
    "active": True,
    "rating": -125.0,
}


def element(name: str, value: str) -> str:
    return f"{NAMESPACE}<{name}>{value}{NAMESPACE}</{name}>"


def call(name: str, parameters: str) -> str:
    return (
        f'{TOOL_CALL_START}\n{NAMESPACE}<invoke name="{name}">\n'
        f"{parameters}{NAMESPACE}</invoke>\n{TOOL_CALL_END}"
    )


def valid_order() -> str:
    lines = element(
        "lines",
        element("item", element("sku", "book-001") + element("quantity", "2"))
        + element("item", element("sku", "笔") + element("quantity", "3")),
    )
    parameters = (
        element("user_id", "42")
        + element("note", UNICODE)
        + lines
        + element("active", "true")
        + element("rating", "-1.25e2")
    )
    return call("create_order", parameters)


def request(choice):
    return ChatCompletionRequest(messages=[], tools=TOOLS, tool_choice=choice)


class MiniMaxM3P5ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p5-minimax-tools-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        cls.profile = PROFILES["minimax-m3"]
        reference = load_reference(SOURCE, cls.profile)
        cls.runtime = MixedTokenizer.from_file(BUNDLE / "runtime/mixed_tokenizer.json")
        cls.permutation = load_trusted_mapping(
            BUNDLE / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.native = TokenizersBackend(
            tokenizer_object=Tokenizer.from_str(
                reference.effective_tokenizer_json.decode("utf-8")
            ),
            chat_template=(SOURCE / "chat_template.jinja").read_text(encoding="utf-8"),
        )
        cls.native_info = reference_tokenizer_info(reference, xgr)
        cls.ll_tokenizer = from_tokenizer(cls.native, cls.runtime.model_vocab_size)
        bindings = build_parser_terminal_bindings(
            reference, cls.runtime, cls.permutation, "minimax_m3"
        )
        cls.deployment = build_tokenizer_deployment(
            BUNDLE / "runtime/mixed_tokenizer.json",
            cls.work / "deployment",
            parser_terminal_bindings=bindings,
        )
        cls.tokenizer = MixedVllmTokenizer(cls.deployment)
        build_profile(
            SOURCE,
            BUNDLE / "runtime/mixed_tokenizer.json",
            BUNDLE / "trusted/byte_permutation.json",
            cls.deployment,
            model_profile=cls.profile,
        )
        cls.compiled_xgrammar = {}
        cls.prepared_guidance = {}
        cls.native_xgrammar = {}
        cls.native_guidance = {}

    def grammar_spec(self, choice, *, reasoning=False):
        if not reasoning:
            return tools_spec(TOOLS, choice, model="minimax_m3")
        parsed = request(choice)
        tag = get_model_structural_tag(
            "minimax_m3", parsed.tools, parsed.tool_choice, reasoning=True
        )
        return GrammarSpec(
            "structural_tag",
            tag.model_dump(mode="json", by_alias=True, exclude_none=True),
        )

    def native_matcher(self, backend, spec):
        key = json.dumps(spec.source, sort_keys=True, ensure_ascii=False)
        if backend == "xgrammar":
            if key not in self.native_xgrammar:
                grammar = source_grammar(
                    spec.kind, spec.source, tokenizer_info=self.native_info
                )
                self.native_xgrammar[key] = xgr.GrammarCompiler(
                    self.native_info, max_threads=1, cache_enabled=False
                ).compile_grammar(grammar)
            return xgr.GrammarMatcher(self.native_xgrammar[key])
        if key not in self.native_guidance:
            self.native_guidance[key] = serialize_modern_structural_tag(spec.source)
        matcher = LLMatcher(self.ll_tokenizer, self.native_guidance[key])
        self.assertFalse(matcher.is_error(), matcher.get_error())
        return matcher

    def compile_handle(self, label, choice, backend, *, reasoning=False):
        # Compiler registries bind the tokenizer to one trusted handle root.
        # Distinct immutable handles can safely share it across subtests.
        output = self.work / "handles"
        spec = self.grammar_spec(choice, reasoning=reasoning)
        result = build_grammar(
            SOURCE,
            BUNDLE / "runtime/mixed_tokenizer.json",
            BUNDLE / "trusted/byte_permutation.json",
            self.deployment / "grammar_profile.json",
            spec.kind,
            spec.source,
            output,
            backend=backend,
            model_profile=self.profile,
        )
        self.assertEqual(result["backend"], backend)
        self.assertEqual(result["selection"], "explicit")
        self.assertTrue(Path(result["path"]).is_file())
        prepared = Path(result["path"]).read_bytes()
        self.assertNotIn(b"private schema and tool metadata", prepared)
        self.assertNotIn(b"user_id", prepared)
        previous = os.environ.get("MIXED_GRAMMAR_DIRECTORY")
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(output)
        try:
            self.assertEqual(validate_mixed_handle(self.tokenizer, result["handle"]), backend)
            if backend == "xgrammar":
                self.compiled_xgrammar[result["handle"]] = MixedGrammarCompiler(
                    self.tokenizer, self.runtime.model_vocab_size
                ).compile_handle(result["handle"])
            else:
                MixedLLGuidanceCompiler(
                    self.tokenizer, self.runtime.model_vocab_size
                ).create_matcher(result["handle"])
                self.prepared_guidance[result["handle"]] = prepared
        finally:
            if previous is None:
                os.environ.pop("MIXED_GRAMMAR_DIRECTORY", None)
            else:
                os.environ["MIXED_GRAMMAR_DIRECTORY"] = previous
        return result, self.fresh_matcher(backend, result)

    def fresh_matcher(self, backend, result):
        handle = result["handle"]
        if backend == "xgrammar":
            return xgr.GrammarMatcher(self.compiled_xgrammar[handle])
        return LLMatcher.from_scheme3(
            (BUNDLE / "runtime/mixed_tokenizer.json").read_bytes(),
            self.prepared_guidance[handle],
        )

    def tokens(self, text):
        return self.native.encode(text, add_special_tokens=False)

    def accepts(self, backend, matcher, text):
        tokens = self.tokens(text)
        if backend == "xgrammar":
            for token in tokens:
                if not matcher.accept_token(token):
                    return False
            return matcher.is_completed()
        for token in tokens:
            if matcher.validate_tokens([token]) != 1:
                return False
            if not matcher.consume_tokens([token]):
                return False
        return matcher.is_accepting()

    def test_required_real_handles_enforce_calls_and_nested_schema(self):
        valid = valid_order()
        second = call("lookup", element("query", "shipping status"))
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                result, matcher = self.compile_handle("required", "required", backend)
                self.assertTrue(self.accepts(backend, matcher, valid))
                matcher = self.fresh_matcher(backend, result)
                self.assertTrue(self.accepts(backend, matcher, valid + "\n" + second))
                for text in (
                    "ordinary text, not a tool call",
                    call("create_order", element("user_id", "42")),
                    call(
                        "create_order",
                        element("user_id", "not-an-integer")
                        + element("note", UNICODE)
                        + element("lines", ""),
                    ),
                    valid + "\n" + "ordinary suffix",
                ):
                    matcher = self.fresh_matcher(backend, result)
                    self.assertFalse(self.accepts(backend, matcher, text), text)

    def test_named_real_handles_force_selected_single_call(self):
        named = {"type": "function", "function": {"name": "create_order"}}
        wrong = call("lookup", element("query", "wrong tool"))
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                result, matcher = self.compile_handle("named", named, backend)
                named_spec = tools_spec(TOOLS, named, model="minimax_m3")
                self.assertNotIn("lookup", json.dumps(named_spec.source))
                self.assertTrue(self.accepts(backend, matcher, valid_order()))
                for text in (wrong, "ordinary text", valid_order() + "\n" + valid_order()):
                    matcher = self.fresh_matcher(backend, result)
                    self.assertFalse(self.accepts(backend, matcher, text), text)
        single = tools_spec(
            TOOLS, "required", model="minimax_m3", parallel_tool_calls=False
        )
        self.assertTrue(single.source["format"]["stop_after_first"])

    def test_native_frontends_enforce_required_and_named(self):
        named = {"type": "function", "function": {"name": "create_order"}}
        second = call("lookup", element("query", "shipping status"))
        wrong = call("lookup", element("query", "wrong tool"))
        for choice in ("required", named):
            spec = self.grammar_spec(choice)
            for backend in ("xgrammar", "guidance"):
                with self.subTest(choice=choice, backend=backend):
                    matcher = self.native_matcher(backend, spec)
                    self.assertTrue(self.accepts(backend, matcher, valid_order()))
                    rejected = ["ordinary text"]
                    if choice == "required":
                        matcher = self.native_matcher(backend, spec)
                        self.assertTrue(
                            self.accepts(
                                backend, matcher, valid_order() + "\n" + second
                            )
                        )
                        matcher = self.native_matcher(backend, spec)
                        self.assertTrue(self.accepts(backend, matcher, wrong))
                    else:
                        rejected.extend([wrong, valid_order() + "\n" + valid_order()])
                    for text in rejected:
                        matcher = self.native_matcher(backend, spec)
                        self.assertFalse(self.accepts(backend, matcher, text), text)

    def test_auto_string_trigger_ast_is_not_the_forced_acceptance_path(self):
        auto = tools_spec(TOOLS, "auto", model="minimax_m3")
        self.assertEqual(auto.source["format"]["type"], "triggered_tags")
        self.assertEqual(auto.source["format"]["triggers"], [TOOL_CALL_START])
        self.assertNotIn('"type": "token"', json.dumps(auto.source, indent=2))
        # The existing XGrammar auto path still admits free text and calls.
        for text in ("ordinary text", valid_order()):
            matcher = self.native_matcher("xgrammar", auto)
            self.assertTrue(self.accepts("xgrammar", matcher, text), text)

    def test_reasoner_boundary_keeps_required_call_mandatory(self):
        spec = self.grammar_spec("required", reasoning=True)
        outer = spec.source["format"]
        self.assertEqual(outer["type"], "sequence")
        prefix = outer["elements"][0]
        self.assertEqual(prefix["elements"][0]["type"], "any_text")
        self.assertIn("]<]minimax[>[", prefix["elements"][0]["excludes"])
        end_choice = prefix["elements"][1]
        self.assertEqual(end_choice["type"], "or")
        self.assertEqual(
            end_choice["elements"][1], {"type": "token", "token": 200060}
        )
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                result, _ = self.compile_handle(
                    "reasoning", "required", backend, reasoning=True
                )
                for text_prefix in (
                    "",
                    "</mm:think>",
                    "private reasoning</mm:think>",
                    "private 🚀 reasoning</mm:think>",
                ):
                    with self.subTest(prefix=text_prefix):
                        matcher = self.fresh_matcher(backend, result)
                        text = text_prefix + valid_order()
                        self.assertTrue(self.accepts(backend, matcher, text))
                        native = self.native_matcher(backend, spec)
                        self.assertTrue(self.accepts(backend, native, text))
                for text in ("private reasoning</mm:think>", "reasoning only"):
                    matcher = self.fresh_matcher(backend, result)
                    self.assertFalse(self.accepts(backend, matcher, text), text)
                    native = self.native_matcher(backend, spec)
                    self.assertFalse(self.accepts(backend, native, text), text)

    def test_named_reasoner_rejects_wrong_and_parallel_calls(self):
        named = {"type": "function", "function": {"name": "create_order"}}
        spec = self.grammar_spec(named, reasoning=True)
        wrong = call("lookup", element("query", "wrong tool"))
        for backend in ("xgrammar", "guidance"):
            with self.subTest(backend=backend):
                result, _ = self.compile_handle(
                    "named_reasoning", named, backend, reasoning=True
                )
                for prefix in ("", "private 🚀</mm:think>"):
                    matcher = self.fresh_matcher(backend, result)
                    self.assertTrue(
                        self.accepts(backend, matcher, prefix + valid_order())
                    )
                    native = self.native_matcher(backend, spec)
                    self.assertTrue(
                        self.accepts(backend, native, prefix + valid_order())
                    )
                for text in (wrong, valid_order() + "\n" + valid_order()):
                    matcher = self.fresh_matcher(backend, result)
                    self.assertFalse(self.accepts(backend, matcher, text), text)
                    native = self.native_matcher(backend, spec)
                    self.assertFalse(self.accepts(backend, native, text), text)

    def test_raw_string_character_limits_fail_closed_or_enforced(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "create_order",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "note": {
                                "type": "string",
                                "minLength": 2,
                                "maxLength": 4,
                            }
                        },
                        "required": ["note"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            }
        ]
        spec = tools_spec(tools, "required", model="minimax_m3")
        valid = call("create_order", element("note", "笔🚀"))
        with self.assertRaisesRegex(RuntimeError, "length constraints"):
            self.native_matcher("xgrammar", spec)
        matcher = self.native_matcher("guidance", spec)
        self.assertTrue(self.accepts("guidance", matcher, valid))
        for value in ("x", "abcde"):
            matcher = self.native_matcher("guidance", spec)
            text = call("create_order", element("note", value))
            self.assertFalse(self.accepts("guidance", matcher, text), value)

    def test_native_and_mixed_parsers_roundtrip_required_and_named(self):
        class NativeDelegatingParser(DelegatingParser):
            tool_parser_cls = MinimaxM3ParserToolAdapter

        class MixedDelegatingParser(DelegatingParser):
            tool_parser_cls = MixedMinimaxM3ToolAdapter

        from mixed_tokenizer.transport import bytes_to_carrier

        for choice in (
            "required",
            {"type": "function", "function": {"name": "create_order"}},
        ):
            with self.subTest(choice=choice):
                parsed = request(choice)
                prepared = prepare_parser_tools(parsed.tools, self.permutation)
                mixed_request = parsed.model_copy(
                    deep=True, update={"tools": prepared}
                )
                carrier = bytes_to_carrier(
                    self.permutation.apply(valid_order().encode())
                )
                native_token_ids = self.tokens(valid_order())
                self.assertEqual(
                    self.tokenizer.decode(
                        native_token_ids, skip_special_tokens=False
                    ),
                    carrier,
                )
                with patch(
                    "vllm.parser.engine.parser_engine.make_tool_call_id",
                    return_value="call_minimax_test",
                ):
                    native = NativeDelegatingParser(
                        self.native, tools=parsed.tools
                    )
                    self.assertFalse(
                        native.tool_parser.supports_required_and_named
                    )
                    self.assertEqual(
                        native.tool_parser.structural_tag_model, "minimax_m3"
                    )
                    _, native_content, native_calls = native.parse(
                        valid_order(), parsed, enable_auto_tools=True
                    )
                    mixed = MixedDelegatingParser(
                        self.tokenizer, tools=prepared
                    )
                    self.assertFalse(mixed.tool_parser.supports_required_and_named)
                    self.assertEqual(
                        mixed.tool_parser.structural_tag_model, "minimax_m3"
                    )
                    _, mixed_content, mixed_calls = mixed.parse(
                        carrier, mixed_request, enable_auto_tools=True
                    )

                # False selects native XML parsing. True would take the JSON
                # branch and either drop this call or leak XML as arguments.
                self.assertFalse(native_content)
                self.assertFalse(mixed_content)
                self.assertEqual(len(native_calls), 1)
                self.assertEqual(len(mixed_calls), 1)
                native_call = native_calls[0]
                mixed_call = mixed_calls[0]
                self.assertEqual(native_call.id, "call_minimax_test")
                self.assertEqual(mixed_call.id, native_call.id)
                self.assertEqual(native_call.name, "create_order")
                self.assertEqual(
                    restore_carrier_spans(mixed_call.name, self.permutation),
                    native_call.name,
                )
                self.assertEqual(json.loads(native_call.arguments), EXPECTED)
                self.assertEqual(
                    json.loads(
                        restore_carrier_spans(
                            mixed_call.arguments, self.permutation
                        )
                    ),
                    EXPECTED,
                )

    def test_forced_ast_pins_only_outer_tool_terminals(self):
        named = {"type": "function", "function": {"name": "create_order"}}
        for choice, count in (("required", 2), (named, 1)):
            spec = tools_spec(TOOLS, choice, model="minimax_m3")
            tags = spec.source["format"]["tags"]
            self.assertEqual(len(tags), count)
            for tag in tags:
                self.assertEqual(
                    tag["begin"], {"type": "token", "token": 200058}
                )
                self.assertEqual(
                    tag["end"], {"type": "token", "token": 200053}
                )
                elements = tag["content"]["elements"]
                self.assertEqual(
                    elements[0], {"type": "token", "token": 200052}
                )
                self.assertEqual(elements[1]["type"], "const_string")
                self.assertIn('<invoke name="', elements[1]["value"])
                self.assertEqual(elements[2]["type"], "json_schema")
                self.assertEqual(elements[2]["style"], "minimax_m3_xml")
                self.assertEqual(
                    elements[4], {"type": "token", "token": 200058}
                )
                if count == 1:
                    self.assertEqual(elements[2]["json_schema"], PARAMETERS)
                    self.assertNotIn("lookup", json.dumps(spec.source))

    def test_pinned_terminals_unicode_and_fail_closed(self):
        template = (SOURCE / "chat_template.jinja").read_text(encoding="utf-8")
        self.assertIn("ns_token               = ']<]minimax[>['", template)
        self.assertIn("toolcall_begin_token   = ns_token ~ '<tool_call>'", template)
        self.assertIn("think_end_token        = '</mm:think>'", template)
        self.assertIn("{{ ns }}<item>", template)
        self.assertEqual(self.tokens(TOOL_CALL_START), [200058, 200052])
        self.assertEqual(self.tokens(TOOL_CALL_END), [200058, 200053])
        self.assertEqual(self.tokens("</mm:think>"), [200060])
        self.assertEqual(self.tokens(UNICODE), [90, 7192, 619, 94756, 190740, 128])
        restored = self.permutation.restore(
            carrier_to_bytes(
                self.tokenizer.decode(self.tokens(valid_order()), skip_special_tokens=False)
            )
        ).decode("utf-8")
        self.assertEqual(restored, valid_order())

        with self.assertRaises(ValueError):
            tools_spec(
                TOOLS,
                {"type": "function", "function": {"name": "missing"}},
                model="minimax_m3",
            )
        unsafe = [{"type": "function", "function": {"name": 'bad"name'}}]
        with self.assertRaisesRegex(ValueError, "cannot round-trip"):
            tools_spec(unsafe, "required", model="minimax_m3")
        unconstrained = [
            {
                "type": "function",
                "function": {"name": "create_order", "parameters": {}},
            }
        ]
        with self.assertRaisesRegex(ValueError, "constrained object"):
            tools_spec(unconstrained, "required", model="minimax_m3")
        strict_unconstrained = [
            {
                "type": "function",
                "function": {
                    "name": "create_order",
                    "parameters": {},
                    "strict": True,
                },
            }
        ]
        unconstrained_spec = tools_spec(
            strict_unconstrained, "required", model="minimax_m3"
        )
        with self.assertRaises((ValueError, RuntimeError)):
            source_grammar("structural_tag", unconstrained_spec.source)
        with self.assertRaisesRegex(ValueError, "constrained|unconstrained"):
            serialize_modern_structural_tag(unconstrained_spec.source)
        unsupported = [
            {
                "type": "function",
                "function": {
                    "name": "create_order",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "note": {"type": "string", "pattern": ".*"}
                        },
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            }
        ]
        spec = tools_spec(unsupported, "required", model="minimax_m3")
        with self.assertRaises((ValueError, RuntimeError)):
            source_grammar("structural_tag", spec.source)
        with self.assertRaisesRegex(ValueError, "pattern is not implemented"):
            serialize_modern_structural_tag(spec.source)


if __name__ == "__main__":
    unittest.main()
