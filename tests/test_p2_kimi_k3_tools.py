"""Real pinned Kimi-K3 native/mixed tool-parser parity."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.carrier_tools import (
    CarrierSpanDecoder,
    prepare_parser_tools,
    restore_carrier_spans,
)
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.legacy_bindings import build_legacy_parser_bindings
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.tiktoken_native import native_tiktoken_encoding
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_kimi_k3 import MixedKimiK3ReasoningParser
from mixed_tokenizer.vllm_kimi_k3_tools import (
    JSON_ALPHABET,
    XML_WHITESPACE,
    MixedKimiK3ToolParser,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.kimi_k3 import KimiK3Parser
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

ROOT = Path(__file__).resolve().parents[1]
O = "<|open|>"
C = "<|close|>"
S = "<|sep|>"
LITERALS = {
    "think_open": O + "think" + S,
    "think_close": C + "think" + S,
    "response_open": O + "response" + S,
    "response_close": C + "response" + S,
    "message_close": C + "message" + S,
    "tools_open": O + "tools" + S,
    "tools_close": C + "tools" + S,
    "call_open": O + "call",
    "call_close": C + "call" + S,
    "argument_open": O + "argument",
    "argument_close": C + "argument" + S,
    "attribute_tool": "tool",
    "attribute_key": "key",
    "attribute_type": "type",
    "attribute_assignment": '="',
    "attribute_quote_entity": "&quot;",
    "attribute_amp_entity": "&amp;",
    "type_string": "string",
    "xml_whitespace": XML_WHITESPACE,
    "json_alphabet": JSON_ALPHABET,
}


class NativeKimiTiktoken:
    def __init__(self, reference):
        self.encoding = native_tiktoken_encoding(reference)

    def encode(self, text, **kwargs):
        return self.encoding.encode(text, allowed_special="all")

    def decode(self, ids, skip_special_tokens=False):
        return self.encoding.decode(list(ids))


class NativeKimiK3DelegatingParser(KimiK3Parser):
    reasoning_parser_cls = KimiK3ReasoningParser
    tool_parser_cls = KimiK3ToolParser


class MixedKimiK3DelegatingParser(KimiK3Parser):
    reasoning_parser_cls = MixedKimiK3ReasoningParser
    tool_parser_cls = MixedKimiK3ToolParser


def escape_attr(value):
    return str(value).replace("&", "&amp;").replace('"', "&quot;")


def open_tag(tag, attrs=()):
    return (
        O
        + tag
        + "".join(f' {key}="{escape_attr(value)}"' for key, value in attrs)
        + S
    )


def close_tag(tag):
    return C + tag + S


def argument(key, value_type, value):
    return (
        open_tag("argument", (("key", key), ("type", value_type)))
        + value
        + close_tag("argument")
    )


def call(tool, index, arguments=()):
    return (
        open_tag("call", (("tool", tool), ("index", index)))
        + "".join(arguments)
        + close_tag("call")
    )


def make_request():
    return ChatCompletionRequest(
        model="pinned-kimi-k3",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": 'calc&"',
                    "parameters": {
                        "type": "object",
                        "properties": {
                            'k&"': {"type": "string"},
                            "obj": {"type": "object"},
                            "exp": {"type": "number"},
                            "bad": {"type": "object"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "second",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "flag": {"type": "boolean"},
                            "nothing": {"type": "null"},
                            "plain": {"type": "string"},
                        },
                    },
                },
            },
        ],
        tool_choice="auto",
        include_reasoning=True,
    )


class RealKimiK3ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p2-real-kimi-k3-tools-")
        cls.addClassCleanup(cls.temporary.cleanup)
        profile = PROFILES["kimi-k3"]
        bundle = ROOT / "artifacts/presearch-nine-v2/kimi-k3/bundle"
        reference = load_reference(
            ROOT.parent / "model-materials" / profile.material_dir, profile
        )
        cls.runtime = MixedTokenizer.from_file(bundle / "runtime/mixed_tokenizer.json")
        cls.permutation = load_trusted_mapping(
            bundle / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.native_tokenizer = NativeKimiTiktoken(reference)
        cls.bindings = build_legacy_parser_bindings(
            cls.runtime,
            cls.permutation,
            "kimi_k3",
            LITERALS,
            cls.native_tokenizer.encode,
            cls.native_tokenizer.decode,
        )
        cls.deployment = build_tokenizer_deployment(
            bundle / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "deployment",
            legacy_parser_bindings=cls.bindings,
        )
        cls.mixed_tokenizer = MixedVllmTokenizer(cls.deployment)
        cls.request = make_request()
        cls.prepared_tools = prepare_parser_tools(cls.request.tools, cls.permutation)

        nested = json.dumps(
            {"Zürich": [1, True, None, {"q": "a\n\"b\""}]},
            ensure_ascii=False,
        )
        cls.transcript = (
            LITERALS["think_open"]
            + 'plan "é"'
            + LITERALS["think_close"]
            + LITERALS["response_open"]
            + "I'll call café\nNext"
            + LITERALS["response_close"]
            + LITERALS["tools_open"]
            + call(
                'calc&"',
                1,
                (
                    argument('k&"', "string", 'line1\n"quoted" \\ café &'),
                    argument("obj", "object", nested),
                    argument("exp", "number", "1e2"),
                    argument("bad", "object", '{"x":'),
                ),
            )
            + call(
                "second",
                2,
                (
                    argument("flag", "boolean", "true"),
                    argument("nothing", "null", "null"),
                    argument("plain", "string", "b"),
                ),
            )
            + LITERALS["tools_close"]
            + LITERALS["message_close"]
        )
        cls.transcript_ids = cls.native_tokenizer.encode(cls.transcript)
        if cls.native_tokenizer.decode(cls.transcript_ids) != cls.transcript:
            raise ValueError("pinned tiktoken fixture is not exact")

    def restore_carrier(self, value):
        if value is None:
            return None
        return self.permutation.restore(carrier_to_bytes(value)).decode("utf-8")

    def native_parser(self):
        return NativeKimiK3DelegatingParser(self.native_tokenizer, self.request.tools)

    def mixed_parser(self):
        return MixedKimiK3DelegatingParser(self.mixed_tokenizer, self.prepared_tools)

    def normalized_nonstream(self, parser, text, *, mixed):
        reasoning, content, calls = parser.parse(
            text,
            self.request,
            enable_auto_tools=True,
            model_output_token_ids=self.transcript_ids,
        )
        restore = restore_carrier_spans if mixed else lambda value, _: value
        if mixed:
            reasoning = self.restore_carrier(reasoning)
            content = self.restore_carrier(content)
        return {
            "reasoning": reasoning,
            "content": content,
            "calls": [
                {
                    "name": restore(call.name, self.permutation),
                    "arguments": restore(call.arguments, self.permutation),
                }
                for call in calls or []
            ],
        }

    def test_real_binding_sequences_and_nonstream_parity(self):
        for role, literal in LITERALS.items():
            with self.subTest(role=role):
                ids = self.bindings["configs"]["kimi_k3"]["roles"][role]
                self.assertEqual(self.native_tokenizer.decode(ids), literal)
                carrier = self.bindings["configs"]["kimi_k3"]["carriers"][role]
                self.assertEqual(self.restore_carrier(carrier), literal)

        native_text = self.native_tokenizer.decode(self.transcript_ids)
        mixed_text = self.mixed_tokenizer.decode(
            self.transcript_ids, skip_special_tokens=False
        )
        native = self.normalized_nonstream(
            self.native_parser(), native_text, mixed=False
        )
        mixed = self.normalized_nonstream(
            self.mixed_parser(), mixed_text, mixed=True
        )
        self.assertEqual(mixed, native)
        self.assertEqual(native["reasoning"], 'plan "é"')
        self.assertEqual(native["content"], "I'll call café\nNext")
        self.assertEqual(len(native["calls"]), 2)
        self.assertEqual(native["calls"][0]["name"], 'calc&"')
        arguments = json.loads(native["calls"][0]["arguments"])
        self.assertEqual(arguments['k&"'], 'line1\n"quoted" \\ café &')
        self.assertEqual(arguments["exp"], 100.0)
        self.assertEqual(arguments["bad"], '{"x":')
        self.assertEqual(arguments["obj"]["Zürich"][3]["q"], 'a\n"b"')

    def run_native_stream(self, chunk_sizes):
        parser = self.native_parser()
        previous = ""
        previous_ids = []
        reasoning_parts = []
        content_parts = []
        calls = {}
        offset = 0
        for chunk_size in chunk_sizes:
            delta_ids = self.transcript_ids[offset : offset + chunk_size]
            if not delta_ids:
                continue
            offset += len(delta_ids)
            current_ids = [*previous_ids, *delta_ids]
            current = self.native_tokenizer.decode(current_ids)
            delta = parser.parse_delta(
                current[len(previous) :],
                list(delta_ids),
                self.request,
                finished=offset == len(self.transcript_ids),
            )
            if delta is not None:
                reasoning_parts.append(delta.reasoning or "")
                content_parts.append(delta.content or "")
                for tool in delta.tool_calls or []:
                    slot = calls.setdefault(tool.index, {"name": "", "arguments": ""})
                    slot["name"] += tool.function.name or ""
                    slot["arguments"] += tool.function.arguments or ""
            previous = current
            previous_ids = current_ids
        self.assertEqual(offset, len(self.transcript_ids))
        return {
            "reasoning": "".join(reasoning_parts),
            "content": "".join(content_parts),
            "calls": [calls[index] for index in sorted(calls)],
        }

    def run_mixed_stream(self, chunk_sizes):
        parser = self.mixed_parser()
        previous = ""
        previous_ids = []
        reasoning_decoder = CarrierSpanDecoder(self.permutation)
        content_decoder = CarrierSpanDecoder(self.permutation)
        reasoning_parts = []
        content_parts = []
        calls = {}
        offset = 0
        for chunk_size in chunk_sizes:
            delta_ids = self.transcript_ids[offset : offset + chunk_size]
            if not delta_ids:
                continue
            offset += len(delta_ids)
            current_ids = [*previous_ids, *delta_ids]
            current = self.mixed_tokenizer.decode(
                current_ids, skip_special_tokens=False
            )
            delta = parser.parse_delta(
                current[len(previous) :],
                list(delta_ids),
                self.request,
                finished=offset == len(self.transcript_ids),
            )
            if delta is not None:
                reasoning_parts.append(reasoning_decoder.feed(delta.reasoning or ""))
                content_parts.append(content_decoder.feed(delta.content or ""))
                for tool in delta.tool_calls or []:
                    slot = calls.setdefault(
                        tool.index,
                        {
                            "name_decoder": CarrierSpanDecoder(self.permutation),
                            "arguments_decoder": CarrierSpanDecoder(self.permutation),
                            "name": [],
                            "arguments": [],
                        },
                    )
                    slot["name"].append(
                        slot["name_decoder"].feed(tool.function.name or "")
                    )
                    slot["arguments"].append(
                        slot["arguments_decoder"].feed(tool.function.arguments or "")
                    )
            previous = current
            previous_ids = current_ids
        self.assertEqual(offset, len(self.transcript_ids))
        reasoning_parts.append(reasoning_decoder.finish())
        content_parts.append(content_decoder.finish())
        restored_calls = []
        for index in sorted(calls):
            slot = calls[index]
            slot["name"].append(slot["name_decoder"].finish())
            slot["arguments"].append(slot["arguments_decoder"].finish())
            restored_calls.append(
                {
                    "name": "".join(slot["name"]),
                    "arguments": "".join(slot["arguments"]),
                }
            )
        return {
            "reasoning": "".join(reasoning_parts),
            "content": "".join(content_parts),
            "calls": restored_calls,
        }

    def test_real_streaming_parity_across_token_splits(self):
        for chunk_size in (1, 2, 3, 5, 17, len(self.transcript_ids)):
            with self.subTest(chunk_size=chunk_size):
                sizes = [chunk_size] * len(self.transcript_ids)
                native = self.run_native_stream(sizes)
                mixed = self.run_mixed_stream(sizes)
                self.assertEqual(mixed, native)

    def test_reasoner_only_real_deployment_cannot_claim_tool_support(self):
        base_names = (
            "think_open",
            "think_close",
            "response_open",
            "response_close",
            "message_close",
        )
        base_bindings = build_legacy_parser_bindings(
            self.runtime,
            self.permutation,
            "kimi_k3",
            {role: LITERALS[role] for role in base_names},
            self.native_tokenizer.encode,
            self.native_tokenizer.decode,
        )
        with tempfile.TemporaryDirectory(prefix="p2-kimi-k3-base-") as directory:
            deployment = build_tokenizer_deployment(
                ROOT
                / "artifacts/presearch-nine-v2/kimi-k3/bundle/runtime/mixed_tokenizer.json",
                Path(directory) / "deployment",
                legacy_parser_bindings=base_bindings,
            )
            tokenizer = MixedVllmTokenizer(deployment)
            with self.assertRaisesRegex(ValueError, "tool binding missing role"):
                MixedKimiK3ToolParser(tokenizer, self.prepared_tools)

    def test_native_pattern_hook_preserves_tolerant_native_markers(self):
        parser = KimiK3ToolParser(self.native_tokenizer, self.request.tools)
        degraded = O + " response " + S + "answer" + C + " response " + S
        result = parser.extract_tool_calls(degraded, self.request)
        self.assertFalse(result.tools_called)
        self.assertEqual(result.content, "answer")

        mixed = MixedKimiK3ToolParser(self.mixed_tokenizer, self.prepared_tools)
        adjusted = mixed.adjust_request(self.request)
        self.assertFalse(adjusted.skip_special_tokens)
        self.assertFalse(adjusted.spaces_between_special_tokens)


if __name__ == "__main__":
    unittest.main()
