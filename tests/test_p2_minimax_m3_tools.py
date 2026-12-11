"""P2 real-material tests for mixed MiniMax-M3 ParserEngine tool calls."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer
from transformers import TokenizersBackend

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.carrier_tools import (
    CarrierSpanDecoder,
    prepare_parser_tools,
    restore_carrier_spans,
)
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.parser_bindings import build_parser_terminal_bindings
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import bytes_to_carrier
from mixed_tokenizer.vllm_minimax_m3_tools import MixedMinimaxM3ToolAdapter
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.minimax_m3 import (
    INVOKE_END,
    NAMESPACE,
    TOOL_CALL_END,
    TOOL_CALL_START,
    MinimaxM3Parser,
)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/presearch-nine-v2/minimax-m3/bundle"
MATERIALS = ROOT.parent / "model-materials"


def element(name: str, body: str) -> str:
    return f"{NAMESPACE}<{name}>{body}{NAMESPACE}</{name}>"


def invoke(name: str, params: str) -> str:
    return f'{NAMESPACE}<invoke name="{name}">{params}{INVOKE_END}'


def tool_block(*invocations: str) -> str:
    body = "\n".join(invocations)
    return f"{TOOL_CALL_START}\n{body}\n{TOOL_CALL_END}"


def complex_params() -> str:
    lines = element(
        "lines",
        element("item", element("sku", "book-001") + element("quantity", "2"))
        + element("item", element("sku", "pen") + element("quantity", "03")),
    )
    shipping = element(
        "shipping", element("address", element("zip", "018956"))
    )
    return (
        element("user_id", "0042")
        + element("active", "true")
        + element("rating", "-1.25e2")
        + element("note", "Zürich > 3")
        + element("tags", element("item", "a") + element("item", "b"))
        + lines
        + shipping
        + element("free", element("t", "x") + element("t", "y"))
        + element("note", "second")
        + element("nothing", "null")
    )


EXPECTED_COMPLEX = {
    "user_id": 42,
    "active": True,
    "rating": -125,
    "note": ["Zürich > 3", "second"],
    "tags": ["a", "b"],
    "lines": [
        {"sku": "book-001", "quantity": 2},
        {"sku": "pen", "quantity": 3},
    ],
    "shipping": {"address": {"zip": 18956}},
    "free": {"t": ["x", "y"]},
    "nothing": None,
}


def make_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "create_order",
                    "description": "private description",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "user_id": {"type": "integer"},
                            "active": {"type": "boolean"},
                            "rating": {"type": "number"},
                            "note": {"type": "string"},
                            "tags": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "lines": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "sku": {"type": "string"},
                                        "quantity": {"type": "integer"},
                                    },
                                },
                            },
                            "shipping": {
                                "type": "object",
                                "properties": {
                                    "address": {
                                        "type": "object",
                                        "properties": {
                                            "zip": {"type": "integer"}
                                        },
                                    }
                                },
                            },
                            "free": {"type": "object"},
                            "nothing": {"type": "null"},
                        },
                    },
                },
            }
        ],
    )


class MixedMinimaxM3ToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p2-minimax-tools-")
        cls.addClassCleanup(cls.temporary.cleanup)
        profile = PROFILES["minimax-m3"]
        reference = load_reference(MATERIALS / profile.material_dir, profile)
        cls.runtime = MixedTokenizer.from_file(
            BUNDLE / "runtime/mixed_tokenizer.json"
        )
        cls.permutation = load_trusted_mapping(
            BUNDLE / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.native = TokenizersBackend(
            tokenizer_object=Tokenizer.from_str(
                reference.effective_tokenizer_json.decode("utf-8")
            )
        )
        bindings = build_parser_terminal_bindings(
            reference,
            cls.runtime,
            cls.permutation,
            "minimax_m3",
        )
        deployment = build_tokenizer_deployment(
            BUNDLE / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "deployment",
            parser_terminal_bindings=bindings,
        )
        cls.tokenizer = MixedVllmTokenizer(deployment)

    def carrier(self, text: str) -> str:
        return bytes_to_carrier(self.permutation.apply(text.encode("utf-8")))

    def restore(self, text: str | None) -> str | None:
        return restore_carrier_spans(text, self.permutation)

    def mixed_adapter(self):
        request = make_request()
        original = request.model_copy(deep=True)
        prepared = prepare_parser_tools(request.tools, self.permutation)
        self.assertEqual(request.tools, original.tools)
        self.assertEqual(prepared[0].function.name, self.carrier("create_order"))
        request = request.model_copy(deep=True, update={"tools": prepared})
        adapter = MixedMinimaxM3ToolAdapter(self.tokenizer, tools=prepared)
        return adapter, request

    def stream(self, adapter, request, chunks):
        previous_text = ""
        previous_ids = []
        deltas = []
        for chunk in chunks:
            delta_ids = self.native.encode(chunk, add_special_tokens=False)
            delta_text = self.tokenizer.decode(
                delta_ids, skip_special_tokens=False
            )
            current_text = previous_text + delta_text
            current_ids = previous_ids + delta_ids
            delta = adapter.extract_tool_calls_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_ids,
                current_ids,
                delta_ids,
                request,
            )
            deltas.append(delta)
            previous_text = current_text
            previous_ids = current_ids
        deltas.append(adapter.finish_streaming())
        return deltas

    def restore_stream(self, deltas):
        content_decoder = CarrierSpanDecoder(self.permutation)
        content_parts = []
        name_parts = {}
        argument_decoders = {}
        argument_parts = {}
        for delta in deltas:
            if delta is None:
                continue
            if delta.content:
                content_parts.append(content_decoder.feed(delta.content))
            for call in delta.tool_calls:
                function = call.function
                if function is None:
                    continue
                if function.name is not None:
                    name_parts.setdefault(call.index, []).append(function.name)
                if function.arguments:
                    decoder = argument_decoders.setdefault(
                        call.index, CarrierSpanDecoder(self.permutation)
                    )
                    decoded = decoder.feed(function.arguments)
                    argument_parts.setdefault(call.index, []).append(decoded)
        content_parts.append(content_decoder.finish())
        names = {
            index: self.restore("".join(parts))
            for index, parts in name_parts.items()
        }
        arguments = {}
        for index, decoder in argument_decoders.items():
            restored = "".join(argument_parts[index]) + decoder.finish()
            arguments[index] = json.loads(restored)
        return "".join(content_parts) or None, names, arguments

    def test_nested_repeated_and_schema_typed_arguments(self):
        adapter, request = self.mixed_adapter()
        native_text = "Dispatch" + tool_block(invoke("create_order", complex_params()))
        result = adapter.extract_tool_calls(self.carrier(native_text), request)
        self.assertTrue(result.tools_called)
        self.assertEqual(self.restore(result.content), "Dispatch")
        self.assertEqual(len(result.tool_calls), 1)
        function = result.tool_calls[0].function
        self.assertEqual(self.restore(function.name), "create_order")
        self.assertEqual(json.loads(self.restore(function.arguments)), EXPECTED_COMPLEX)
        request.skip_special_tokens = True
        self.assertTrue(adapter.adjust_request(request).skip_special_tokens)

    def test_mixed_text_reserved_field_collisions(self):
        adapter, request = self.mixed_adapter()
        mixed = element(
            "free",
            "prefix"
            + element("$text", "child")
            + element("$$text", "grandchild")
            + "suffix",
        )
        native_text = tool_block(invoke("create_order", mixed))
        result = adapter.extract_tool_calls(self.carrier(native_text), request)
        arguments = json.loads(self.restore(result.tool_calls[0].function.arguments))
        self.assertEqual(
            arguments,
            {
                "free": {
                    "$text": "child",
                    "$$text": "grandchild",
                    "$$$text": "prefixsuffix",
                }
            },
        )

    def test_native_default_argument_syntax_is_unchanged(self):
        request = make_request()
        parser = MinimaxM3Parser(self.native, tools=request.tools)
        native_text = tool_block(invoke("create_order", complex_params()))
        result = parser.extract_tool_calls(native_text, request)
        self.assertTrue(result.tools_called)
        self.assertEqual(result.tool_calls[0].function.name, "create_order")
        self.assertEqual(
            json.loads(result.tool_calls[0].function.arguments), EXPECTED_COMPLEX
        )

    def test_character_streaming_restores_multiple_calls(self):
        adapter, request = self.mixed_adapter()
        first = invoke(
            "create_order",
            element("user_id", "7")
            + element("note", "héllo")
            + element("tags", element("item", "x") + element("item", "y")),
        )
        second = invoke(
            "create_order",
            element("active", "false")
            + element("note", "a")
            + element("note", "b"),
        )
        native_text = "Before" + tool_block(first, second)
        deltas = self.stream(adapter, request, list(native_text))
        content, names, arguments = self.restore_stream(deltas)
        self.assertEqual(content, "Before")
        self.assertEqual(names, {0: "create_order", 1: "create_order"})
        self.assertEqual(
            arguments,
            {
                0: {"user_id": 7, "note": "héllo", "tags": ["x", "y"]},
                1: {"active": False, "note": ["a", "b"]},
            },
        )

    def test_coarse_streaming_matches_nonstreaming_complex_arguments(self):
        native_text = tool_block(invoke("create_order", complex_params()))
        adapter, request = self.mixed_adapter()
        deltas = self.stream(adapter, request, [native_text])
        _, names, arguments = self.restore_stream(deltas)
        self.assertEqual(names, {0: "create_order"})
        self.assertEqual(arguments, {0: EXPECTED_COMPLEX})


if __name__ == "__main__":
    unittest.main()
