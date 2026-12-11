"""Real pinned-profile native/mixed ParserEngine ToolAdapter parity tests."""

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
from mixed_tokenizer.codec import parse_json
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.parser_bindings import (
    build_parser_terminal_bindings,
    native_parser_engine_config,
)
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.vllm_reasoning import (
    MixedDeepSeekV4ReasoningAdapter,
    MixedDeepSeekV4ToolAdapter,
    MixedDeepSeekV41ReasoningAdapter,
    MixedDeepSeekV41ToolAdapter,
    MixedGlm47MoeReasoningAdapter,
    MixedGlm47MoeToolAdapter,
    MixedKimiK2ReasoningAdapter,
    MixedKimiK2ToolAdapter,
    MixedQwen3ReasoningAdapter,
    MixedQwen3ToolAdapter,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.parser.abstract_parser import DelegatingParser
from vllm.parser.engine.registered_adapters import (
    DeepSeekV4ParserReasoningAdapter,
    DeepSeekV4ParserToolAdapter,
    DeepSeekV41ParserReasoningAdapter,
    DeepSeekV41ParserToolAdapter,
    Glm47MoeParserReasoningAdapter,
    Glm47MoeParserToolAdapter,
    KimiK2ParserReasoningAdapter,
    KimiK2ParserToolAdapter,
    Qwen3ParserReasoningAdapter,
    Qwen3ParserToolAdapter,
)

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/presearch-nine-v2"
MATERIALS = ROOT.parent / "model-materials"
KWARGS = {"chat_template_kwargs": {"thinking": True, "enable_thinking": True}}
CASES = {
    "qwen36-27b": (
        "qwen3",
        Qwen3ParserToolAdapter,
        MixedQwen3ToolAdapter,
        Qwen3ParserReasoningAdapter,
        MixedQwen3ReasoningAdapter,
    ),
    "qwen38-27b-current": (
        "qwen3",
        Qwen3ParserToolAdapter,
        MixedQwen3ToolAdapter,
        Qwen3ParserReasoningAdapter,
        MixedQwen3ReasoningAdapter,
    ),
    "glm52": (
        "glm47_moe",
        Glm47MoeParserToolAdapter,
        MixedGlm47MoeToolAdapter,
        Glm47MoeParserReasoningAdapter,
        MixedGlm47MoeReasoningAdapter,
    ),
    "glm53": (
        "glm47_moe",
        Glm47MoeParserToolAdapter,
        MixedGlm47MoeToolAdapter,
        Glm47MoeParserReasoningAdapter,
        MixedGlm47MoeReasoningAdapter,
    ),
    "deepseek-v4-flash": (
        "deepseek_v4",
        DeepSeekV4ParserToolAdapter,
        MixedDeepSeekV4ToolAdapter,
        DeepSeekV4ParserReasoningAdapter,
        MixedDeepSeekV4ReasoningAdapter,
    ),
    "deepseek-v41-flash": (
        "deepseek_v41",
        DeepSeekV41ParserToolAdapter,
        MixedDeepSeekV41ToolAdapter,
        DeepSeekV41ParserReasoningAdapter,
        MixedDeepSeekV41ReasoningAdapter,
    ),
    "kimi-k26": (
        "kimi_k2",
        KimiK2ParserToolAdapter,
        MixedKimiK2ToolAdapter,
        KimiK2ParserReasoningAdapter,
        MixedKimiK2ReasoningAdapter,
    ),
}

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Return a weather observation.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "count": {"type": "integer"},
                "units": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city", "count", "units"],
            "additionalProperties": False,
        },
    },
}
EXPECTED_ARGS = {"city": "Zürich", "count": 3, "units": "celsius"}
BEFORE = "Before. "
AFTER = " After."
REASONING = "Need weather."


class NativeTiktokenTokenizer:
    """Expose the original Kimi tiktoken encoding through the vLLM interface."""

    def __init__(self, reference):
        from mixed_tokenizer.tiktoken_native import native_tiktoken_encoding

        self.encoding = native_tiktoken_encoding(reference)
        self._vocab = dict(parse_json(reference.effective_tokenizer_json)["special_tokens"])

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text, **kwargs):
        return self.encoding.encode(text, allowed_special="all")

    def decode(self, ids, skip_special_tokens=False):
        return self.encoding.decode(list(ids))

    @property
    def all_special_tokens(self):
        return list(self._vocab)

    @property
    def all_special_ids(self):
        return list(self._vocab.values())


def _request():
    return ChatCompletionRequest(
        model="parser-tool-parity",
        messages=[{"role": "user", "content": "Check the weather."}],
        tools=[TOOL_SCHEMA],
        tool_choice="auto",
        include_reasoning=True,
    )


def _parser_request(fixture, mixed):
    request = _request()
    if mixed:
        request.tools = prepare_parser_tools(
            request.tools, fixture["permutation"]
        )
    return request


def _tool_text(parser_name):
    if parser_name == "qwen3":
        return (
            "<tool_call>\n<function=get_weather>\n"
            "<parameter=city>Zürich</parameter>\n"
            "<parameter=count>3</parameter>\n"
            "<parameter=units>celsius</parameter>\n"
            "</function>\n</tool_call>"
        )
    if parser_name == "glm47_moe":
        return (
            "<tool_call>get_weather"
            "<arg_key>city</arg_key><arg_value>Zürich</arg_value>"
            "<arg_key>count</arg_key><arg_value>3</arg_value>"
            "<arg_key>units</arg_key><arg_value>celsius</arg_value>"
            "</tool_call>"
        )
    if parser_name in ("deepseek_v4", "deepseek_v41"):
        space = " " if parser_name == "deepseek_v41" else ""
        wrapper = " calls" if space else "tool_calls"
        invoke = " invoke" if space else "invoke"
        parameter = " parameter" if space else "parameter"
        return (
            f"<｜DSML｜{wrapper}>"
            f'<｜DSML｜{invoke} name="get_weather">'
            f'<｜DSML｜{parameter} name="city" string="true">Zürich'
            f"</｜DSML｜{parameter}>"
            f'<｜DSML｜{parameter} name="count" string="false">3'
            f"</｜DSML｜{parameter}>"
            f'<｜DSML｜{parameter} name="units" string="true">celsius'
            f"</｜DSML｜{parameter}>"
            f"</｜DSML｜{invoke}></｜DSML｜{wrapper}>"
        )
    if parser_name == "kimi_k2":
        return (
            "<|tool_calls_section_begin|><|tool_call_begin|>"
            "functions.get_weather:0<|tool_call_argument_begin|>"
            '{"city":"Zürich","count":3,"units":"celsius"}'
            "<|tool_call_end|><|tool_calls_section_end|>"
        )
    raise AssertionError(f"unhandled parser family: {parser_name}")


def _decode(tokenizer, ids):
    return tokenizer.decode(list(ids), skip_special_tokens=False)


def _restore(fixture, value):
    return restore_carrier_spans(value, fixture["permutation"])


def _prepare_stream(fixture, expected_text):
    """Encode once, then use identical original IDs at valid decode boundaries."""
    native = fixture["native_tokenizer"]
    mixed = fixture["mixed_tokenizer"]
    ids = list(native.encode(expected_text, add_special_tokens=False))
    if not ids:
        raise AssertionError("tool transcript unexpectedly produced no token IDs")
    native_full = _decode(native, ids)
    mixed_full = _decode(mixed, ids)
    if native_full != expected_text:
        raise AssertionError(
            f"original tokenizer round-trip changed transcript: {native_full!r}"
        )
    if _restore(fixture, mixed_full) != native_full:
        raise AssertionError("mixed decode does not restore the original transcript")

    chunks = []
    start = 0
    previous_native = ""
    previous_mixed = ""
    for end in range(1, len(ids) + 1):
        try:
            native_prefix = _decode(native, ids[:end])
        except UnicodeError:
            # A token can end inside a UTF-8 sequence; wait for its continuation.
            continue
        if not native_full.startswith(native_prefix):
            # Wait rather than inventing replacement-character deltas for an
            # incomplete UTF-8 prefix. The complete transcript stays authoritative.
            continue
        mixed_prefix = _decode(mixed, ids[:end])
        if _restore(fixture, mixed_prefix) != native_prefix:
            raise AssertionError(f"trusted carrier prefix mismatch at token {end}")
        chunks.append(
            (
                ids[start:end],
                native_prefix[len(previous_native) :],
                mixed_prefix[len(previous_mixed) :],
            )
        )
        start = end
        previous_native = native_prefix
        previous_mixed = mixed_prefix
    if start != len(ids) or previous_native != native_full:
        raise AssertionError("failed to cover the complete canonical token stream")
    if len(chunks) < 4:
        raise AssertionError("tool transcript did not exercise split streaming deltas")
    return ids, mixed_full, chunks


def _normalized_id(value, fixture, mixed):
    if mixed and value and all(0xE000 <= ord(char) <= 0xE0FF for char in value):
        value = _restore(fixture, value)
    if value is not None and value.startswith("functions."):
        return value
    # Other families generate fresh random IDs independently in the two parsers.
    return None


def _normalize_result(result, fixture, mixed=False):
    restore = (lambda value: _restore(fixture, value)) if mixed else (lambda x: x)
    calls = []
    for call in result.tool_calls:
        calls.append(
            (
                _normalized_id(call.id, fixture, mixed),
                call.type,
                restore(call.function.name),
                restore(call.function.arguments),
            )
        )
    return {
        "tools_called": result.tools_called,
        "content": restore(result.content),
        "calls": tuple(calls),
    }


def _normalize_composed(reasoning, content, calls, fixture, mixed=False):
    restore = (lambda value: _restore(fixture, value)) if mixed else (lambda x: x)
    normalized_calls = []
    for call in calls or []:
        normalized_calls.append(
            (
                _normalized_id(getattr(call, "id", None), fixture, mixed),
                restore(call.name),
                restore(call.arguments),
            )
        )
    return restore(reasoning), restore(content), tuple(normalized_calls)


def _normalize_deltas(deltas, fixture, mixed=False):
    """Normalize a stream with UTF-8-safe restoration of argument fragments."""
    restore = (lambda value: _restore(fixture, value)) if mixed else (lambda x: x)
    argument_decoders = {}
    normalized = []
    for delta in deltas:
        if delta is None:
            normalized.append(None)
            continue
        calls = []
        for call in delta.tool_calls:
            function = call.function
            name = restore(function.name) if function is not None else None
            arguments = function.arguments if function is not None else None
            if mixed and arguments is not None:
                decoder = argument_decoders.get(call.index)
                if decoder is None:
                    decoder = CarrierSpanDecoder(fixture["permutation"])
                    argument_decoders[call.index] = decoder
                arguments = decoder.feed(arguments)
            calls.append(
                (
                    call.index,
                    _normalized_id(call.id, fixture, mixed),
                    call.type,
                    (name, arguments),
                )
            )
        normalized.append(
            (delta.role, restore(delta.content), restore(delta.reasoning), tuple(calls))
        )
    for index, decoder in argument_decoders.items():
        remainder = decoder.finish()
        if remainder:
            raise AssertionError(
                f"unexpected pending restored arguments for tool {index}: {remainder!r}"
            )
    return normalized


def _stream_parts(deltas):
    content = []
    reasoning = []
    names = []
    arguments = {}
    for delta in deltas:
        if delta is None:
            continue
        _, delta_content, delta_reasoning, calls = delta
        if delta_content:
            content.append(delta_content)
        if delta_reasoning:
            reasoning.append(delta_reasoning)
        for index, _call_id, _call_type, (name, args) in calls:
            if name:
                names.append(name)
            if args:
                arguments.setdefault(index, []).append(args)
    return (
        "".join(content),
        "".join(reasoning),
        "".join(names),
        {index: "".join(parts) for index, parts in arguments.items()},
    )


def _all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _all_strings(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _all_strings(item)


def _keeps_post_tool_content(parser_name):
    return parser_name in ("qwen3", "glm47_moe")


def _raw_content(parser_name, *, before):
    return (BEFORE if before else "") + (
        AFTER if _keeps_post_tool_content(parser_name) else ""
    )


def _nonstream_content(parser_name, *, before):
    # A one-pass native parse feeds the whole transcript as one event batch.
    # ParserEngine defers text following a tool event in that batch, even for
    # Qwen/GLM grammars that return to CONTENT and emit it when delta-split.
    if not before:
        return None
    if _keeps_post_tool_content(parser_name):
        return BEFORE.strip()
    return BEFORE


def _stream_final_content(parser_name):
    content = _raw_content(parser_name, before=True)
    if _keeps_post_tool_content(parser_name):
        content = content.strip()
    return content or None


class RealParserToolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p2-parser-tools-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixtures = {}
        for profile_name, classes in CASES.items():
            parser_name, native_cls, mixed_cls, native_reasoning, mixed_reasoning = classes
            profile = PROFILES[profile_name]
            root = BASE / profile_name
            artifact = root / "bundle/runtime/mixed_tokenizer.json"
            reference = load_reference(MATERIALS / profile.material_dir, profile)
            source_config = json.loads(
                (MATERIALS / profile.material_dir / "tokenizer_config.json").read_text()
            )
            chat_template = source_config.get("chat_template")
            if not isinstance(chat_template, str):
                chat_template = None
            runtime = MixedTokenizer.from_file(artifact)
            permutation = load_trusted_mapping(
                root / "bundle/trusted/byte_permutation.json",
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            bindings = build_parser_terminal_bindings(
                reference, runtime, permutation, parser_name, chat_template=chat_template
            )
            deployment = build_tokenizer_deployment(
                artifact,
                Path(cls.temporary.name) / profile_name,
                parser_terminal_bindings=bindings,
            )
            if reference.native_tiktoken_model is not None:
                native_tokenizer = NativeTiktokenTokenizer(reference)
                if profile_name != "kimi-k26":
                    raise AssertionError("unexpected tiktoken profile")
            else:
                native_tokenizer = TokenizersBackend(
                    tokenizer_object=Tokenizer.from_str(
                        reference.effective_tokenizer_json.decode("utf-8")
                    ),
                    chat_template=chat_template,
                )
            fixture = {
                "profile_name": profile_name,
                "parser_name": parser_name,
                "native_cls": native_cls,
                "mixed_cls": mixed_cls,
                "permutation": permutation,
                "native_tokenizer": native_tokenizer,
                "mixed_tokenizer": MixedVllmTokenizer(deployment),
            }
            tool = _tool_text(parser_name)
            content_text = BEFORE + tool + AFTER
            implicit_text = REASONING + tool + AFTER
            content_ids, content_carrier, content_stream = _prepare_stream(
                fixture, content_text
            )
            implicit_ids, implicit_carrier, implicit_stream = _prepare_stream(
                fixture, implicit_text
            )
            fixture.update(
                {
                    "content_text": content_text,
                    "content_carrier": content_carrier,
                    "content_ids": content_ids,
                    "content_stream": content_stream,
                    "implicit_text": implicit_text,
                    "implicit_carrier": implicit_carrier,
                    "implicit_ids": implicit_ids,
                    "implicit_stream": implicit_stream,
                    "native_composed_cls": type(
                        f"Native{parser_name}ToolParityParser",
                        (DelegatingParser,),
                        {
                            "reasoning_parser_cls": native_reasoning,
                            "tool_parser_cls": native_cls,
                        },
                    ),
                    "mixed_composed_cls": type(
                        f"Mixed{parser_name}ToolParityParser",
                        (DelegatingParser,),
                        {
                            "reasoning_parser_cls": mixed_reasoning,
                            "tool_parser_cls": mixed_cls,
                        },
                    ),
                }
            )
            cls.fixtures[profile_name] = fixture

    def _assert_no_marker_leakage(self, fixture, *values):
        config = native_parser_engine_config(fixture["parser_name"])
        markers = sorted(
            literal for literal in config.terminal_literals if "<" in literal
        )
        for value in values:
            for text in _all_strings(value):
                for marker in markers:
                    self.assertNotIn(
                        marker,
                        text,
                        (fixture["profile_name"], marker, text),
                    )

    def _run_tool_stream(self, fixture, mixed):
        adapter_cls = fixture["mixed_cls" if mixed else "native_cls"]
        tokenizer = fixture["mixed_tokenizer" if mixed else "native_tokenizer"]
        request = _parser_request(fixture, mixed)
        parser = adapter_cls(tokenizer, tools=request.tools, **KWARGS)
        previous_text = ""
        previous_ids = []
        deltas = []
        for delta_ids, native_delta, mixed_delta in fixture["content_stream"]:
            delta_text = mixed_delta if mixed else native_delta
            current_text = previous_text + delta_text
            current_ids = previous_ids + delta_ids
            deltas.append(
                parser.extract_tool_calls_streaming(
                    previous_text,
                    current_text,
                    delta_text,
                    previous_ids,
                    current_ids,
                    delta_ids,
                    request,
                )
            )
            previous_text = current_text
            previous_ids = current_ids
        return parser, deltas, parser.finish_streaming()

    def _run_composed_stream(self, fixture, mixed):
        parser_cls = fixture["mixed_composed_cls" if mixed else "native_composed_cls"]
        tokenizer = fixture["mixed_tokenizer" if mixed else "native_tokenizer"]
        request = _parser_request(fixture, mixed)
        parser = parser_cls(tokenizer, tools=request.tools, **KWARGS)
        deltas = []
        chunks = fixture["implicit_stream"]
        for index, (delta_ids, native_delta, mixed_delta) in enumerate(chunks):
            deltas.append(
                parser.parse_delta(
                    mixed_delta if mixed else native_delta,
                    list(delta_ids),
                    request,
                    prompt_token_ids=[] if index == 0 else None,
                    finished=index == len(chunks) - 1,
                )
            )
        return deltas

    def test_nonstream_tool_adapter_parity_argument_conversion_and_content(self):
        for profile_name, fixture in self.fixtures.items():
            with self.subTest(profile=profile_name):
                native_request = _parser_request(fixture, mixed=False)
                mixed_request = _parser_request(fixture, mixed=True)
                native = fixture["native_cls"](
                    fixture["native_tokenizer"], tools=native_request.tools, **KWARGS
                )
                mixed = fixture["mixed_cls"](
                    fixture["mixed_tokenizer"], tools=mixed_request.tools, **KWARGS
                )
                native_result = native.extract_tool_calls(
                    fixture["content_text"], native_request
                )
                mixed_result = mixed.extract_tool_calls(
                    fixture["content_carrier"], mixed_request
                )
                native_normalized = _normalize_result(native_result, fixture)
                mixed_normalized = _normalize_result(mixed_result, fixture, mixed=True)
                self.assertTrue(native_normalized["tools_called"])
                self.assertEqual(
                    native_normalized["content"],
                    _nonstream_content(fixture["parser_name"], before=True),
                )
                self.assertEqual(len(native_normalized["calls"]), 1)
                call_id, call_type, name, arguments = native_normalized["calls"][0]
                self.assertEqual(call_type, "function")
                self.assertEqual(name, "get_weather")
                self.assertEqual(json.loads(arguments), EXPECTED_ARGS)
                if fixture["parser_name"] == "kimi_k2":
                    self.assertEqual(call_id, "functions.get_weather:0")
                self._assert_no_marker_leakage(
                    fixture, native_normalized, mixed_normalized
                )
                self.assertEqual(native_normalized, mixed_normalized)

    def test_streaming_tool_adapter_split_delta_parity_and_final_semantics(self):
        for profile_name, fixture in self.fixtures.items():
            with self.subTest(profile=profile_name):
                native_parser, native_deltas, native_finish = self._run_tool_stream(
                    fixture, mixed=False
                )
                mixed_parser, mixed_deltas, mixed_finish = self._run_tool_stream(
                    fixture, mixed=True
                )
                native_normalized = _normalize_deltas(
                    [*native_deltas, native_finish], fixture
                )
                mixed_normalized = _normalize_deltas(
                    [*mixed_deltas, mixed_finish], fixture, mixed=True
                )

                native_final = native_parser._parser_engine._build_extracted_result(
                    *native_deltas, native_finish
                )
                mixed_final = mixed_parser._parser_engine._build_extracted_result(
                    *mixed_deltas, mixed_finish
                )
                native_result = _normalize_result(native_final, fixture)
                mixed_result = _normalize_result(mixed_final, fixture, mixed=True)
                self.assertTrue(native_result["tools_called"])
                self.assertEqual(
                    native_result["content"],
                    _stream_final_content(fixture["parser_name"]),
                )
                self.assertEqual(len(native_result["calls"]), 1)
                self.assertEqual(native_result["calls"][0][2], "get_weather")
                self.assertEqual(
                    json.loads(native_result["calls"][0][3]), EXPECTED_ARGS
                )

                content, reasoning, names, arguments = _stream_parts(native_normalized)
                self.assertEqual(
                    content, _raw_content(fixture["parser_name"], before=True)
                )
                self.assertEqual(reasoning, "")
                self.assertEqual(names, "get_weather")
                self.assertEqual(set(arguments), {0})
                self.assertEqual(json.loads(arguments[0]), EXPECTED_ARGS)
                self._assert_no_marker_leakage(
                    fixture, native_normalized, mixed_normalized
                )
                self.assertEqual(native_result, mixed_result)
                self.assertEqual(native_normalized, mixed_normalized)

    def test_reasoning_to_tool_implicit_exit_nonstream_and_streaming_parity(self):
        for profile_name, fixture in self.fixtures.items():
            with self.subTest(profile=profile_name):
                native_request = _parser_request(fixture, mixed=False)
                mixed_request = _parser_request(fixture, mixed=True)
                native = fixture["native_composed_cls"](
                    fixture["native_tokenizer"], tools=native_request.tools, **KWARGS
                )
                mixed = fixture["mixed_composed_cls"](
                    fixture["mixed_tokenizer"], tools=mixed_request.tools, **KWARGS
                )
                native_result = native.parse(
                    fixture["implicit_text"],
                    native_request,
                    enable_auto_tools=True,
                    model_output_token_ids=fixture["implicit_ids"],
                )
                mixed_result = mixed.parse(
                    fixture["implicit_carrier"],
                    mixed_request,
                    enable_auto_tools=True,
                    model_output_token_ids=fixture["implicit_ids"],
                )
                native_normalized = _normalize_composed(*native_result, fixture)
                mixed_normalized = _normalize_composed(
                    *mixed_result, fixture, mixed=True
                )
                self.assertEqual(native_normalized[0], REASONING)
                self.assertEqual(
                    native_normalized[1],
                    _nonstream_content(fixture["parser_name"], before=False),
                )
                self.assertEqual(len(native_normalized[2]), 1)
                self.assertEqual(native_normalized[2][0][1], "get_weather")
                self.assertEqual(
                    json.loads(native_normalized[2][0][2]), EXPECTED_ARGS
                )

                native_deltas = self._run_composed_stream(fixture, mixed=False)
                mixed_deltas = self._run_composed_stream(fixture, mixed=True)
                native_stream = _normalize_deltas(native_deltas, fixture)
                mixed_stream = _normalize_deltas(
                    mixed_deltas, fixture, mixed=True
                )
                content, reasoning, names, arguments = _stream_parts(native_stream)
                self.assertEqual(reasoning, REASONING)
                self.assertEqual(
                    content, _raw_content(fixture["parser_name"], before=False)
                )
                self.assertEqual(names, "get_weather")
                self.assertEqual(set(arguments), {0})
                self.assertEqual(json.loads(arguments[0]), EXPECTED_ARGS)
                self._assert_no_marker_leakage(
                    fixture,
                    native_normalized,
                    mixed_normalized,
                    native_stream,
                    mixed_stream,
                )
                self.assertEqual(native_normalized, mixed_normalized)
                self.assertEqual(native_stream, mixed_stream)


if __name__ == "__main__":
    unittest.main()
