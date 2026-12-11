import json
import unittest

from mixed_tokenizer.carrier_parsers import (
    dumps_carrier_object,
    fix_carrier_arg_types,
    make_deepseek_arg_converter,
    make_qwen_arg_converter,
)
from mixed_tokenizer.carrier_tools import (
    CarrierSpanDecoder,
    prepare_parser_tools,
    restore_carrier_spans,
    restored_arguments_json,
)
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.parser_bindings import _SYNTAX_LITERALS
from mixed_tokenizer.transport import bytes_to_carrier
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest


class CarrierToolTests(unittest.TestCase):
    def setUp(self):
        self.permutation = BytePermutation(bytes(value ^ 0x80 for value in range(256)))

    def carrier(self, text):
        return bytes_to_carrier(self.permutation.apply(text.encode("utf-8")))

    def test_schema_is_minimal_opaque_and_nonmutating(self):
        request = ChatCompletionRequest(
            messages=[],            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "secret tool description",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {
                                    "type": "string",
                                    "description": "secret property description",
                                },
                                "count": {"type": "integer"},
                            },
                            "required": ["city"],
                            "additionalProperties": False,
                        },
                    },
                }
            ]
        )
        original = request.tools[0].model_copy(deep=True)
        prepared = prepare_parser_tools(request.tools, self.permutation)
        self.assertEqual(request.tools[0].function.name, "get_weather")
        self.assertEqual(request.tools[0].function.parameters, original.function.parameters)
        self.assertEqual(prepared[0].function.name, self.carrier("get_weather"))
        self.assertIsNone(prepared[0].function.description)
        parameters = prepared[0].function.parameters
        self.assertEqual(set(parameters["properties"]), {self.carrier("city"), self.carrier("count")})
        self.assertEqual(parameters["required"], [self.carrier("city")])
        self.assertIs(parameters["additionalProperties"], False)
        self.assertNotIn("description", parameters["properties"][self.carrier("city")])

    def test_native_json_punctuation_and_carrier_spans_restore(self):
        hybrid = (
            "{" + json.dumps(self.carrier("city"), ensure_ascii=False)
            + ": " + json.dumps(self.carrier("Zürich"), ensure_ascii=False)
            + ", " + json.dumps(self.carrier("count"), ensure_ascii=False) + ": " + self.carrier("3") + "}"
        )
        self.assertEqual(
            restore_carrier_spans(hybrid, self.permutation),
            '{"city": "Zürich", "count": 3}',
        )
        self.assertEqual(
            restored_arguments_json(hybrid, self.permutation),
            {"city": "Zürich", "count": 3},
        )
        for chunk_size in (1, 2, 3, 7, len(hybrid)):
            with self.subTest(chunk_size=chunk_size):
                decoder = CarrierSpanDecoder(self.permutation)
                output = []
                for offset in range(0, len(hybrid), chunk_size):
                    output.append(decoder.feed(hybrid[offset : offset + chunk_size]))
                output.append(decoder.finish())
                self.assertEqual("".join(output), '{"city": "Zürich", "count": 3}')
                with self.assertRaisesRegex(ValueError, "finished"):
                    decoder.feed("")

    def test_carrier_json_escapes_and_schema_scalars(self):
        syntax = {
            role: self.carrier(literal) for role, literal in _SYNTAX_LITERALS.items()
        }
        special = 'line\n"quoted"\\slash\x01'
        qwen = make_qwen_arg_converter(
            {
                "PARAM_START": self.carrier("<parameter="),
                "PARAM_END": self.carrier("</parameter>"),
                "CLOSE_ANGLE": self.carrier(">"),
            },
            syntax,
        )
        raw_qwen = (
            self.carrier("<parameter=city>") + self.carrier(special)
            + self.carrier("</parameter>")
        )
        self.assertEqual(
            json.loads(restore_carrier_spans(qwen(raw_qwen, False), self.permutation)),
            {"city": special},
        )
        deepseek = make_deepseek_arg_converter(
            {
                "INVOKE_START": self.carrier("<｜DSML｜invoke"),
                "PARAM_START": self.carrier("<｜DSML｜parameter"),
                "PARAM_CLOSE": self.carrier("</｜DSML｜parameter>"),
            },
            syntax,
        )
        raw_deepseek = (
            self.carrier('<｜DSML｜invoke name="get_weather">')
            + self.carrier('<｜DSML｜parameter name="city" string="true">')
            + self.carrier(special)
            + self.carrier("</｜DSML｜parameter>")
            + self.carrier("</｜DSML｜invoke>")
        )
        self.assertEqual(
            json.loads(
                restore_carrier_spans(deepseek(raw_deepseek, False), self.permutation)
            ),
            {"city": special},
        )
        request = ChatCompletionRequest(
            messages=[],
            tools=[{
                "type": "function",
                "function": {
                    "name": "typed",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "count": {"type": "integer"},
                            "active": {"type": "boolean"},
                            "missing": {"type": "null"},
                        },
                    },
                },
            }],
        )
        tools = prepare_parser_tools(request.tools, self.permutation)
        args = dumps_carrier_object(
            {
                self.carrier("city"): self.carrier(special),
                self.carrier("count"): self.carrier("003"),
                self.carrier("active"): self.carrier("1"),
                self.carrier("missing"): self.carrier("null"),
            },
            syntax,
        )
        fixed = fix_carrier_arg_types(args, tools, self.carrier("typed"), syntax)
        self.assertEqual(
            json.loads(restore_carrier_spans(fixed, self.permutation)),
            {"city": special, "count": 3, "active": True, "missing": None},
        )

    def test_invalid_carrier_utf8_fails_closed(self):
        malformed = bytes_to_carrier(bytes([0x7F]))
        with self.assertRaises(UnicodeDecodeError):
            restore_carrier_spans(malformed, self.permutation)


if __name__ == "__main__":
    unittest.main()
