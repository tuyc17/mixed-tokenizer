"""Carrier-aware MiniMax-M3 tool parsing through the native ParserEngine."""

from vllm.parser.engine.adapters import ParserEngineToolAdapter
from vllm.parser.minimax_m3 import (
    MinimaxM3ArgSyntax,
    MinimaxM3Parser,
    _minimax_m3_arg_converter,
)
from vllm.tool_parsers.utils import coerce_to_schema_type, find_tool_properties

from .vllm_reasoning import MixedParserEngineCarrier


def _argument_syntax(binding) -> MinimaxM3ArgSyntax:
    carriers = binding["syntax_carriers"]
    required = {
        "minimax_namespace",
        "minimax_element_start",
        "minimax_element_end_start",
        "minimax_mixed_text_field",
        "functions_prefix",
        "attr_true",
        "attr_false",
        "attr_null",
        "json_62",
        "json_9",
        "json_10",
        "json_13",
        "json_32",
    }
    if not required.issubset(carriers):
        raise ValueError("minimax_m3: missing argument syntax carriers")

    whitespace = "".join(carriers[f"json_{ord(char)}"] for char in "\t\n\r ")
    translations = {
        ord(carrier): chr(int(role[5:]))
        for role, carrier in carriers.items()
        if role.startswith("json_")
        and role[5:].isdigit()
        and len(carrier) == 1
    }
    # These trusted spans supply scalar syntax absent from the single-char set.
    translations[ord(carriers["functions_prefix"][-1])] = "."
    literal_aliases = {
        carriers["attr_true"]: "true",
        carriers["attr_false"]: "false",
        carriers["attr_null"]: "null",
    }

    def convert_scalar(value: str, schema_type: str | list[str]):
        stripped = value.strip(whitespace)
        translated = literal_aliases.get(stripped, value.translate(translations))
        converted = coerce_to_schema_type(translated, schema_type)
        return value if isinstance(converted, str) else converted

    return MinimaxM3ArgSyntax(
        namespace=carriers["minimax_namespace"],
        element_start=carriers["minimax_element_start"],
        element_end_start=carriers["minimax_element_end_start"],
        tag_end=carriers["json_62"],
        mixed_text_field=carriers["minimax_mixed_text_field"],
        whitespace=whitespace,
        scalar_converter=convert_scalar,
    )


class MixedMinimaxM3Parser(MixedParserEngineCarrier, MinimaxM3Parser):
    """Parse carrier tool calls with schemas prepared by ``prepare_parser_tools``."""

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        binding = getattr(tokenizer, "parser_terminal_bindings", {}).get(
            "configs", {}
        ).get("minimax_m3")
        if binding is None:
            raise ValueError("mixed_minimax_m3 requires parser terminal bindings")
        self._mixed_arg_syntax = _argument_syntax(binding)
        super().__init__(tokenizer, tools, **kwargs)

    def _convert_args(self, raw_args: str, partial: bool) -> str:
        func_name = next(
            (slot.name for slot in self._tool_slots if slot.args == raw_args), ""
        )
        properties = find_tool_properties(
            self._tools, func_name.strip(self._mixed_arg_syntax.whitespace)
        )
        return _minimax_m3_arg_converter(
            raw_args,
            partial,
            properties,
            syntax=self._mixed_arg_syntax,
        )


class MixedMinimaxM3ToolAdapter(ParserEngineToolAdapter):
    _parser_engine_cls = MixedMinimaxM3Parser
    supports_required_and_named = False
    structural_tag_model = "minimax_m3"
