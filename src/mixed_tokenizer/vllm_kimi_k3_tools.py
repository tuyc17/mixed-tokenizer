"""Bound-carrier Kimi-K3 tool parser.

The native parser owns response/tool channel extraction and streaming state.
This adapter only supplies validated carrier literals and converts typed XTML
arguments into hybrid JSON whose carrier spans are restored at the trusted
output boundary.  It is deliberately not registered here.
"""

from __future__ import annotations

import json

import regex as re
from vllm.entrypoints.generate.base.protocol import FunctionCall, ToolCall
from vllm.tool_parsers.kimi_k3_tool_parser import KimiK3ToolParser

from .legacy_bindings import LegacyLiteralBinder, validate_legacy_parser_bindings
from .transport import bytes_to_carrier

__all__ = ["MixedKimiK3ToolParser"]

# Fixed ASCII syntax whose carrier spelling is audited as one exact sequence.
# It covers JSON structure, numbers/literals (including Python's NaN/Infinity),
# string escapes, and every control character requiring JSON string escaping.
JSON_ALPHABET = (
    '"\\'
    + "".join(chr(value) for value in range(32))
    + "{}[],:0123456789-+.eEtruefalsnbfnrtuabcdefABCDEFNaNInfinity"
)
XML_WHITESPACE = " \t\n\r\v\f"


class MixedKimiK3ToolParser(KimiK3ToolParser):
    """Reuse native Kimi-K3 tool logic over validated carrier spellings."""

    def __init__(self, tokenizer, tools=None) -> None:
        try:
            self._legacy_binder = LegacyLiteralBinder(tokenizer, "kimi_k3")
            validate_legacy_parser_bindings(
                tokenizer.mixed, tokenizer.legacy_parser_bindings
            )
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError(
                "kimi_k3: malformed legacy tool token-sequence bindings"
            ) from exc
        super().__init__(tokenizer, tools)

    def _carrier(self, role: str) -> str:
        try:
            return self._legacy_binder.carrier(role)
        except KeyError:
            raise ValueError(f"kimi_k3: tool binding missing role {role}") from None

    def _setup_patterns(self) -> None:
        binder = self._legacy_binder
        mixed = self.model_tokenizer.mixed
        open_ids = binder.ids("think_open")
        if len(open_ids) != 3:
            raise ValueError("kimi_k3 tools require the three-ID think-open binding")
        self._sep = bytes_to_carrier(mixed.token_bytes(open_ids[-1]))

        self.tools_open = self._carrier("tools_open")
        self.tools_close = self._carrier("tools_close")
        self.response_open = self._carrier("response_open")
        self.response_close = self._carrier("response_close")
        self.message_close = self._carrier("message_close")
        self.call_open = self._carrier("call_open")
        self.call_close = self._carrier("call_close")
        self.argument_open = self._carrier("argument_open")
        self.argument_close = self._carrier("argument_close")

        self._attribute_tool = self._carrier("attribute_tool")
        self._attribute_key = self._carrier("attribute_key")
        self._attribute_type = self._carrier("attribute_type")
        self._attribute_assignment = self._carrier("attribute_assignment")
        self._attribute_quote_entity = self._carrier("attribute_quote_entity")
        self._attribute_amp_entity = self._carrier("attribute_amp_entity")
        self._type_string = self._carrier("type_string")
        self._xml_whitespace = self._carrier("xml_whitespace")
        json_carrier = self._carrier("json_alphabet")
        if len(json_carrier) != len(JSON_ALPHABET):
            raise ValueError("kimi_k3: JSON alphabet carrier length mismatch")
        self._json_translation = {
            ord(carrier): native
            for native, carrier in zip(JSON_ALPHABET, json_carrier, strict=True)
        }
        # JSON's optional space lives in the separately audited XML whitespace
        # role; controls 0..31 above deliberately exclude ASCII space (32).
        self._json_translation.update(
            {
                ord(carrier): native
                for native, carrier in zip(
                    XML_WHITESPACE, self._xml_whitespace, strict=True
                )
            }
        )

        for role in (
            "tools_open",
            "tools_close",
            "response_open",
            "response_close",
            "message_close",
        ):
            value = getattr(self, role)
            setattr(self, f"_{role}_re", re.compile(re.escape(value)))

        escaped_sep = re.escape(self._sep)
        until_sep = r"(?:(?!" + escaped_sep + r").)*?"
        whitespace = "[" + re.escape(self._xml_whitespace) + "]+"
        self._call_re = re.compile(
            re.escape(self.call_open)
            + whitespace
            + r"(?P<attrs>"
            + until_sep
            + r")"
            + escaped_sep
            + r"(?P<body>.*?)"
            + re.escape(self.call_close),
            re.DOTALL,
        )
        self._arg_re = re.compile(
            re.escape(self.argument_open)
            + whitespace
            + r"(?P<attrs>"
            + until_sep
            + r")"
            + escaped_sep
            + r"(?P<val>.*?)"
            + re.escape(self.argument_close),
            re.DOTALL,
        )

        # Parse arbitrary attribute names without treating text inside a quoted
        # value as another attribute. Only tool/key/type affect native output.
        quote = self._attribute_assignment[1:]
        equals = self._attribute_assignment[:1]
        excluded = re.escape(self._xml_whitespace + equals + quote)
        self._attr_re = re.compile(
            r"(?P<k>[^"
            + excluded
            + r"]+)"
            + re.escape(self._attribute_assignment)
            + r"(?P<v>[^"
            + re.escape(quote)
            + r"]*)"
        )
        self._response_re = re.compile(
            re.escape(self.response_open)
            + r"(?P<c>.*?)"
            + re.escape(self.response_close),
            re.DOTALL,
        )

    def _unescape_attribute(self, value: str) -> str:
        quote = self._attribute_assignment[1:]
        amp = self._attribute_amp_entity[:1]
        return value.replace(self._attribute_quote_entity, quote).replace(
            self._attribute_amp_entity, amp
        )

    def _attrs(self, s: str) -> dict[str, str]:
        return {
            match["k"]: self._unescape_attribute(match["v"])
            for match in self._attr_re.finditer(s)
        }

    def _translate_json_syntax(self, value: str) -> str:
        return value.translate(self._json_translation)

    def _decode_call(self, call_attrs: str, call_body: str) -> ToolCall | None:
        attrs = self._attrs(call_attrs)
        tool_name = attrs.get(self._attribute_tool, "")
        arguments = {}
        for match in self._arg_re.finditer(call_body):
            arg_attrs = self._attrs(match["attrs"])
            key = self._translate_json_syntax(
                arg_attrs.get(self._attribute_key, "")
            )
            arg_type = arg_attrs.get(self._attribute_type, self._type_string)
            value = self._translate_json_syntax(match["val"])
            if arg_type == self._type_string:
                arguments[key] = value
            else:
                try:
                    arguments[key] = json.loads(value)
                except json.JSONDecodeError:
                    # Match native finalization: a malformed or partial typed
                    # value is preserved as a string rather than dropped.
                    arguments[key] = value

        return ToolCall(
            type="function",
            function=FunctionCall(
                name=tool_name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )
