"""Carrier-space equivalents of native ParserEngine literal converters."""

from __future__ import annotations

import json

import regex as re


def _json_char(syntax: dict[str, str], codepoint: int) -> str:
    return syntax[f"json_{codepoint}"]


def _whitespace(syntax: dict[str, str]) -> str:
    return "".join(_json_char(syntax, code) for code in (32, 9, 10, 13))


def dumps_carrier_string(value: str, syntax: dict[str, str]) -> str:
    """JSON-quote carrier text with native escapes and no decoded values."""
    escapes = {
        _json_char(syntax, 34): '\\"',
        _json_char(syntax, 92): "\\\\",
        _json_char(syntax, 8): "\\b",
        _json_char(syntax, 9): "\\t",
        _json_char(syntax, 10): "\\n",
        _json_char(syntax, 12): "\\f",
        _json_char(syntax, 13): "\\r",
    }
    controls = {
        _json_char(syntax, codepoint): f"\\u{codepoint:04x}"
        for codepoint in range(32)
    }
    pieces = ['"']
    for char in value:
        if char in escapes:
            pieces.append(escapes[char])
        elif char in controls:
            pieces.append(controls[char])
        elif 0xE000 <= ord(char) <= 0xE0FF:
            pieces.append(char)
        elif char in {'"', "\\"} or ord(char) < 32:
            # These can only be the native escapes previously introduced by
            # this serializer and then decoded by json.loads during coercion.
            pieces.append(json.dumps(char, ensure_ascii=False)[1:-1])
        else:
            raise ValueError("native plaintext reached a carrier JSON serializer")
    pieces.append('"')
    return "".join(pieces)


def dumps_carrier_object(params: dict[str, str], syntax) -> str:
    return "{" + ", ".join(
        dumps_carrier_string(key, syntax) + ": " + dumps_carrier_string(value, syntax)
        for key, value in params.items()
    ) + "}"


def _literal_regex(literal: str) -> str:
    return re.escape(literal)


def make_qwen_arg_converter(terminals, syntax):
    start = _literal_regex(terminals["PARAM_START"])
    end = _literal_regex(terminals["PARAM_END"])
    angle = _literal_regex(terminals["CLOSE_ANGLE"])
    name = rf"((?:(?!{angle}).)*)"
    head = start + name + angle
    complete = re.compile(rf"{head}(.*?)(?:{end}|(?={start}))", re.DOTALL)
    partial_re = re.compile(rf"{head}(.*)$", re.DOTALL)
    newline = _json_char(syntax, 10)

    def trim(value: str) -> str:
        if value.startswith(newline):
            value = value[len(newline) :]
        if value.endswith(newline):
            value = value[: -len(newline)]
        return value

    def convert(raw_args: str, partial: bool) -> str:
        params = {
            match.group(1): trim(match.group(2))
            for match in complete.finditer(raw_args)
        }
        if partial:
            match = partial_re.search(complete.sub("", raw_args))
            if match and match.group(1):
                params[match.group(1)] = trim(match.group(2))
        return dumps_carrier_object(params, syntax)

    return convert


def make_glm_arg_converter(terminals, syntax):
    key_start = _literal_regex(terminals["ARG_KEY_START"])
    key_end = _literal_regex(terminals["ARG_KEY_END"])
    value_start = _literal_regex(terminals["ARG_VALUE_START"])
    value_end = _literal_regex(terminals["ARG_VALUE_END"])
    whitespace = _whitespace(syntax)
    ws = "[" + re.escape(whitespace) + "]*"
    complete = re.compile(
        rf"{key_start}(?P<key>.*?){key_end}{ws}"
        rf"{value_start}(?P<value>.*?){value_end}",
        re.DOTALL,
    )
    partial_re = re.compile(
        rf"{key_start}(?P<key>.*?){key_end}{ws}"
        rf"{value_start}(?P<value>.*)$",
        re.DOTALL,
    )

    def convert(raw_args: str, partial: bool) -> str:
        params = {
            match.group("key").strip(whitespace): match.group("value")
            for match in complete.finditer(raw_args)
        }
        if partial:
            match = partial_re.search(complete.sub("", raw_args))
            if match:
                key = match.group("key").strip(whitespace)
                if key:
                    params[key] = match.group("value")
        return dumps_carrier_object(params, syntax)

    return convert


def _json_probe(value: str, syntax: dict[str, str]) -> str:
    """Map only public JSON syntax for validation; retain no decoded values."""
    mapping = {
        carrier: chr(int(role.removeprefix("json_")))
        for role, carrier in syntax.items()
        if role.startswith("json_") and len(carrier) == 1
    }
    output = []
    in_string = False
    escaped = False
    for char in value:
        translated = mapping.get(char)
        if translated is None:
            # Unknown carrier characters are legal only inside JSON strings.
            output.append("x" if in_string else "?")
            continue
        output.append(translated)
        if in_string:
            if escaped:
                escaped = False
            elif translated == "\\":
                escaped = True
            elif translated == '"':
                in_string = False
        elif translated == '"':
            in_string = True
    return "".join(output)


def _valid_json(value: str, syntax: dict[str, str]) -> bool:
    try:
        json.loads(_json_probe(value, syntax))
    except (json.JSONDecodeError, ValueError):
        return False
    return True


def make_deepseek_arg_converter(terminals, syntax):
    start = _literal_regex(terminals["PARAM_START"])
    close = _literal_regex(terminals["PARAM_CLOSE"])
    ws_chars = _whitespace(syntax)
    ws = "[" + re.escape(ws_chars) + "]*"
    ws_required = "[" + re.escape(ws_chars) + "]+"
    quote = _literal_regex(_json_char(syntax, 34))
    equals = _literal_regex(_json_char(syntax, 61))
    angle = _literal_regex(_json_char(syntax, 62))
    name = _literal_regex(syntax["attr_name"])
    string = _literal_regex(syntax["attr_string"])
    head = (
        rf"{start}{ws_required}{name}{equals}{quote}((?:(?!{quote}).)*){quote}"
        rf"(?:{ws_required}{string}{equals}{quote}((?:(?!{quote}).)*){quote})?"
        rf"{ws}{angle}"
    )
    complete = re.compile(rf"{head}(.*?)(?:{close}|(?={start}{ws_required}{name}))", re.DOTALL)
    partial_re = re.compile(rf"{head}(.*)$", re.DOTALL)
    true = syntax["attr_true"]

    def convert(raw_args: str, partial: bool) -> str:
        values = []
        last_end = 0
        matches = list(complete.finditer(raw_args))
        if partial:
            last_end = matches[-1].end() if matches else 0
            trailing = partial_re.search(raw_args, last_end)
            if trailing:
                matches.append(trailing)
        for index, match in enumerate(matches):
            key, is_string, value = match.group(1), match.group(2), match.group(3)
            is_trailing_partial = partial and index == len(matches) - 1 and trailing
            if is_string == true:
                encoded = dumps_carrier_string(value, syntax)
            elif _valid_json(value, syntax):
                # Preserve carrier raw JSON; trusted span restoration makes it
                # native JSON without exposing any values to this process.
                encoded = value
            elif is_trailing_partial:
                continue
            else:
                encoded = dumps_carrier_string(value, syntax)
            values.append(dumps_carrier_string(key, syntax) + ": " + encoded)
        return "{" + ", ".join(values) + "}"

    return convert


def fix_carrier_arg_types(args_json: str, tools, func_name: str, syntax) -> str:
    """Apply native schema coercion decisions without decoding carrier values."""
    from vllm.tool_parsers.utils import (
        coerce_to_schema_type,
        extract_types_from_schema,
        find_tool_properties,
    )

    if not tools or not func_name:
        return args_json
    try:
        args = json.loads(args_json)
    except (json.JSONDecodeError, ValueError):
        # DeepSeek already emits typed raw carrier JSON; native json.loads
        # cannot parse those carrier numbers, so its converter owns typing.
        return args_json
    if not isinstance(args, dict):
        return args_json
    properties = find_tool_properties(tools, func_name)
    if not properties:
        return args_json
    digits = frozenset(_json_char(syntax, code) for code in range(48, 58))
    whitespace = _whitespace(syntax)
    plus = _json_char(syntax, 43)
    minus = _json_char(syntax, 45)
    zero = _json_char(syntax, 48)

    def canonical_integer(value: str):
        raw = value.strip(whitespace)
        if raw.startswith(plus):
            raw = raw[len(plus) :]
        negative = raw.startswith(minus)
        if negative:
            raw = raw[len(minus) :]
        if not raw or any(char not in digits for char in raw):
            return None
        raw = raw.lstrip(zero) or zero
        if raw == zero:
            negative = False
        return (minus if negative else "") + raw

    changed = False
    output = []
    for key, value in args.items():
        schema = properties.get(key, {})
        types = extract_types_from_schema(schema)
        encoded_key = dumps_carrier_string(key, syntax)
        if not isinstance(value, str) or not value:
            encoded = dumps_carrier_string(value, syntax) if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        else:
            probe = _json_probe(value, syntax)
            coerced = coerce_to_schema_type(probe, types)
            if isinstance(coerced, str):
                encoded = dumps_carrier_string(value, syntax)
            else:
                changed = True
                if coerced is None:
                    encoded = syntax["attr_null"]
                elif isinstance(coerced, bool):
                    encoded = syntax["attr_true"] if coerced else syntax["attr_false"]
                elif isinstance(coerced, int):
                    encoded = canonical_integer(value)
                    if encoded is None:
                        if not _valid_json(value, syntax):
                            raise ValueError("invalid carrier integer")
                        encoded = value
                elif isinstance(coerced, (float, dict, list)):
                    if not _valid_json(value, syntax):
                        raise ValueError("invalid carrier JSON value")
                    encoded = value
                else:
                    raise ValueError("unsupported carrier schema coercion")
        output.append(encoded_key + ": " + encoded)
    return "{" + ", ".join(output) + "}" if changed else args_json


def kimi_tool_id_and_name(header: str | None, syntax):
    if header is None:
        return None, None
    whitespace = _whitespace(syntax)
    tool_id = header.strip(whitespace)
    colon = _json_char(syntax, 58)
    if colon not in tool_id:
        return None, None
    name, number = tool_id.split(colon, 1)
    digits = frozenset(_json_char(syntax, code) for code in range(48, 58))
    if not number or any(char not in digits for char in number):
        return None, None
    tool_id = tool_id.strip(whitespace)
    prefix = syntax["functions_prefix"]
    if name.startswith(prefix):
        name = name[len(prefix) :]
    return tool_id, name
