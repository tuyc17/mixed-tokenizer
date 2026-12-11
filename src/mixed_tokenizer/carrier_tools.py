"""Trusted tool-schema preparation and restoration of native-parser JSON spans.

Only tool/function names and user-defined parameter keys are carrier-protected.
The cloud receives the minimal parser metadata, never descriptions, examples,
plaintext argument values, or a permutation/inverse table.
"""

from __future__ import annotations

import codecs
import json
import re

from .transport import CARRIER_BASE, carrier_to_bytes

_CARRIER_RUN = re.compile(r"[\uE000-\uE0FF]+")


def _carrier_text(text: str, permutation) -> str:
    from .transport import bytes_to_carrier

    return bytes_to_carrier(permutation.apply(text.encode("utf-8")))


def _parameter_schema(value, permutation):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "properties":
                if not isinstance(item, dict):
                    raise ValueError("tool properties must be an object")
                result[key] = {
                    _carrier_text(str(name), permutation): _parameter_schema(
                        child, permutation
                    )
                    for name, child in item.items()
                }
            elif key == "required":
                if not isinstance(item, list):
                    raise ValueError("tool required must be a list")
                result[key] = [
                    _carrier_text(str(name), permutation) for name in item
                ]
            elif key in {"items", "additionalProperties"}:
                result[key] = (
                    item
                    if key == "additionalProperties" and isinstance(item, bool)
                    else _parameter_schema(item, permutation)
                )
            elif key == "type":
                # JSON Schema type names are public parser keywords.
                result[key] = item
            elif key == "nullable":
                result[key] = item
            # Descriptions, defaults, enum values, examples and $ref names are
            # not needed by the native tool parser and are deliberately omitted.
        return result
    return None


def prepare_parser_tools(tools, permutation):
    """Return same-type function-tool objects with opaque parser metadata."""
    if tools is None:
        return None
    prepared = []
    for tool in tools:
        if not hasattr(tool, "function") or not hasattr(tool, "model_copy"):
            raise ValueError("mixed parser tools require function-tool objects")
        clone = tool.model_copy(deep=True)
        clone.function.name = _carrier_text(clone.function.name, permutation)
        clone.function.parameters = _parameter_schema(
            clone.function.parameters or {}, permutation
        )
        if hasattr(clone.function, "description"):
            clone.function.description = None
        prepared.append(clone)
    return prepared


def restore_carrier_spans(text: str | None, permutation) -> str | None:
    """Restore PUA carrier runs while retaining native JSON punctuation.

    ParserEngine argument converters intentionally add native JSON punctuation
    around carrier names/values. Each carrier run is an independent complete
    span in a finalized value; incremental callers use CarrierSpanDecoder.
    """
    if text is None:
        return None
    output = []
    position = 0
    for match in _CARRIER_RUN.finditer(text):
        output.append(text[position : match.start()])
        raw = permutation.restore(carrier_to_bytes(match.group()))
        output.append(raw.decode("utf-8"))
        position = match.end()
    output.append(text[position:])
    return "".join(output)


class CarrierSpanDecoder:
    """Incremental decoder for alternating native JSON and carrier spans."""

    def __init__(self, permutation):
        self._permutation = permutation
        self._decoder = None
        self._finished = False

    def _finish_carrier(self) -> str:
        if self._decoder is None:
            return ""
        result = self._decoder.decode(b"", final=True)
        self._decoder = None
        return result

    def feed(self, text: str, *, final: bool = False) -> str:
        if self._finished:
            raise ValueError("carrier-span stream has finished")
        output = []
        for char in text:
            value = ord(char) - CARRIER_BASE
            if 0 <= value < 256:
                if self._decoder is None:
                    self._decoder = codecs.getincrementaldecoder("utf-8")("strict")
                raw = self._permutation.restore(bytes([value]))
                output.append(self._decoder.decode(raw, final=False))
            else:
                output.append(self._finish_carrier())
                output.append(char)
        if final:
            output.append(self._finish_carrier())
            self._finished = True
        return "".join(output)

    def finish(self) -> str:
        return self.feed("", final=True)


def restored_arguments_json(text: str | None, permutation):
    """Validate restored tool arguments as JSON without accepting partial data."""
    restored = restore_carrier_spans(text, permutation)
    return None if restored is None else json.loads(restored)
