"""Linear raw-JSON translation for trusted native query plans.

Only the small plan fields are materialized. The two potentially large flat
integer vectors are validated and copied as exact source spans; every emitted
small field is canonicalized independently.
"""

from __future__ import annotations

import json
import re
from array import array

from .codec import canonical_json

_REQUIRED_FIELDS = frozenset(
    {
        "format",
        "vocab_size",
        "sorted_token_ids",
        "trie_subtree_nodes_range",
        "ascii_bytes",
        "intervals",
        "observers",
    }
)
_OPTIONAL_FIELDS = frozenset({"rule_calls", "stack_observers", "utf8_start_bytes"})
_ALLOWED_FIELDS = _REQUIRED_FIELDS | _OPTIONAL_FIELDS
_FLAT_VECTOR_FIELDS = frozenset({"sorted_token_ids", "trie_subtree_nodes_range"})
_EXPECTED_UTF8_STARTS = list(range(128)) + list(range(192, 256))

# Zero has exactly one spelling; in particular, -0 and leading zeroes are not
# canonical JSON integers. Matching directly in the source avoids a large slice.
_FLAT_INT_ARRAY = re.compile(
    r"\[(?:(?:0|-?[1-9][0-9]*)(?:,(?:0|-?[1-9][0-9]*))*)?\]"
)


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON object key")
        result[key] = value
    return result


def _reject_constant(_: str) -> None:
    raise ValueError("nonstandard JSON number")


_STRICT_JSON_DECODER = json.JSONDecoder(
    object_pairs_hook=_unique_object, parse_constant=_reject_constant
)


def decode_json_value(raw: str, start: int) -> tuple[object, int]:
    """Decode one strict JSON value and return its value and exclusive end.

    The caller owns full-consumption and canonical-span policy. In particular,
    trailing content is left unread so runtime importers can retain raw spans.
    """
    if not isinstance(raw, str):
        raise TypeError("JSON input must be a string")
    if type(start) is not int or not 0 <= start <= len(raw):
        raise ValueError("invalid JSON start offset")
    try:
        return _STRICT_JSON_DECODER.raw_decode(raw, start)
    except json.JSONDecodeError as error:
        raise ValueError("invalid JSON value") from error
    except RecursionError as error:
        raise ValueError("JSON value exceeds the nesting limit") from error


def _parse_small(raw: str, *, require_canonical: bool = False) -> object:
    """Strictly parse one small value, optionally proving canonical spelling."""
    value, end = decode_json_value(raw, 0)
    if end != len(raw):
        raise ValueError("invalid JSON compilation-plan field")
    if require_canonical:
        try:
            canonical = canonical_json(value).decode("ascii")
        except (ValueError, RecursionError) as error:
            raise ValueError("invalid JSON compilation-plan field") from error
        if raw != canonical:
            raise ValueError("noncanonical JSON compilation-plan field")
    return value


def _scan_string(raw: str, start: int) -> int:
    """Find a string's end; strict JSON validation follows for small fields."""
    position = start + 1
    while position < len(raw):
        char = raw[position]
        if char == '"':
            return position + 1
        if char == "\\":
            position += 1
            if position >= len(raw):
                break
        position += 1
    raise ValueError("truncated JSON string")


def _scan_small_value(raw: str, start: int) -> int:
    """Locate one value without constructing its nested Python containers."""
    if start >= len(raw):
        raise ValueError("missing compilation-plan field value")
    if raw[start] == '"':
        return _scan_string(raw, start)
    if raw[start] in "[{":
        expected = ["]" if raw[start] == "[" else "}"]
        position = start + 1
        while position < len(raw):
            char = raw[position]
            if char == '"':
                position = _scan_string(raw, position)
                continue
            if char == "[":
                expected.append("]")
            elif char == "{":
                expected.append("}")
            elif char in "]}":
                if char != expected[-1]:
                    raise ValueError("mismatched JSON containers")
                expected.pop()
                if not expected:
                    return position + 1
            position += 1
        raise ValueError("truncated JSON compilation-plan field")

    # A primitive ends at a top-level delimiter. Stopping at whitespace also
    # ensures that the caller rejects whitespace around top-level separators.
    position = start
    while position < len(raw) and raw[position] not in ",} \t\r\n":
        position += 1
    if position == start:
        raise ValueError("missing compilation-plan field value")
    return position


def _parse_plan(
    raw: str, start: int, *, require_canonical: bool
) -> tuple[dict[str, tuple[int, int]], dict[str, object], int]:
    if not isinstance(raw, str):
        raise TypeError("raw compilation plan must be a string")
    if type(start) is not int or not 0 <= start <= len(raw):
        raise ValueError("invalid compilation-plan start offset")
    if not raw.isascii():
        raise ValueError("raw compilation plan must be ASCII")
    if start >= len(raw) or raw[start] != "{":
        raise ValueError("compilation plan must be a JSON object")

    spans: dict[str, tuple[int, int]] = {}
    values: dict[str, object] = {}
    previous_key = None
    position = start + 1
    while True:
        if position >= len(raw) or raw[position] != '"':
            raise ValueError("invalid canonical top-level plan structure")
        key_end = _scan_string(raw, position)
        key_raw = raw[position:key_end]
        key = _parse_small(key_raw)
        if not isinstance(key, str) or key not in _ALLOWED_FIELDS:
            raise ValueError("unexpected fields in byte compilation plan")
        if key_raw != canonical_json(key).decode("ascii"):
            raise ValueError("noncanonical top-level plan key")
        if key in spans:
            raise ValueError("duplicate top-level plan key")
        if require_canonical and previous_key is not None and key <= previous_key:
            raise ValueError("top-level plan keys must be strictly sorted")
        previous_key = key
        position = key_end
        if position >= len(raw) or raw[position] != ":":
            raise ValueError("noncanonical top-level key separator")
        position += 1
        value_start = position

        if key in _FLAT_VECTOR_FIELDS:
            match = _FLAT_INT_ARRAY.match(raw, position)
            if match is None:
                raise ValueError(f"invalid canonical flat integer array: {key}")
            position = match.end()
        else:
            value, position = decode_json_value(raw, value_start)
            if require_canonical:
                try:
                    canonical = canonical_json(value).decode("ascii")
                except (ValueError, RecursionError) as error:
                    raise ValueError("invalid JSON compilation-plan field") from error
                if raw[value_start:position] != canonical:
                    raise ValueError("noncanonical JSON compilation-plan field")
            values[key] = value
        spans[key] = (value_start, position)

        if position >= len(raw):
            raise ValueError("truncated compilation plan")
        delimiter = raw[position]
        position += 1
        if delimiter == "}":
            break
        if delimiter != ",":
            raise ValueError("noncanonical top-level value separator")

    if not _REQUIRED_FIELDS <= spans.keys():
        raise ValueError("missing required byte compilation-plan fields")
    return spans, values, position


def _placeholder_view(
    spans: dict[str, tuple[int, int]], values: dict[str, object]
) -> dict:
    return {
        key: [] if key in _FLAT_VECTOR_FIELDS else values[key] for key in spans
    }


def canonical_plan_view_at(raw: str, start: int) -> tuple[dict, int]:
    """Parse a canonical plan at an offset and return its small-value view.

    Large flat vectors are syntax-checked but represented by empty placeholders;
    native compilation remains responsible for validating their actual content.
    The returned offset is immediately after the plan's closing brace.
    """
    if not isinstance(raw, str):
        raise ValueError("raw compilation plan must be a string")
    spans, values, end = _parse_plan(raw, start, require_canonical=True)
    return _placeholder_view(spans, values), end


def canonical_plan_view(raw: str) -> dict:
    """Return the small-value view of one fully consumed canonical plan."""
    view, end = canonical_plan_view_at(raw, 0)
    if end != len(raw):
        raise ValueError("trailing content after compilation plan")
    return view


def translate_compilation_plan_raw(raw: str, permutation) -> str:
    """Translate native raw plan JSON without materializing its large vectors.

    Native struct/key order and noncanonical small spans are accepted and
    canonicalized. Both large vector spans are copied exactly after validation.
    """
    spans, values, end = _parse_plan(raw, 0, require_canonical=False)
    if end != len(raw):
        raise ValueError("trailing content after compilation plan")

    table = permutation.table
    values["ascii_bytes"] = [table[value] for value in values["ascii_bytes"]]
    if "utf8_start_bytes" in values:
        starts = values["utf8_start_bytes"]
        if starts != _EXPECTED_UTF8_STARTS:
            raise ValueError("original character-start predicate differs from native UTF-8")
        values["utf8_start_bytes"] = [table[value] for value in starts]
    for observer in values["observers"]:
        for node in observer["nodes"]:
            for edge in node["edges"]:
                edge[0] = table[edge[0]]

    members = []
    for key in sorted(spans):
        start, end = spans[key]
        if key in _FLAT_VECTOR_FIELDS:
            value_raw = raw[start:end]
        else:
            value_raw = canonical_json(values[key]).decode("ascii")
        members.extend((canonical_json(key).decode("ascii"), ":", value_raw, ","))
    members[-1] = "}"
    return "{" + "".join(members)


class _CompactIntArray(list):
    """A list-compatible int32 vector without a Python object per element."""

    __slots__ = ("_values",)

    def __init__(self, values):
        super().__init__()
        self._values = values

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return list(self._values[index])
        return self._values[index]

    def __eq__(self, other):
        if isinstance(other, _CompactIntArray):
            return self._values == other._values
        if not isinstance(other, list):
            return NotImplemented
        return len(self) == len(other) and all(
            left == right for left, right in zip(self, other)
        )

    def __ne__(self, other):
        result = self.__eq__(other)
        return NotImplemented if result is NotImplemented else not result


class _CompactEdges(list):
    """Three int32 columns presenting the legacy sequence of three-int rows."""

    __slots__ = ("_columns",)

    def __init__(self, columns):
        super().__init__()
        self._columns = columns

    def __len__(self):
        return len(self._columns[0])

    def component(self, row_index: int, column_index: int) -> int:
        """Read one edge component without allocating a Python row list."""
        return self._columns[column_index][row_index]

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[row] for row in range(*index.indices(len(self)))]
        return [column[index] for column in self._columns]

    def __iter__(self):
        for row in range(len(self)):
            yield self[row]

    def __eq__(self, other):
        if isinstance(other, _CompactEdges):
            return self._columns == other._columns
        if not isinstance(other, list) or len(self) != len(other):
            return NotImplemented if not isinstance(other, list) else False
        for index, row in enumerate(other):
            if not isinstance(row, (list, tuple)) or len(row) != 3:
                return False
            if any(row[column] != self.component(index, column) for column in range(3)):
                return False
        return True

    def __ne__(self, other):
        result = self.__eq__(other)
        return NotImplemented if result is NotImplemented else not result


_JSON_INT = r"(?:0|-?[1-9][0-9]*)"
_JSON_INT_TOKEN = re.compile(_JSON_INT)
_EDGE_ROWS = re.compile(
    r"\[(?:(?:\["
    + _JSON_INT
    + ","
    + _JSON_INT
    + ","
    + _JSON_INT
    + r"\])(?:,(?:\["
    + _JSON_INT
    + ","
    + _JSON_INT
    + ","
    + _JSON_INT
    + r"\]))*)?\]"
)


def _canonical_value_at(raw: str, start: int) -> tuple[object, int]:
    value, end = decode_json_value(raw, start)
    try:
        canonical = canonical_json(value).decode("ascii")
    except (ValueError, RecursionError) as error:
        raise ValueError("invalid canonical grammar value") from error
    if raw[start:end] != canonical:
        raise ValueError("noncanonical grammar value")
    return value, end


def _parse_compact_int_array_at(raw: str, start: int) -> tuple[_CompactIntArray, int]:
    match = _FLAT_INT_ARRAY.match(raw, start)
    if match is None:
        raise ValueError("invalid canonical compact integer array")
    end = match.end()
    values = array("i")
    try:
        for token in _JSON_INT_TOKEN.finditer(raw, start + 1, end - 1):
            values.append(int(token.group()))
    except OverflowError as error:
        raise ValueError("compact integer is outside int32") from error
    return _CompactIntArray(values), end


def _parse_compact_edges_at(raw: str, start: int) -> tuple[_CompactEdges, int]:
    match = _EDGE_ROWS.match(raw, start)
    if match is None:
        raise ValueError("invalid canonical FSM edge rows")
    end = match.end()
    columns = (array("i"), array("i"), array("i"))
    try:
        for index, token in enumerate(
            _JSON_INT_TOKEN.finditer(raw, start + 1, end - 1)
        ):
            columns[index % 3].append(int(token.group()))
    except OverflowError as error:
        raise ValueError("compact edge component is outside int32") from error
    return _CompactEdges(columns), end


def _expect(raw: str, position: int, expected: str) -> int:
    if position >= len(raw) or raw[position] != expected:
        raise ValueError(f"expected {expected!r} in canonical grammar")
    return position + 1


def _parse_object_at(raw: str, start: int, parse_value) -> tuple[dict, int]:
    """Parse a canonical object, delegating each value to a schema-aware parser."""
    position = _expect(raw, start, "{")
    result = {}
    previous_key = None
    if position < len(raw) and raw[position] == "}":
        return result, position + 1
    while True:
        key, position = _canonical_value_at(raw, position)
        if not isinstance(key, str):
            raise ValueError("grammar object key must be a string")
        if previous_key is not None and key <= previous_key:
            raise ValueError("grammar object keys must be unique and strictly sorted")
        previous_key = key
        position = _expect(raw, position, ":")
        value, position = parse_value(key, position)
        result[key] = value
        if position >= len(raw):
            raise ValueError("truncated grammar object")
        delimiter = raw[position]
        position += 1
        if delimiter == "}":
            return result, position
        if delimiter != ",":
            raise ValueError("noncanonical grammar object separator")


def _parse_edges_at(raw: str, start: int) -> tuple[dict, int]:
    def parse_value(key: str, position: int):
        if key == "data_":
            return _parse_compact_edges_at(raw, position)
        if key == "indptr_":
            return _parse_compact_int_array_at(raw, position)
        return _canonical_value_at(raw, position)

    return _parse_object_at(raw, start, parse_value)


def _parse_fsm_at(raw: str, start: int) -> tuple[dict, int]:
    def parse_value(key: str, position: int):
        if key == "edge_aux_data":
            return _parse_compact_int_array_at(raw, position)
        if key == "edges":
            return _parse_edges_at(raw, position)
        return _canonical_value_at(raw, position)

    return _parse_object_at(raw, start, parse_value)


def _parse_rule_fsm_inner_at(raw: str, start: int) -> tuple[list, int]:
    position = _expect(raw, start, "[")
    fsm, position = _parse_fsm_at(raw, position)
    result = [fsm]
    for _ in range(4):
        position = _expect(raw, position, ",")
        value, position = _canonical_value_at(raw, position)
        result.append(value)
    position = _expect(raw, position, "]")
    return result, position


def _parse_per_rule_entry_at(raw: str, start: int) -> tuple[list, int]:
    position = _expect(raw, start, "[")
    inner, position = _parse_rule_fsm_inner_at(raw, position)
    result = [inner]
    for _ in range(2):
        position = _expect(raw, position, ",")
        value, position = _canonical_value_at(raw, position)
        result.append(value)
    position = _expect(raw, position, "]")
    return result, position


def _parse_per_rule_fsms_at(raw: str, start: int) -> tuple[list, int]:
    position = _expect(raw, start, "[")
    result = []
    if position < len(raw) and raw[position] == "]":
        return result, position + 1
    while True:
        entry, position = _parse_per_rule_entry_at(raw, position)
        result.append(entry)
        if position >= len(raw):
            raise ValueError("truncated per-rule FSM array")
        delimiter = raw[position]
        position += 1
        if delimiter == "]":
            return result, position
        if delimiter != ",":
            raise ValueError("noncanonical per-rule FSM separator")


def _parse_grammar_at(raw: str, start: int) -> tuple[dict, int]:
    def parse_value(key: str, position: int):
        if key in {"grammar_expr_data", "grammar_expr_indptr"}:
            return _parse_compact_int_array_at(raw, position)
        if key == "complete_fsm":
            if position < len(raw) and raw[position] == "{":
                return _parse_fsm_at(raw, position)
            value, end = _canonical_value_at(raw, position)
            if value is not None:
                raise ValueError("complete_fsm must be null or an FSM object")
            return None, end
        if key == "per_rule_fsms":
            return _parse_per_rule_fsms_at(raw, position)
        return _canonical_value_at(raw, position)

    return _parse_object_at(raw, start, parse_value)


def canonical_grammar_view_at(raw: str, start: int) -> tuple[dict, int]:
    """Parse one canonical optimized Grammar into compact list-compatible views.

    Large FSM rows and transported integer vectors use int32 backing arrays.
    Generic metadata remains ordinary strict-decoded JSON with a canonical-span
    proof. Semantic/schema validation is intentionally left to the existing IR.
    """
    if not isinstance(raw, str):
        raise ValueError("raw grammar must be a string")
    if type(start) is not int or not 0 <= start <= len(raw):
        raise ValueError("invalid grammar start offset")
    if not raw.isascii():
        raise ValueError("raw grammar must be ASCII")
    return _parse_grammar_at(raw, start)


def canonical_grammar_view(raw: str) -> dict:
    """Return a compact view of one fully consumed canonical optimized Grammar."""
    view, end = canonical_grammar_view_at(raw, 0)
    if end != len(raw):
        raise ValueError("trailing content after optimized Grammar")
    return view
