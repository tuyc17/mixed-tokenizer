"""Import immutable scheme-3 byte grammars into the normal XGrammar backend.

Only the prepared, permuted Grammar and its compiler-observation plan cross this
boundary.  This module never reads the original schema, byte permutation, or a
reference CompiledGrammar.  SHA-256 is an integrity/binding mechanism, not a
signature; artifact publication remains a trusted deployment operation.
"""

# Payload type errors are invalid protocol values; vLLM reports these as 400s.
# ruff: noqa: TRY004

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import stat
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .codec import (
    MAX_JSON_BYTES,
    canonical_json,
    digest_json,
    parse_json,
    read_bounded_bytes,
    require_int,
    require_keys,
    require_sha256,
)
from .grammar_ir import (
    COMPILE_OPTIONS,
    GRAMMAR_FORMAT,
    PROFILE_FORMAT,
    SERIALIZER_VERSION,
    XGRAMMAR_COMMIT,
    expected_rule_calls,
    expected_scanable_states,
    layout_digest,
    requires_stack_contract,
    validate_optimized_grammar,
)
from .grammar_options import normalize_frontend_options
from .grammar_raw import (
    canonical_grammar_view_at,
    canonical_plan_view_at,
    decode_json_value,
)
from .runtime import MixedTokenizer

if TYPE_CHECKING:
    import xgrammar

_PROFILE_KEYS = {
    "format",
    "backend_commit",
    "serializer_version",
    "profile_id",
    "tokenizer_artifact_sha256",
    "tokenizer_layout_digest",
    "tokenizer_info",
    "compile_options",
    "model_vocab_size",
}
_GRAMMAR_KEYS = {
    "format",
    "backend_commit",
    "serializer_version",
    "profile_id",
    "profile_sha256",
    "tokenizer_layout_digest",
    "compile_options_digest",
    "grammar_json",
    "plan_json",
    "capability_manifest",
}
_TI_KEYS = {
    "vocab_type",
    "vocab_size",
    "add_prefix_space",
    "stop_token_ids",
    "special_token_ids",
    "decoded_vocab",
    "sorted_decoded_vocab",
    "trie_subtree_nodes_range",
    "__VERSION__",
}
_PLAN_KEYS = {
    "format",
    "vocab_size",
    "sorted_token_ids",
    "trie_subtree_nodes_range",
    "ascii_bytes",
    "intervals",
    "observers",
}
_MAX_OBSERVER_NODES = 10_000_000
_MAX_CONTEXTS = 8
_DEBUG_ENV = "MIXED_GRAMMAR_DEBUG_VALIDATION"
_THREADS_ENV = "MIXED_GRAMMAR_MAX_THREADS"
_THREAD_COUNTS = {str(count): count for count in range(1, 9)}
_RULE_CACHE_ENV = "MIXED_GRAMMAR_RULE_CACHE"
_CACHE_LIMIT_ENV = "MIXED_GRAMMAR_CACHE_LIMIT_BYTES"
_CACHE_DIAGNOSTICS_ENV = "MIXED_GRAMMAR_CACHE_DIAGNOSTICS"
_REGISTRY_ATTRIBUTE = "_mixed_grammar_registry"
_EXPERIMENTAL_ENV = "MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN"
_REGISTRY_CREATION_LOCK = threading.Lock()
logger = logging.getLogger("vllm.mixed_grammar")


def _reset_registry_creation_lock() -> None:
    # A child may not inherit a creation lock owned by a vanished parent thread.
    # Existing registries/compilers are rejected by their process binding below.
    global _REGISTRY_CREATION_LOCK
    _REGISTRY_CREATION_LOCK = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_registry_creation_lock)


def _list(value: object, label: str) -> list:
    if not isinstance(value, list):
        raise ValueError(f"invalid {label}")
    return value


def _bool(value: object, label: str) -> bool:
    if type(value) is not bool:
        raise ValueError(f"invalid {label}")
    return value


def _same_digest(value: object, expected: str, label: str) -> None:
    if not hmac.compare_digest(require_sha256(value, label), expected):
        raise ValueError(f"{label} mismatch")


def _digest_and_retain_fields(
    payload: dict,
    fields: dict[str, str],
    retained_names: frozenset[str] = frozenset({"grammar_json", "plan_json"}),
) -> str:
    """Hash canonical payload and retain only explicitly requested nested inputs.

    Canonical JSON sorts object keys and joins encoded key/value pairs with
    comma and colon. Applying that rule at the payload's top level produces
    exactly the bytes hashed by ``digest_json(payload)``. Each nested value is
    still encoded by the existing strict canonical serializer. Keeping the
    requested Grammar/Plan or TokenizerInfo strings here avoids encoding their
    large arrays a second time; it does not trust raw file spelling or skip the
    checksum, duplicate-key parser, or later semantic checks.

    ``fields`` is a new call-local dictionary. ``retained_names`` must be an
    immutable field whitelist owned by the caller, never artifact input. A
    caller must publish retained values only after all validation succeeds.
    """
    if not isinstance(retained_names, frozenset) or not all(
        type(name) is str for name in retained_names
    ):
        raise TypeError("retained field names must be an immutable string set")
    digest = hashlib.sha256()
    digest.update(b"{")
    for index, name in enumerate(sorted(payload)):
        if index:
            digest.update(b",")
        digest.update(canonical_json(name))
        digest.update(b":")
        encoded = canonical_json(payload[name])
        digest.update(encoded)
        if name in retained_names:
            fields[name] = encoded.decode("ascii")
    digest.update(b"}")
    return digest.hexdigest()


_RAW_IMPORT_MIN_BYTES = 3_670_016  # 3.5 MiB; smaller artifacts keep legacy import.


def _canonical_member_key(
    text: str, position: int, previous: str | None
) -> tuple[str, int]:
    """Read one canonical object key and its colon in an ASCII buffer."""
    key, end = decode_json_value(text, position)
    if (
        not isinstance(key, str)
        or text[position:end] != canonical_json(key).decode("ascii")
        or (previous is not None and key <= previous)
    ):
        raise ValueError("noncanonical or duplicate JSON object key")
    if end >= len(text) or text[end] != ":":
        raise ValueError("noncanonical JSON key separator")
    return key, end + 1


def _parse_canonical_payload(
    text: str,
    start: int,
    retained_names: frozenset[str],
) -> tuple[dict, int, dict[str, str]]:
    """Parse a grammar payload while retaining large canonical nested spans."""
    if start >= len(text) or text[start] != "{":
        raise ValueError("grammar payload must be an object")
    optional = {"frontend_options", "experimental_unproven", "semantic_risks"}
    allowed = _GRAMMAR_KEYS | optional
    payload = {}
    retained = {}
    previous = None
    position = start + 1
    while True:
        key, position = _canonical_member_key(text, position, previous)
        if key not in allowed:
            raise ValueError("unexpected fields in mixed grammar payload")
        previous = key
        value_start = position
        if key == "grammar_json":
            value, position = canonical_grammar_view_at(text, position)
        elif key == "plan_json":
            value, position = canonical_plan_view_at(text, position)
        else:
            value, position = decode_json_value(text, position)
            if text[value_start:position] != canonical_json(value).decode("ascii"):
                raise ValueError("noncanonical grammar payload field")
        payload[key] = value
        if key in retained_names:
            retained[key] = text[value_start:position]
        if position >= len(text):
            raise ValueError("truncated grammar payload")
        delimiter = text[position]
        position += 1
        if delimiter == "}":
            break
        if delimiter != ",":
            raise ValueError("noncanonical grammar payload separator")
    return payload, position, retained


def _parse_canonical_envelope(
    raw: bytes,
    retained_fields: dict[str, str],
    retained_names: frozenset[str],
) -> tuple[dict, dict, str]:
    """Prove canonical bytes before hashing them without a plan object graph.

    Any failure is a signal for the caller to retry the same buffer through the
    legacy strict parser. No checksum or semantic decision is made here.
    """
    if not isinstance(retained_names, frozenset) or not all(
        type(name) is str for name in retained_names
    ):
        raise TypeError("retained field names must be an immutable string set")
    text = raw.decode("ascii")
    if not text.startswith("{"):
        raise ValueError("grammar envelope must be an object")
    envelope = {}
    retained = {}
    payload_span = None
    previous = None
    position = 1
    while True:
        key, position = _canonical_member_key(text, position, previous)
        previous = key
        if key == "payload":
            payload_start = position
            payload, position, retained = _parse_canonical_payload(
                text, position, retained_names
            )
            payload_span = (payload_start, position)
            envelope[key] = payload
        elif key == "sha256":
            value_start = position
            value, position = decode_json_value(text, position)
            if text[value_start:position] != canonical_json(value).decode("ascii"):
                raise ValueError("noncanonical envelope checksum")
            envelope[key] = value
        else:
            raise ValueError("unexpected fields in grammar envelope")
        if position >= len(text):
            raise ValueError("truncated grammar envelope")
        delimiter = text[position]
        position += 1
        if delimiter == "}":
            break
        if delimiter != ",":
            raise ValueError("noncanonical grammar envelope separator")
    require_keys(envelope, {"payload", "sha256"}, "grammar envelope")
    if position != len(text) or payload_span is None:
        raise ValueError("trailing content in grammar envelope")
    checksum = hashlib.sha256(memoryview(raw)[slice(*payload_span)]).hexdigest()
    retained_fields.clear()
    retained_fields.update(retained)
    return envelope, envelope["payload"], checksum


def _read_envelope(
    path: Path,
    *,
    no_follow: bool = False,
    retained_fields: dict[str, str] | None = None,
    retained_names: frozenset[str] = frozenset({"grammar_json", "plan_json"}),
    raw_spans: bool = False,
    raw_min_bytes: int = 0,
) -> tuple[dict, str]:
    # Parse and hash one buffer, not two file reads. A replaced handle can never
    # inherit a previously validated payload merely because its path is equal.
    if no_follow:
        # Reject a final-component symlink even when it is swapped after the
        # path check. Published files must be immutable, regular JSON files.
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError("serialized grammar must be a regular file")
            raw = stream.read(MAX_JSON_BYTES + 1)
        if len(raw) > MAX_JSON_BYTES:
            raise ValueError("JSON artifact exceeds the size limit")
    else:
        raw = read_bounded_bytes(path)
    if type(raw_min_bytes) is not int or not 0 <= raw_min_bytes <= MAX_JSON_BYTES:
        raise ValueError("invalid raw import size threshold")
    if (
        raw_spans
        and retained_fields is not None
        and len(raw) >= raw_min_bytes
    ):
        try:
            envelope, payload, checksum = _parse_canonical_envelope(
                raw, retained_fields, retained_names
            )
        except (TypeError, ValueError, IndexError, KeyError, OverflowError, RecursionError):
            # Noncanonical legacy artifacts and all invalid inputs retain the
            # historical strict-parser behavior on the identical bounded buffer.
            retained_fields.clear()
        else:
            _same_digest(envelope["sha256"], checksum, "grammar envelope checksum")
            return payload, checksum
    envelope = require_keys(parse_json(raw), {"payload", "sha256"}, "grammar envelope")
    payload = envelope["payload"]
    if not isinstance(payload, dict):
        raise ValueError("invalid grammar payload")
    checksum = (
        digest_json(payload)
        if retained_fields is None
        else _digest_and_retain_fields(payload, retained_fields, retained_names)
    )
    _same_digest(envelope["sha256"], checksum, "grammar envelope checksum")
    return payload, checksum


def _validate_version(payload: dict, format_name: str) -> None:
    if (
        payload["format"] != format_name
        or payload["backend_commit"] != XGRAMMAR_COMMIT
        or payload["serializer_version"] != SERIALIZER_VERSION
    ):
        raise ValueError("unsupported mixed grammar format or backend version")


def _mixed_tokenizer(tokenizer: Any) -> MixedTokenizer:
    mixed = getattr(tokenizer, "mixed", None)
    if not isinstance(mixed, MixedTokenizer):
        raise ValueError("mixed grammar requires the mixed tokenizer facade")
    return mixed


def _profile_path(tokenizer: Any) -> Path:
    directory = getattr(tokenizer, "deployment_directory", None)
    if not isinstance(directory, (str, Path)):
        raise ValueError("mixed tokenizer has no deployment directory")
    return Path(directory) / "grammar_profile.json"


def _validate_tokenizer_info(
    ti: object, mixed: MixedTokenizer, *, compare_tokenizer_bytes: bool = True
) -> dict:
    """Validate byte lookup and preserve the reference compiler's index layout.

    Sorting mixed bytes or rebuilding the trie is specifically forbidden: either
    would repair/reorder native observations and break strict R3 equivalence.
    HF added/special flags are also not XGrammar's stop/special classification.
    """
    ti = require_keys(ti, _TI_KEYS, "TokenizerInfo")
    width = require_int(ti["vocab_size"], "TokenizerInfo vocabulary size", 1 << 24)
    if width != mixed.model_vocab_size or ti["__VERSION__"] != SERIALIZER_VERSION:
        raise ValueError("TokenizerInfo version or vocabulary width mismatch")
    require_int(ti["vocab_type"], "TokenizerInfo vocabulary type", 3)
    _bool(ti["add_prefix_space"], "TokenizerInfo prefix-space flag")
    decoded = _list(ti["decoded_vocab"], "decoded vocabulary")
    if not mixed.real_token_count <= len(decoded) <= width:
        raise ValueError("TokenizerInfo real vocabulary length mismatch")
    for token_id, value in enumerate(decoded):
        if not isinstance(value, str):
            raise ValueError("invalid decoded vocabulary bytes")
        try:
            raw = value.encode("latin-1")
        except UnicodeEncodeError:
            raise ValueError("TokenizerInfo requires raw byte strings") from None
        if token_id < mixed.real_token_count:
            if compare_tokenizer_bytes and mixed.vocab_bytes.get(token_id) != raw:
                raise ValueError(
                    "TokenizerInfo bytes differ from loaded mixed tokenizer"
                )
        elif raw:
            # HF construction may serialize model-width padding slots as empty
            # strings. Keep those native slots; they must never acquire bytes.
            raise ValueError("TokenizerInfo padding entries must contain no bytes")

    def ids(field: str) -> set[int]:
        values = _list(ti[field], field)
        result = {require_int(value, field, width) for value in values}
        if len(result) != len(values):
            raise ValueError(f"duplicate {field}")
        return result

    stops = ids("stop_token_ids")
    specials = ids("special_token_ids")
    if stops != set(mixed.control_ids["tokenizer_eos"]):
        raise ValueError("TokenizerInfo compile-time stop IDs mismatch")
    if stops & specials:
        raise ValueError("overlapping stop and special IDs")
    sorted_vocab = _list(ti["sorted_decoded_vocab"], "sorted decoded vocabulary")
    regular: set[int] = set()
    for row in sorted_vocab:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("invalid sorted vocabulary row")
        token_id = require_int(row[0], "sorted token ID", mixed.real_token_count)
        if token_id in regular or row[1] != decoded[token_id]:
            raise ValueError("duplicate sorted ID or mismatched sorted bytes")
        regular.add(token_id)
    if regular & (stops | specials) or regular | stops | specials != set(range(width)):
        raise ValueError(
            "TokenizerInfo ID classes do not partition the model vocabulary"
        )
    if not set(range(mixed.real_token_count, width)) <= specials:
        raise ValueError("TokenizerInfo padding must remain special")
    trie = _list(ti["trie_subtree_nodes_range"], "trie ranges")
    if len(trie) != len(sorted_vocab):
        raise ValueError("TokenizerInfo trie length mismatch")
    for index, end in enumerate(trie):
        require_int(end, "trie subtree end", len(trie) + 1)
        if end <= index:
            raise ValueError("invalid TokenizerInfo trie interval")
    return ti


@dataclass(frozen=True)
class _Profile:
    checksum: str
    profile_id: str
    layout_checksum: str
    options_checksum: str
    vocab_size: int
    tokenizer_info_json: str


def _load_profile(tokenizer: Any, *, debug_validation: bool = True) -> _Profile:
    mixed = _mixed_tokenizer(tokenizer)
    retained_fields: dict[str, str] = {}
    payload, checksum = _read_envelope(
        _profile_path(tokenizer),
        retained_fields=retained_fields,
        retained_names=frozenset({"tokenizer_info"}),
    )
    require_keys(payload, _PROFILE_KEYS, "grammar profile")
    _validate_version(payload, PROFILE_FORMAT)
    if payload["profile_id"] != mixed.profile_id:
        raise ValueError("grammar profile identity mismatch")
    _same_digest(
        payload["tokenizer_artifact_sha256"],
        mixed.artifact_digest,
        "grammar tokenizer artifact",
    )
    width = require_int(
        payload["model_vocab_size"], "profile vocabulary width", 1 << 24
    )
    if width != mixed.model_vocab_size:
        raise ValueError("profile model vocabulary width mismatch")
    options = require_keys(
        payload["compile_options"], {"max_threads", "cache_enabled"}, "compile options"
    )
    if (
        type(options["max_threads"]) is not int
        or options["max_threads"] != 1
        or options["cache_enabled"] is not False
    ):
        raise ValueError(
            "artifact preparation requires max_threads=1 and cache_enabled=False"
        )
    if options != COMPILE_OPTIONS:
        raise ValueError("unsupported compile options")
    # Width, indices, ID classes and layout bind the compiler to this profile.
    # Byte-by-byte comparison against the facade is a producer diagnostic; the
    # trusted builder and the bound artifact digest define that relationship.
    ti = _validate_tokenizer_info(
        payload["tokenizer_info"],
        mixed,
        compare_tokenizer_bytes=debug_validation,
    )
    actual_layout = layout_digest(ti)
    _same_digest(payload["tokenizer_layout_digest"], actual_layout, "tokenizer layout")
    return _Profile(
        checksum,
        mixed.profile_id,
        actual_layout,
        digest_json(options),
        width,
        # Canonicalized once by the checksum pass; publish only after every
        # profile, TokenizerInfo and layout check above has succeeded.
        retained_fields["tokenizer_info"],
    )


def _handle_checksum(handle: object) -> str:
    if not isinstance(handle, str) or not handle.startswith("mgram_"):
        raise ValueError("invalid serialized grammar handle")
    return require_sha256(handle[6:], "serialized grammar handle")


def _handle_path(handle: object, directory: str | None = None) -> tuple[Path, str]:
    checksum = _handle_checksum(handle)
    directory = directory or os.environ.get("MIXED_GRAMMAR_DIRECTORY")
    if not directory:
        raise ValueError("MIXED_GRAMMAR_DIRECTORY is not configured")
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("mixed grammar directory must be a directory")
    path = root / f"{handle}.json"
    # Handles are opaque hex, and symlinks may not redirect a read outside the
    # configured publication directory. No request-supplied schema/path is used.
    if path.is_symlink() or path.resolve(strict=True).parent != root:
        raise ValueError("serialized grammar must be a regular file in its directory")
    if not path.is_file():
        raise ValueError("serialized grammar must be a regular file")
    return path, checksum


def _scanable_states(
    grammar: dict, *, experimental_unproven: bool = False
) -> set[tuple[int, int]]:
    """Mirror native reachable/scanable selection, without changing its order."""
    result: set[tuple[int, int]] = set()
    for rule_id, per_rule in enumerate(grammar["per_rule_fsms"]):
        fsm, start = per_rule[0][:2]
        edges = fsm["edges"]["data_"]
        indptr = fsm["edges"]["indptr_"]
        seen: set[int] = set()
        pending = [start]
        while pending:
            state = pending.pop()
            if state in seen:
                continue
            seen.add(state)
            for minimum, _, target in edges[indptr[state] : indptr[state + 1]]:
                if minimum >= 0 or (experimental_unproven and minimum in {-5, -6}):
                    result.add((rule_id, state))
                if target not in seen:
                    pending.append(target)
    return result


def _initial_parser_state(value: object, grammar: dict, label: str) -> list:
    """Check a serialized ParserState from a zero-byte, parentless initial row."""
    state = _list(value, label)
    if len(state) != 10 or any(type(item) is not int for item in state):
        raise ValueError(f"invalid {label}")
    rule = state[0]
    if not 0 <= rule < len(grammar["rules"]):
        raise ValueError(f"invalid {label} rule")
    if state[1] != grammar["rules"][rule][1]:
        raise ValueError(f"invalid {label} sequence")
    count = len(grammar["per_rule_fsms"][rule][0][0]["edges"]["indptr_"]) - 1
    if not 0 <= state[2] < count or state[3] not in {-1, 0}:
        raise ValueError(f"invalid {label} position")
    if state[5] < 0 or state[6] < 0:
        raise ValueError(f"invalid {label} substate")
    return state


def _validate_stack_contract(
    plan: dict, grammar: dict, *, experimental_unproven: bool
) -> None:
    """Independently validate call returns and the parentless Earley-stack ABI.

    Native import additionally reconstructs every initial row on the mixed
    grammar. No concrete request-time parent stack is accepted into this plan or
    into a cross-Grammar cache key: those candidates remain adaptive/uncertain.
    """
    calls = expected_rule_calls(grammar)
    has_calls = "rule_calls" in plan
    has_observers = "stack_observers" in plan
    if not has_calls and not has_observers:
        if requires_stack_contract(calls) and not experimental_unproven:
            raise ValueError("non-tail recursion lacks its rule-call/stack contract")
        return
    if not has_calls or not has_observers:
        raise ValueError("partial rule-call/stack contract")
    if plan["rule_calls"] != calls:
        raise ValueError("rule-call/return contract differs from optimized Grammar")

    expected_states = expected_scanable_states(grammar)
    observers = _list(plan["stack_observers"], "initial-stack observers")
    if len(observers) != len(expected_states):
        raise ValueError("initial-stack observer coverage mismatch")
    expected_keys = set(expected_states)
    return_links = {
        (call["callee_rule_id"], call["caller_rule_id"], call["return_state_id"])
        for call in calls
    }
    observed = 0
    for index, observer in enumerate(observers):
        observer = require_keys(
            observer,
            {
                "rule_id",
                "state_id",
                "initial_completed",
                "scanable_states",
                "parent_links",
            },
            "initial-stack observer",
        )
        key = (
            require_int(observer["rule_id"], "stack rule ID", len(grammar["rules"])),
            require_int(observer["state_id"], "stack state ID", 1 << 31),
        )
        if key != expected_states[index]:
            raise ValueError("initial-stack observer order/coverage mismatch")
        _bool(observer["initial_completed"], "initial-stack completion")
        states = _list(observer["scanable_states"], "initial scanable states")
        links = _list(observer["parent_links"], "initial return links")
        observed += len(states) + len(links)
        if observed > _MAX_OBSERVER_NODES:
            raise ValueError("initial-stack observer limit exceeded")
        for value in states:
            state = _initial_parser_state(value, grammar, "initial scanable state")
            if (state[0], state[2]) not in expected_keys:
                raise ValueError("initial scanable state is not native-scanable")
        for link in links:
            link = require_keys(
                link, {"callee_rule_id", "parent_state"}, "initial return link"
            )
            callee = require_int(
                link["callee_rule_id"], "return callee rule", len(grammar["rules"])
            )
            parent = _initial_parser_state(
                link["parent_state"], grammar, "initial return parent"
            )
            if (callee, parent[0], parent[2]) not in return_links:
                raise ValueError("initial return link has no matching call/continuation")


def _validate_plan(
    plan: object,
    grammar: dict,
    profile: _Profile,
    *,
    experimental_unproven: bool = False,
) -> dict:
    plan = _validate_plan_fields(
        plan, grammar, experimental_unproven=experimental_unproven
    )
    if plan["format"] != "xgrammar-mixed-byte-plan-v1":
        raise ValueError("unsupported byte compilation plan format")
    width = require_int(plan["vocab_size"], "plan vocabulary width", 1 << 24)
    ti = parse_json(profile.tokenizer_info_json.encode("ascii"))
    if width != profile.vocab_size:
        raise ValueError("plan vocabulary width mismatch")
    index = _list(plan["sorted_token_ids"], "plan token index")
    for token_id in index:
        require_int(token_id, "plan token ID", width)
    trie = _list(plan["trie_subtree_nodes_range"], "plan trie ranges")
    for end in trie:
        require_int(end, "plan trie end", len(index) + 1)
    if (
        index != [row[0] for row in ti["sorted_decoded_vocab"]]
        or trie != ti["trie_subtree_nodes_range"]
    ):
        raise ValueError("plan reference layout differs from the frozen TokenizerInfo")
    ascii_bytes = _list(plan["ascii_bytes"], "mapped ASCII bytes")
    if (
        len(ascii_bytes) != 128
        or len({require_int(v, "ASCII byte", 256) for v in ascii_bytes}) != 128
    ):
        raise ValueError("mapped ASCII predicate requires 128 distinct bytes")

    expected_states = _scanable_states(
        grammar, experimental_unproven=experimental_unproven
    )
    observed_states: set[tuple[int, int]] = set()
    intervals = _list(plan["intervals"], "candidate intervals")
    for value in intervals:
        value = require_keys(
            value,
            {"rule_id", "state_id", "possible_token_num", "ranges"},
            "candidate interval",
        )
        key = (
            require_int(value["rule_id"], "interval rule ID", len(grammar["rules"])),
            require_int(value["state_id"], "interval state ID", 1 << 31),
        )
        if key not in expected_states or key in observed_states:
            raise ValueError("unknown or duplicate candidate interval state")
        observed_states.add(key)
        count = require_int(
            value["possible_token_num"], "possible token count", len(index) + 1
        )
        ranges = _list(value["ranges"], "candidate ranges")
        graph = grammar["per_rule_fsms"][key[0]][0][0]
        offsets = graph["edges"]["indptr_"]
        has_byte_edge = any(
            edge[0] >= 0
            for edge in graph["edges"]["data_"][offsets[key[1]] : offsets[key[1] + 1]]
        )
        if not ranges and not (count == 0 and not has_byte_edge):
            raise ValueError("missing candidate ranges")
        previous_end = actual_count = 0
        for pair in ranges:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError("invalid candidate range")
            begin, end = (
                require_int(v, "candidate boundary", len(index) + 1) for v in pair
            )
            if begin < previous_end or end < begin:
                raise ValueError("unordered or overlapping candidate ranges")
            previous_end = end
            actual_count += end - begin
        # Empty ranges are native observations too: retain them unchanged.
        if actual_count != count:
            raise ValueError("possible token count differs from candidate ranges")
    if observed_states != expected_states:
        raise ValueError("candidate interval state coverage mismatch")

    expected_lookaheads = {rule[2] for rule in grammar["rules"] if rule[2] != -1}
    seen_lookaheads: set[int] = set()
    total_nodes = 0
    for observer in _list(plan["observers"], "lookahead observers"):
        observer = require_keys(
            observer,
            {"lookahead_id", "initial_completed", "nodes"},
            "lookahead observer",
        )
        lookahead = require_int(
            observer["lookahead_id"],
            "lookahead expression ID",
            len(grammar["grammar_expr_indptr"]),
        )
        if lookahead not in expected_lookaheads or lookahead in seen_lookaheads:
            raise ValueError("unknown or duplicate lookahead observer")
        seen_lookaheads.add(lookahead)
        initial = _bool(observer["initial_completed"], "observer initial completion")
        nodes = _list(observer["nodes"], "observer nodes")
        total_nodes += len(nodes)
        if not nodes or total_nodes > _MAX_OBSERVER_NODES:
            raise ValueError("invalid observer node count")
        parents = [0] * len(nodes)
        for node_id, node in enumerate(nodes):
            node = require_keys(node, {"completed", "edges"}, "observer node")
            completed = _bool(node["completed"], "observer completion")
            edges = _list(node["edges"], "observer edges")
            if (node_id == 0 and completed != initial) or (completed and edges):
                raise ValueError("invalid observer completion state")
            labels: set[int] = set()
            for edge in edges:
                if not isinstance(edge, list) or len(edge) != 2:
                    raise ValueError("invalid observer edge")
                byte = require_int(edge[0], "observer edge byte", 256)
                if byte in labels:
                    raise ValueError("duplicate observer byte")
                labels.add(byte)
                child = edge[1]
                if type(child) is not int or (
                    child != -1 and not node_id < child < len(nodes)
                ):
                    raise ValueError(
                        "observer edge must lead to a later node or failure"
                    )
                if child >= 0:
                    parents[child] += 1
                    if parents[child] != 1:
                        raise ValueError("observer node has multiple parents")
        if any(count != 1 for count in parents[1:]):
            raise ValueError("unreachable observer node")
    if seen_lookaheads != expected_lookaheads:
        raise ValueError("lookahead observer coverage mismatch")
    return plan


def _validate_plan_fields(
    plan: object, grammar: dict, *, experimental_unproven: bool = False
) -> dict:
    """Validate the small semantic payload on every first artifact import.

    Old FSM plans remain valid. A mixed character-budget plan without the new
    predicate cannot be interpreted safely: using native UTF-8 on its permuted
    bytes reproduces the demonstrated return/fixeda budget violation. This is
    an artifact migration check, not a new proof-scope gate.
    """
    optional = {"utf8_start_bytes", "rule_calls", "stack_observers"}
    if (
        not isinstance(plan, dict)
        or not _PLAN_KEYS <= plan.keys()
        or plan.keys() - (_PLAN_KEYS | optional)
    ):
        raise ValueError("unexpected fields in byte compilation plan")
    for field in (_PLAN_KEYS | optional) - {"format", "vocab_size"}:
        if field in plan:
            _list(plan[field], f"plan {field}")
    has_budget = any(rule[5] != -1 for rule in grammar["rules"])
    if "utf8_start_bytes" not in plan:
        if has_budget:
            raise ValueError(
                "character-budget artifact lacks byte classification; rebuild Grammar"
            )
    else:
        starts = _list(plan["utf8_start_bytes"], "mapped UTF-8 codepoint starts")
        if (
            len(starts) != 192
            or len({require_int(value, "UTF-8 start byte", 256) for value in starts})
            != 192
            or starts[:128] != plan["ascii_bytes"]
        ):
            raise ValueError(
                "character-start predicate must bind 192 distinct mapped bytes"
            )
    _validate_stack_contract(
        plan, grammar, experimental_unproven=experimental_unproven
    )
    return plan


def _load_grammar(
    handle: str,
    profile: _Profile,
    *,
    debug_validation: bool = True,
    directory: str | None = None,
    retained_fields: dict[str, str] | None = None,
    experimental_unproven: bool = False,
    _raw_snapshot: bool = False,
) -> tuple[dict, dict]:
    path, expected_checksum = _handle_path(handle, directory)
    payload, checksum = _read_envelope(
        path,
        no_follow=True,
        retained_fields=retained_fields,
        raw_spans=_raw_snapshot and not debug_validation,
        raw_min_bytes=_RAW_IMPORT_MIN_BYTES,
    )
    _same_digest(checksum, expected_checksum, "serialized grammar handle")
    optional = {"frontend_options", "experimental_unproven", "semantic_risks"}
    if (
        not isinstance(payload, dict)
        or not _GRAMMAR_KEYS <= payload.keys()
        or payload.keys() - (_GRAMMAR_KEYS | optional)
    ):
        raise ValueError("unexpected fields in mixed grammar payload")
    artifact_experimental = payload.get("experimental_unproven", False)
    if type(artifact_experimental) is not bool or (
        artifact_experimental and not experimental_unproven
    ):
        raise ValueError("experimental grammar requires an explicitly enabled compiler")
    if "frontend_options" in payload:
        frontend = require_keys(
            payload["frontend_options"], {"source_kind", "options"}, "frontend options"
        )
        if (
            frontend["source_kind"]
            not in {
                "regex",
                "ebnf",
                "json_schema",
                "json_object",
                "lark",
                "choice",
                "structural_tag",
            }
            or normalize_frontend_options(frontend["source_kind"], frontend["options"])
            != frontend["options"]
        ):
            raise ValueError("invalid semantic frontend options")
    risks = payload.get("semantic_risks", [])
    if not isinstance(risks, list) or not all(isinstance(risk, str) for risk in risks):
        raise ValueError("invalid semantic risk record")
    _validate_version(payload, GRAMMAR_FORMAT)
    if payload["profile_id"] != profile.profile_id:
        raise ValueError("mixed grammar profile identity mismatch")
    _same_digest(payload["profile_sha256"], profile.checksum, "grammar profile binding")
    _same_digest(
        payload["tokenizer_layout_digest"],
        profile.layout_checksum,
        "grammar layout binding",
    )
    _same_digest(
        payload["compile_options_digest"],
        profile.options_checksum,
        "grammar compile options binding",
    )
    capability = require_keys(
        payload["capability_manifest"],
        {"mode", "semantic_gate", "max_threads", "cache_enabled"},
        "capability manifest",
    )
    if (
        capability["mode"]
        != ("experimental-unproven-v1" if artifact_experimental else "fsm-r3-strict-v1")
        or capability["semantic_gate"]
        != ("risk-recorded" if artifact_experimental else "passed")
        or type(capability["max_threads"]) is not int
        or capability["max_threads"] != 1
        or capability["cache_enabled"] is not False
    ):
        raise ValueError(
            "mixed grammar is not prepared for the strict serving capability"
        )
    grammar = payload["grammar_json"]
    try:
        validate_optimized_grammar(grammar, experimental_unproven=artifact_experimental)
        plan = _validate_plan_fields(
            payload["plan_json"], grammar, experimental_unproven=artifact_experimental
        )
        if (
            plan["format"] != "xgrammar-mixed-byte-plan-v1"
            or type(plan["vocab_size"]) is not int
            or plan["vocab_size"] != profile.vocab_size
        ):
            raise ValueError("byte compilation plan version or vocabulary mismatch")
        if debug_validation:
            # The native compiler still validates and indexes this plan on each
            # actual build. This Python walk is redundant producer diagnostics,
            # not a condition for reusing a successfully compiled context.
            _validate_plan(
                plan, grammar, profile, experimental_unproven=artifact_experimental
            )
    except (TypeError, IndexError, KeyError, OverflowError, RecursionError):
        raise ValueError(
            "invalid mixed Grammar or compilation plan structure"
        ) from None
    return grammar, plan


def _debug_validation_enabled() -> bool:
    value = os.environ.get(_DEBUG_ENV, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{_DEBUG_ENV} must be 0 or 1")
    return value == "1"


def _experimental_enabled() -> bool:
    value = os.environ.get(_EXPERIMENTAL_ENV, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{_EXPERIMENTAL_ENV} must be 0 or 1")
    return value == "1"


def _compiler_max_threads() -> int:
    """Read a bounded resource setting, independent of artifact identity.

    Eight matches the native compiler default. A fixed service may select a
    smaller budget, including one for a reference run. No request field can
    override the budget. Cross-rule caching has its own frozen resource setting.
    """
    value = os.environ.get(_THREADS_ENV, "8")
    try:
        return _THREAD_COUNTS[value]
    except KeyError:
        raise ValueError(
            f"{_THREADS_ENV} must be an integer from 1 through 8"
        ) from None


def _cache_environment() -> tuple[str, str, str]:
    """Read constant-size startup settings; hot hits never parse cache metadata."""
    return (
        # Explicit opt-in: the validated cache can cost more than it saves on
        # the measured eight-thread workload. Keep the ordinary path unchanged
        # until deployment-specific measurements justify enabling reuse.
        os.environ.get(_RULE_CACHE_ENV, "0"),
        os.environ.get(_CACHE_LIMIT_ENV, "67108864"),
        os.environ.get(_CACHE_DIAGNOSTICS_ENV, "0"),
    )


def _parse_cache_settings(values: tuple[str, str, str]) -> tuple[bool, int, bool]:
    enabled, limit, diagnostics = values
    for name, value in (
        (_RULE_CACHE_ENV, enabled),
        (_CACHE_DIAGNOSTICS_ENV, diagnostics),
    ):
        if value not in {"0", "1"}:
            raise ValueError(f"{name} must be 0 or 1")
    # Match the native signed-int64 contract without accepting floats, padding,
    # leading zeros, or values that the FFI would truncate. This runs once.
    if limit == "-1":
        budget = -1
    elif (
        len(limit) <= 19
        and limit.isascii()
        and limit.isdecimal()
        and str(int(limit)) == limit
        and int(limit) < 1 << 63
    ):
        budget = int(limit)
    else:
        raise ValueError(
            f"{_CACHE_LIMIT_ENV} must be -1 or a canonical nonnegative int64"
        )
    return enabled == "1", budget, diagnostics == "1"


@dataclass(frozen=True)
class _GrammarSnapshot:
    """Immutable input bytes; never publish mutable JSON dictionaries."""

    handle: str
    profile_checksum: str
    grammar_json: str
    plan_json: str


class _ArtifactRegistry:
    """Process-local snapshots owned by one tokenizer service instance.

    Publication is trusted and content addressed. In default mode the first
    successful import fixes an artifact's contents for its resident lifetime;
    later disk edits cannot replace a live context. Debug mode deliberately
    rereads files and reruns diagnostics to detect deployment mistakes early.
    Neither policy changes Grammar compilation or token-mask calculations.
    """

    def __init__(self, tokenizer: Any, *, experimental_unproven: bool = False) -> None:
        self._process_id = os.getpid()
        self.experimental_unproven = experimental_unproven
        self._experimental_environment: str | None = None
        self.debug_validation = _debug_validation_enabled()
        self.max_threads = _compiler_max_threads()
        self._cache_binding = _cache_environment()
        self.rule_cache_enabled, self.cache_limit_bytes, self.cache_diagnostics = (
            _parse_cache_settings(self._cache_binding)
        )
        if experimental_unproven and self.rule_cache_enabled:
            raise ValueError(
                "experimental unproven compilation requires rule cache off"
            )
        self._mixed = _mixed_tokenizer(tokenizer)
        self._deployment_directory = str(
            getattr(tokenizer, "deployment_directory", None)
        )
        directory = os.environ.get("MIXED_GRAMMAR_DIRECTORY")
        if not directory:
            raise ValueError("MIXED_GRAMMAR_DIRECTORY is not configured")
        self._configured_directory = directory
        self._directory = str(Path(directory).resolve(strict=True))
        if not Path(self._directory).is_dir():
            raise ValueError("mixed grammar directory must be a directory")
        self.profile = _load_profile(tokenizer, debug_validation=self.debug_validation)
        self._identity = (
            self._mixed.profile_id,
            self._mixed.artifact_digest,
            self._mixed.model_vocab_size,
        )
        self._snapshots: OrderedDict[str, _GrammarSnapshot] = OrderedDict()
        # This short lock protects the LRU only. A resident snapshot must not
        # wait for an unrelated cold file parse/hash under the load lock.
        self._lock = threading.Lock()
        # Cold imports remain serialized, including same-handle publication.
        # Never acquire this lock while holding the short LRU lock.
        self._load_lock = threading.Lock()

    def assert_binding(self, tokenizer: Any) -> None:
        """Constant-size checks; no filesystem access or vocabulary traversal."""
        if os.getpid() != self._process_id:
            raise ValueError(
                "grammar registry crossed a process boundary; reload tokenizer"
            )
        if (
            self._experimental_environment is not None
            and os.environ.get(_EXPERIMENTAL_ENV, "0") != self._experimental_environment
        ):
            raise ValueError("experimental mode changed; create a new service")
        mixed = _mixed_tokenizer(tokenizer)
        if (
            mixed is not self._mixed
            or (mixed.profile_id, mixed.artifact_digest, mixed.model_vocab_size)
            != self._identity
        ):
            raise ValueError("active mixed tokenizer identity changed")
        if (
            str(getattr(tokenizer, "deployment_directory", None))
            != self._deployment_directory
        ):
            raise ValueError("active tokenizer deployment changed")
        if os.environ.get("MIXED_GRAMMAR_DIRECTORY") != self._configured_directory:
            raise ValueError("active grammar directory changed; create a new service")
        if _debug_validation_enabled() != self.debug_validation:
            raise ValueError("validation mode changed; create a new service")
        if _compiler_max_threads() != self.max_threads:
            raise ValueError("compiler thread budget changed; create a new service")
        if _cache_environment() != self._cache_binding:
            raise ValueError("compiler cache settings changed; create a new service")

    def snapshot(self, tokenizer: Any, handle: str) -> _GrammarSnapshot:
        _handle_checksum(handle)
        self.assert_binding(tokenizer)
        if not self.debug_validation:
            with self._lock:
                existing = self._snapshots.get(handle)
                if existing is not None:
                    self._snapshots.move_to_end(handle)
                    return existing
        with self._load_lock:
            # Another cold caller may have filled this entry while we waited.
            # Debug deliberately bypasses both hit paths and rechecks disk.
            self.assert_binding(tokenizer)
            if not self.debug_validation:
                with self._lock:
                    existing = self._snapshots.get(handle)
                    if existing is not None:
                        self._snapshots.move_to_end(handle)
                        return existing
            if self.debug_validation:
                current = _load_profile(tokenizer, debug_validation=True)
                _same_digest(
                    current.checksum, self.profile.checksum, "active grammar profile"
                )
            retained_fields: dict[str, str] = {}
            _load_grammar(
                handle,
                self.profile,
                debug_validation=self.debug_validation,
                directory=self._directory,
                retained_fields=retained_fields,
                experimental_unproven=self.experimental_unproven,
                _raw_snapshot=True,
            )
            snapshot = _GrammarSnapshot(
                handle,
                self.profile.checksum,
                retained_fields["grammar_json"],
                retained_fields["plan_json"],
            )
            # Only complete, validated strings become visible. Holding a
            # returned snapshot keeps it alive after another request evicts it.
            with self._lock:
                self._snapshots[handle] = snapshot
                self._snapshots.move_to_end(handle)
                if len(self._snapshots) > _MAX_CONTEXTS:
                    self._snapshots.popitem(last=False)
            return snapshot

    def discard(self, handle: str) -> None:
        # Wait for any in-flight import before removing a failed input. Without
        # this ordering, a concurrent cold importer could republish after the
        # failure cleanup. Hot reads of unrelated snapshots still take only the
        # short lock, so this failure path cannot make them wait for file I/O.
        with self._load_lock, self._lock:
            self._snapshots.pop(handle, None)


def _artifact_registry(
    tokenizer: Any, *, experimental_unproven: bool | None = None
) -> _ArtifactRegistry:
    """Attach registry ownership to the tokenizer; no global strong references.

    vLLM's API process and engine process import their own first snapshots.
    Profile digests and content-addressed handles bind both imports to the same
    bytes. This registry cannot silently follow a directory/profile rotation.
    """
    from_environment = experimental_unproven is None
    if from_environment:
        experimental_unproven = _experimental_enabled()
    if type(experimental_unproven) is not bool:
        raise ValueError("experimental_unproven must be a bool")
    # A relaxed diagnostic import may never populate a strict compiler's
    # registry or compiled-context cache, even with the same tokenizer object.
    attribute = _REGISTRY_ATTRIBUTE + ("_experimental" if experimental_unproven else "")
    registry = getattr(tokenizer, attribute, None)
    if registry is None:
        with _REGISTRY_CREATION_LOCK:
            registry = getattr(tokenizer, attribute, None)
            if registry is None:
                registry = _ArtifactRegistry(
                    tokenizer, experimental_unproven=experimental_unproven
                )
                setattr(tokenizer, attribute, registry)
    if not isinstance(registry, _ArtifactRegistry):
        raise ValueError("invalid tokenizer grammar registry")
    if from_environment and registry._experimental_environment is None:
        registry._experimental_environment = os.environ.get(_EXPERIMENTAL_ENV, "0")
    registry.assert_binding(tokenizer)
    return registry


def validate_mixed_handle(
    tokenizer: Any, handle: str, *, expected_backend: str | None = None
) -> str:
    """Validate an artifact and optionally enforce one cloud-process backend."""
    if expected_backend not in {None, "xgrammar", "guidance"}:
        raise ValueError("cloud expected_backend must be xgrammar or guidance")
    if isinstance(handle, str) and handle.startswith("mgram_"):
        backend = "xgrammar"
    elif isinstance(handle, str) and handle.startswith("lgram_"):
        backend = "guidance"
    else:
        raise ValueError("invalid serialized grammar handle")
    if expected_backend is not None and backend != expected_backend:
        raise ValueError("serialized grammar backend differs from the cloud worker")
    if backend == "xgrammar":
        _artifact_registry(tokenizer).snapshot(tokenizer, handle)
    else:
        from .lgram_runtime import validate_lgram_handle

        validate_lgram_handle(tokenizer, handle)
    return backend


@dataclass(frozen=True)
class _CompiledContext:
    snapshot: _GrammarSnapshot
    grammar: xgrammar.Grammar
    compiled_grammar: xgrammar.CompiledGrammar


class MixedGrammarCompiler:
    """Reuse immutable compiled inputs; request-local Matcher stays in vLLM.

    A default cache hit performs only constant-size identity/handle checks and
    an LRU lookup. Cold builds are serialized independently from hot lookups.
    Within one build the native compiler can distribute
    independent state-cache calculations over its fixed worker budget.
    """

    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        *,
        experimental_unproven: bool | None = None,
    ) -> None:
        import xgrammar as xgr

        self._tokenizer = tokenizer
        self._registry = _artifact_registry(
            tokenizer, experimental_unproven=experimental_unproven
        )
        self.experimental_unproven = self._registry.experimental_unproven
        self._profile = self._registry.profile
        self._max_threads = self._registry.max_threads
        self._rule_cache_enabled = self._registry.rule_cache_enabled
        require_int(vocab_size, "engine vocabulary width", 1 << 24)
        if vocab_size != self._profile.vocab_size:
            raise ValueError("engine vocabulary width differs from grammar profile")
        if not hasattr(xgr.GrammarCompiler, "compile_optimized_byte_grammar"):
            raise RuntimeError(
                "the scheme-3 XGrammar compiler adapter is not installed"
            )
        if not hasattr(xgr.GrammarCompiler, "get_byte_cache_stats") and (
            self._rule_cache_enabled or self._registry.cache_diagnostics
        ):
            raise RuntimeError("the scheme-3 rule-cache adapter must be installed")
        self._xgr = xgr
        self._tokenizer_info = xgr.TokenizerInfo.deserialize_json(
            self._profile.tokenizer_info_json
        )
        # Serialized COMPILE_OPTIONS describe canonical preparation. Reusing
        # its max_threads here would silently disable this runtime resource
        # setting; changing the artifact itself would invalidate old handles.
        self._compiler = xgr.GrammarCompiler(
            self._tokenizer_info,
            max_threads=self._max_threads,
            cache_enabled=self._rule_cache_enabled,
            # Native policy allocates approximately one third of this total
            # budget to rule entries. The byte entry bypasses its Grammar LRU;
            # our existing eight-context LRU is separate from that byte budget.
            cache_limit_bytes=self._registry.cache_limit_bytes,
        )
        self._contexts: OrderedDict[str, _CompiledContext] = OrderedDict()
        # Context references and LRU order are protected only for short lookups
        # and publication. No file import, native compilation or registry call
        # happens under this lock.
        self._lock = threading.Lock()
        # Keep the previous one-build-at-a-time policy for the native compiler,
        # its rule cache, diagnostics and worker budget. This is not a new form
        # of concurrent native compilation; only completed hits bypass it.
        self._build_lock = threading.Lock()
        # Startup evidence contains only configuration/identity, never schema
        # or token bytes. It verifies the actual engine setting in E2E runs.
        logger.info(
            "Initialized mixed Grammar compiler max_threads=%d cache_enabled=%s profile=%s cache_limit_bytes=%d",
            self._max_threads,
            self._rule_cache_enabled,
            self._profile.profile_id,
            self._registry.cache_limit_bytes,
        )

    @property
    def max_threads(self) -> int:
        """The immutable worker budget used by this native compiler instance."""
        return self._max_threads

    @property
    def rule_cache_enabled(self) -> bool:
        """Whether this instance may reuse native byte-rule cache entries."""
        return self._rule_cache_enabled

    def get_rule_cache_stats(self) -> dict:
        """Explicit diagnostics only; normal requests never call this method."""
        self._registry.assert_binding(self._tokenizer)
        with self._build_lock:
            return parse_json(self._compiler.get_byte_cache_stats())

    def _cached_context(self, handle: str) -> _CompiledContext | None:
        """Return a strong reference; eviction cannot destroy active consumers."""
        with self._lock:
            context = self._contexts.get(handle)
            if context is not None:
                if (
                    context.snapshot.handle != handle
                    or context.snapshot.profile_checksum != self._profile.checksum
                ):
                    raise ValueError("compiled context binding mismatch")
                self._contexts.move_to_end(handle)
            return context

    def compile_handle(self, handle: str) -> xgrammar.CompiledGrammar:
        _handle_checksum(handle)
        self._registry.assert_binding(self._tokenizer)
        if not self._registry.debug_validation:
            context = self._cached_context(handle)
            if context is not None:
                return context.compiled_grammar
        with self._build_lock:
            self._registry.assert_binding(self._tokenizer)
            snapshot = None
            if self._registry.debug_validation:
                # Debug must examine disk even when a compiled result exists.
                snapshot = self._registry.snapshot(self._tokenizer, handle)
            context = self._cached_context(handle)
            if context is not None:
                return context.compiled_grammar
            if snapshot is None:
                snapshot = self._registry.snapshot(self._tokenizer, handle)
            try:
                grammar = self._xgr.Grammar.deserialize_json(snapshot.grammar_json)
                before = (
                    parse_json(self._compiler.get_byte_cache_stats())
                    if self._registry.cache_diagnostics
                    else None
                )
                compiled = self._compiler.compile_optimized_byte_grammar(
                    grammar,
                    snapshot.plan_json,
                    **(
                        {"experimental_unproven": True}
                        if self.experimental_unproven
                        else {}
                    ),
                )
                if before is not None:
                    # Opt-in evidence distinguishes a real native rule hit from
                    # the complete-context LRU branch above. No token bytes,
                    # Grammar contents, or mapping tables enter this log.
                    after = parse_json(self._compiler.get_byte_cache_stats())
                    logger.info(
                        "Mixed Grammar compiled handle=%s rule_cache_stats=%s",
                        handle,
                        canonical_json({"before": before, "after": after}).decode(
                            "utf-8"
                        ),
                    )
            except Exception:
                # A structurally valid input can still fail native compilation.
                # Do not leave it resident after an unsuccessful build.
                self._registry.discard(handle)
                raise
            with self._lock:
                self._contexts[handle] = _CompiledContext(snapshot, grammar, compiled)
                if len(self._contexts) > _MAX_CONTEXTS:
                    self._contexts.popitem(last=False)
            return compiled
