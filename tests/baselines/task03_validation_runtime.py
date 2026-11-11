"""Import immutable scheme-3 byte grammars into the normal XGrammar backend.

Only the prepared, permuted Grammar and its compiler-observation plan cross this
boundary.  This module never reads the original schema, byte permutation, or a
reference CompiledGrammar.  SHA-256 is an integrity/binding mechanism, not a
signature; artifact publication remains a trusted deployment operation.
"""

# Payload type errors are invalid protocol values; vLLM reports these as 400s.
# ruff: noqa: TRY004

from __future__ import annotations

import hmac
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
    layout_digest,
    validate_optimized_grammar,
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


def _read_envelope(path: Path, *, no_follow: bool = False) -> tuple[dict, str]:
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
    envelope = require_keys(parse_json(raw), {"payload", "sha256"}, "grammar envelope")
    payload = envelope["payload"]
    if not isinstance(payload, dict):
        raise ValueError("invalid grammar payload")
    checksum = digest_json(payload)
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


def _validate_tokenizer_info(ti: object, mixed: MixedTokenizer) -> dict:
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
            if mixed.vocab_bytes.get(token_id) != raw:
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
    tokenizer_info: dict
    tokenizer_info_json: str


def _load_profile(tokenizer: Any) -> _Profile:
    mixed = _mixed_tokenizer(tokenizer)
    payload, checksum = _read_envelope(_profile_path(tokenizer))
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
            "mixed grammar requires one compiler thread and native cache disabled"
        )
    if options != COMPILE_OPTIONS:
        raise ValueError("unsupported compile options")
    ti = _validate_tokenizer_info(payload["tokenizer_info"], mixed)
    actual_layout = layout_digest(ti)
    _same_digest(payload["tokenizer_layout_digest"], actual_layout, "tokenizer layout")
    return _Profile(
        checksum,
        mixed.profile_id,
        actual_layout,
        digest_json(options),
        width,
        ti,
        canonical_json(ti).decode("ascii"),
    )


def _handle_path(handle: object) -> tuple[Path, str]:
    if not isinstance(handle, str) or not handle.startswith("mgram_"):
        raise ValueError("invalid serialized grammar handle")
    checksum = require_sha256(handle[6:], "serialized grammar handle")
    directory = os.environ.get("MIXED_GRAMMAR_DIRECTORY")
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


def _scanable_states(grammar: dict) -> set[tuple[int, int]]:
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
                if minimum >= 0:
                    result.add((rule_id, state))
                if target not in seen:
                    pending.append(target)
    return result


def _validate_plan(plan: object, grammar: dict, profile: _Profile) -> dict:
    plan = require_keys(plan, _PLAN_KEYS, "byte compilation plan")
    if plan["format"] != "xgrammar-mixed-byte-plan-v1":
        raise ValueError("unsupported byte compilation plan format")
    width = require_int(plan["vocab_size"], "plan vocabulary width", 1 << 24)
    ti = profile.tokenizer_info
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

    expected_states = _scanable_states(grammar)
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
        if not ranges:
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


def _load_grammar(handle: str, profile: _Profile) -> tuple[dict, dict]:
    path, expected_checksum = _handle_path(handle)
    payload, checksum = _read_envelope(path, no_follow=True)
    _same_digest(checksum, expected_checksum, "serialized grammar handle")
    require_keys(payload, _GRAMMAR_KEYS, "mixed grammar payload")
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
        capability["mode"] != "fsm-r3-strict-v1"
        or capability["semantic_gate"] != "passed"
        or type(capability["max_threads"]) is not int
        or capability["max_threads"] != 1
        or capability["cache_enabled"] is not False
    ):
        raise ValueError(
            "mixed grammar is not prepared for the strict serving capability"
        )
    grammar = payload["grammar_json"]
    try:
        validate_optimized_grammar(grammar)
        plan = _validate_plan(payload["plan_json"], grammar, profile)
    except (TypeError, IndexError, KeyError, OverflowError, RecursionError):
        raise ValueError(
            "invalid mixed Grammar or compilation plan structure"
        ) from None
    return grammar, plan


def validate_mixed_handle(tokenizer: Any, handle: str) -> None:
    """Validate a prepared request artifact without invoking any compiler.

    vLLM calls this before scheduling. Every call reads current file snapshots;
    a changed file cannot be accepted based only on a previously seen filename.
    The compiler repeats these checks across the asynchronous queue boundary.
    """
    _load_grammar(handle, _load_profile(tokenizer))


@dataclass(frozen=True)
class _CompiledContext:
    grammar: xgrammar.Grammar
    plan_json: str
    compiled_grammar: xgrammar.CompiledGrammar


class MixedGrammarCompiler:
    """Compile trusted prepared artifacts; create no request-local Matcher.

    Full immutable compilation contexts may be reused, but the vLLM backend
    still creates a fresh Matcher for each request. The lock serializes the
    non-threaded native compiler and publishes a context only after success.
    """

    def __init__(self, tokenizer: Any, vocab_size: int) -> None:
        import xgrammar as xgr

        self._tokenizer = tokenizer
        self._profile = _load_profile(tokenizer)
        require_int(vocab_size, "engine vocabulary width", 1 << 24)
        if vocab_size != self._profile.vocab_size:
            raise ValueError("engine vocabulary width differs from grammar profile")
        if not hasattr(xgr.GrammarCompiler, "compile_optimized_byte_grammar"):
            raise RuntimeError(
                "the scheme-3 XGrammar compiler adapter is not installed"
            )
        self._xgr = xgr
        self._tokenizer_info = xgr.TokenizerInfo.deserialize_json(
            self._profile.tokenizer_info_json
        )
        self._compiler = xgr.GrammarCompiler(self._tokenizer_info, **COMPILE_OPTIONS)
        self._contexts: OrderedDict[str, _CompiledContext] = OrderedDict()
        self._lock = threading.Lock()

    def compile_handle(self, handle: str) -> xgrammar.CompiledGrammar:
        with self._lock:
            # Freeze the service's profile. A profile rotation requires a new
            # compiler instance instead of mutating live requests in place.
            _, current_checksum = _read_envelope(_profile_path(self._tokenizer))
            _same_digest(
                current_checksum, self._profile.checksum, "active grammar profile"
            )
            grammar_dict, plan_dict = _load_grammar(handle, self._profile)
            context = self._contexts.get(handle)
            if context is not None:
                self._contexts.move_to_end(handle)
                return context.compiled_grammar
            grammar = self._xgr.Grammar.deserialize_json(
                canonical_json(grammar_dict).decode("ascii")
            )
            plan_json = canonical_json(plan_dict).decode("ascii")
            compiled = self._compiler.compile_optimized_byte_grammar(grammar, plan_json)
            # Preserve the complete input context with the compiled result. No
            # partially constructed state or failed result enters the LRU.
            self._contexts[handle] = _CompiledContext(grammar, plan_json, compiled)
            if len(self._contexts) > _MAX_CONTEXTS:
                self._contexts.popitem(last=False)
            return compiled
