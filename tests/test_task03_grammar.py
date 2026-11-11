"""T03 R3 compiler tests and reusable native/candidate comparison helpers.

These tests call the real, patched XGrammar library. They deliberately fail if
the T03 entry points are missing; an import failure is not a passing mock test.
No model weights or target tokenizer files are needed by the unittest suite.
The companion runner adds the approved full-target-vocabulary S3 matrix.
"""

from __future__ import annotations

import copy
import hashlib
import json
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fixtures import SHA256Stream
from task03_fixtures import (
    PROFILE_IDS,
    CompilerFixture,
    compiler_fixture,
    fixed_compile_options,
    grammar_fixture,
    semantic_oracle,
)

from mixed_tokenizer.grammar_ir import (
    mapped_ranges,
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
    validate_optimized_grammar,
)
from mixed_tokenizer.permutation import BytePermutation


def backend():
    """Import lazily so --help/report failures work without a working build."""
    import xgrammar as xgr

    required = (
        "prepare_byte_grammar",
        "compile_optimized_byte_grammar",
        "inspect_compilation",
    )
    missing = [name for name in required if not hasattr(xgr.GrammarCompiler, name)]
    if missing:
        raise RuntimeError(f"T03 XGrammar build missing APIs: {missing}")
    return xgr


def source_grammar(fixture_id: str):
    """Run the actual semantic frontend using the frozen S3 options."""
    xgr = backend()
    fixture = grammar_fixture(fixture_id)
    if fixture["format"] == "ebnf":
        return xgr.Grammar.from_ebnf(fixture["source"])
    if fixture["format"] == "regex":
        return xgr.Grammar.from_regex(fixture["source"], print_converted_ebnf=False)
    options = fixed_compile_options()
    return xgr.Grammar.from_json_schema(
        json.dumps(fixture["source"], ensure_ascii=False),
        **{
            key: options[key]
            for key in (
                "any_whitespace",
                "indent",
                "separators",
                "strict_mode",
                "max_whitespace_cnt",
                "print_converted_ebnf",
                "any_order",
            )
        },
    )


def native_compiler(tokenizer_info):
    return backend().GrammarCompiler(tokenizer_info, max_threads=1, cache_enabled=False)


def make_toy_tokenizer(fixture: CompilerFixture):
    return backend().TokenizerInfo(
        list(fixture.raw_vocab),
        vocab_type=backend().VocabType.RAW,
        vocab_size=fixture.vocab_size,
        stop_token_ids=list(fixture.stop_token_ids),
    )


def normalized_cache(compiled) -> list:
    """Compare actual token caches by ParserState, independent of map ordering.

    The outer unordered-map serialization can vary. Every field of each mask
    (including storage choice and uncertain indices) remains in the equality
    comparison. Grammar byte fields are checked by conjugacy, not raw equality.
    """
    cache = json.loads(compiled.serialize_json())["adaptive_token_mask_cache"]
    if isinstance(cache, dict):
        return sorted(cache.items(), key=lambda row: row[0])
    return sorted(cache, key=lambda row: json.dumps(row[0], sort_keys=True))


def first_difference(left, right, path="$") -> str:
    """Small, deterministic failure localization without dumping token assets."""
    if type(left) is not type(right):
        return f"{path}: type {type(left).__name__} != {type(right).__name__}"
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return f"{path}: keys differ"
        for key in sorted(left):
            if left[key] != right[key]:
                return first_difference(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, list):
        if len(left) != len(right):
            return f"{path}: length {len(left)} != {len(right)}"
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            if a != b:
                return first_difference(a, b, f"{path}[{index}]")
    return f"{path}: {str(left)[:120]} != {str(right)[:120]}"


def graph_conjugacy(original: dict, mixed: dict, permutation: BytePermutation) -> int:
    """Check every original edge group against all 256 byte labels.

    Splitting one range is legitimate. Moving it across another edge group is
    not: the ordered groups and epsilon/rule/repeat transitions are preserved.
    """
    comparisons = 0
    original_graphs = [entry[0][0] for entry in original["per_rule_fsms"]]
    mixed_graphs = [entry[0][0] for entry in mixed["per_rule_fsms"]]
    if original["complete_fsm"] is not None:
        original_graphs.append(original["complete_fsm"])
        mixed_graphs.append(mixed["complete_fsm"])
    for left, right in zip(original_graphs, mixed_graphs, strict=True):
        if left["edge_aux_data"] != right["edge_aux_data"]:
            raise AssertionError("non-byte FSM metadata changed")
        lp, rp = left["edges"]["indptr_"], right["edges"]["indptr_"]
        if len(lp) != len(rp):
            raise AssertionError("FSM state count changed")
        for state in range(len(lp) - 1):
            actual = right["edges"]["data_"][rp[state] : rp[state + 1]]
            position = 0
            for lo, hi, target in left["edges"]["data_"][lp[state] : lp[state + 1]]:
                if lo < 0:
                    expected = [[lo, hi, target]]
                else:
                    # Derive the image as a set, independently of mapped_ranges.
                    image = {permutation.table[value] for value in range(lo, hi + 1)}
                    size = len(mapped_ranges(lo, hi, permutation))
                    observed = actual[position : position + size]
                    if any(row[2] != target for row in observed):
                        raise AssertionError("FSM edge target/order changed")
                    for byte in range(256):
                        found = any(a <= byte <= b for a, b, _ in observed)
                        if found != (byte in image):
                            raise AssertionError(f"edge image mismatch at byte {byte}")
                    comparisons += 256
                    expected = [
                        [a, b, target] for a, b in mapped_ranges(lo, hi, permutation)
                    ]
                if actual[position : position + len(expected)] != expected:
                    raise AssertionError("FSM ordered edge groups changed")
                position += len(expected)
            if position != len(actual):
                raise AssertionError("unexpected extra FSM edges")
    return comparisons


@dataclass
class Pair:
    """A native reference and a separately rebuilt mixed compiler artifact."""

    native: Any
    mixed: Any
    original_grammar: dict
    mixed_grammar: dict
    original_plan: dict
    mixed_plan: dict
    original_ti: dict
    mixed_ti: dict
    permutation: BytePermutation
    native_trace: list = field(default_factory=list)
    mixed_trace: list = field(default_factory=list)
    edge_byte_checks: int = 0

    @property
    def vocab_size(self) -> int:
        return self.original_ti["vocab_size"]

    def matchers(self, history=()):
        xgr = backend()
        left = xgr.GrammarMatcher(self.native, max_rollback_tokens=-1)
        right = xgr.GrammarMatcher(self.mixed, max_rollback_tokens=-1)
        for token_id in history:
            accepted = left.accept_token(token_id), right.accept_token(token_id)
            if accepted != (True, True):
                raise AssertionError(f"replay rejected ID {token_id}: {accepted}")
        return left, right

    def original_bytes(self, history) -> bytes:
        stop_ids = set(self.original_ti["stop_token_ids"])
        return b"".join(
            self.original_ti["decoded_vocab"][token_id].encode("latin-1")
            for token_id in history
            if token_id not in stop_ids
        )

    def archive(self, directory: Path) -> dict[str, str]:
        """Save real intermediate objects, not hand-drawn surrogate JSON."""
        directory.mkdir(parents=True, exist_ok=True)
        result = {}
        for name, value in (
            ("grammar.original.json", self.original_grammar),
            ("grammar.mixed.json", self.mixed_grammar),
            ("plan.original.json", self.original_plan),
            ("plan.mixed.json", self.mixed_plan),
            ("trace.native.json", self.native_trace),
            ("trace.mixed.json", self.mixed_trace),
        ):
            path = directory / name
            path.write_text(
                json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
            )
            result[name] = str(path.resolve())
        return result


def compile_pair(
    grammar, tokenizer_info, permutation, *, inspect=True, artifact_dir=None
) -> Pair:
    """A is normal compile; B receives only mixed optimized IR + mixed plan.

    No A cache, A mask or A CompiledGrammar is passed to the B compiler. Native
    prepare exports pre-cache decisions required by the reviewed R3 contract.
    """
    xgr = backend()
    compiler_a = native_compiler(tokenizer_info)
    prepared = json.loads(compiler_a.prepare_byte_grammar(grammar))
    original_grammar = json.loads(prepared["grammar_json"])
    original_plan = json.loads(prepared["plan_json"])
    original_ti = json.loads(tokenizer_info.serialize_json())
    mixed_grammar = translate_optimized_grammar(original_grammar, permutation)
    mixed_plan = translate_compilation_plan(original_plan, permutation)
    mixed_ti = translate_tokenizer_info(original_ti, permutation)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        for name, value in (
            ("grammar.original.json", original_grammar),
            ("grammar.mixed.json", mixed_grammar),
            ("plan.original.json", original_plan),
            ("plan.mixed.json", mixed_plan),
        ):
            (artifact_dir / name).write_text(
                json.dumps(value, ensure_ascii=True, indent=2) + "\n", encoding="utf-8"
            )
    validate_optimized_grammar(mixed_grammar)
    mixed_grammar_handle = xgr.Grammar.deserialize_json(json.dumps(mixed_grammar))
    mixed_ti_handle = xgr.TokenizerInfo.deserialize_json(json.dumps(mixed_ti))
    compiler_b = native_compiler(mixed_ti_handle)
    native = compiler_a.compile_grammar(grammar)
    mixed = compiler_b.compile_optimized_byte_grammar(
        mixed_grammar_handle, json.dumps(mixed_plan)
    )
    native_cache, mixed_cache = normalized_cache(native), normalized_cache(mixed)
    if native_cache != mixed_cache:
        if artifact_dir is not None:
            for name, value in (
                ("cache.native.json", native_cache),
                ("cache.mixed.json", mixed_cache),
            ):
                (artifact_dir / name).write_text(json.dumps(value, indent=2) + "\n")
        raise AssertionError(
            "native/mixed classification cache differs: "
            + first_difference(native_cache, mixed_cache)
        )
    native_trace, mixed_trace = [], []
    if inspect:
        left = json.loads(compiler_a.inspect_compilation(grammar))
        right = json.loads(
            compiler_b.inspect_compilation(mixed_grammar_handle, json.dumps(mixed_plan))
        )
        native_trace, mixed_trace = left["trace"], right["trace"]
        if artifact_dir is not None:
            for name, value in (
                ("trace.native.json", native_trace),
                ("trace.mixed.json", mixed_trace),
            ):
                (artifact_dir / name).write_text(json.dumps(value, indent=2) + "\n")
        if native_trace != mixed_trace:
            raise AssertionError(
                "native/mixed compilation branch trace differs: "
                + first_difference(native_trace, mixed_trace)
            )
        # The diagnostic build must agree with the non-diagnostic build.
        for actual, exported, ti in (
            (native, left["compiled_grammar_json"], tokenizer_info),
            (mixed, right["compiled_grammar_json"], mixed_ti_handle),
        ):
            inspected = xgr.CompiledGrammar.deserialize_json(exported, ti)
            if normalized_cache(actual) != normalized_cache(inspected):
                raise AssertionError("inspect_compilation changed the compiled cache")
    edge_checks = graph_conjugacy(original_grammar, mixed_grammar, permutation)
    if original_plan["sorted_token_ids"] != mixed_plan["sorted_token_ids"]:
        raise AssertionError("reference sigma changed")
    if (
        original_plan["trie_subtree_nodes_range"]
        != mixed_plan["trie_subtree_nodes_range"]
    ):
        raise AssertionError("reference trie changed")
    if original_plan["intervals"] != mixed_plan["intervals"]:
        raise AssertionError("candidate interval events changed")
    if set(mixed_plan["ascii_bytes"]) != {permutation.table[b] for b in range(128)}:
        raise AssertionError("profile ASCII predicate changed")
    return Pair(
        native,
        mixed,
        original_grammar,
        mixed_grammar,
        original_plan,
        mixed_plan,
        original_ti,
        mixed_ti,
        permutation,
        native_trace,
        mixed_trace,
        edge_checks,
    )


@dataclass
class CheckCounts:
    full_masks: int = 0
    mask_words: int = 0
    accept_trials: int = 0
    semantic_prefix_checks: int = 0
    semantic_value_checks: int = 0
    known_native_semantic_conflicts: int = 0


def compare_state(left, right) -> None:
    if (left.is_completed(), left.is_terminated()) != (
        right.is_completed(),
        right.is_terminated(),
    ):
        raise AssertionError("Matcher completion/termination differs")


def full_mask(
    pair: Pair, matchers, counts: CheckCounts | None = None
) -> tuple[list[int], dict]:
    """Compare every machine word; a hash is only an archival convenience."""
    import torch

    left, right = matchers
    compare_state(left, right)
    if left.is_terminated():
        raise ValueError("a terminated matcher must be rolled back/reset before fill")
    masks = [backend().allocate_token_bitmask(1, pair.vocab_size) for _ in range(2)]
    needs = [
        matcher.fill_next_token_bitmask(mask) for matcher, mask in zip(matchers, masks)
    ]
    if needs[0] != needs[1] or not torch.equal(masks[0], masks[1]):
        first = torch.nonzero(masks[0] != masks[1]).tolist()[:1]
        raise AssertionError(
            f"full token mask differs; first word={first}, apply={needs}"
        )
    import numpy as np

    words = masks[0].numpy().view("uint32").reshape(-1)
    bits = np.unpackbits(
        words.astype("<u4", copy=False).view("uint8"), bitorder="little"
    )
    allowed = np.flatnonzero(bits[: pair.vocab_size]).tolist()
    if counts is not None:
        counts.full_masks += 1
        counts.mask_words += len(words)
    return allowed, {
        "sha256": hashlib.sha256(masks[0].numpy().tobytes()).hexdigest(),
        "words_compared": len(words),
        "need_apply": needs[0],
        "completed": left.is_completed(),
        "terminated": left.is_terminated(),
    }


def check_semantics(pair, fixture_id, history, matcher, counts=None):
    """Independent intended-language checks, separately from compatibility."""
    observation = semantic_oracle(fixture_id, pair.original_bytes(history))
    if observation.prefix_possible is not None:
        if counts:
            counts.semantic_prefix_checks += 1
        if not observation.prefix_possible:
            raise AssertionError(
                f"accepted ID history violates independent prefix oracle: {history}"
            )
    if matcher.is_completed() or matcher.is_terminated():
        if counts:
            counts.semantic_value_checks += 1
        if not observation.complete_member:
            if fixture_id == "F15":
                # T03 execution discovered that the pinned native converter
                # ignores min/maxLength when pattern is present. Keep testing
                # compatibility without laundering this as semantic success.
                if counts:
                    counts.known_native_semantic_conflicts += 1
                return observation
            raise AssertionError(
                f"completed history violates independent schema: {history}"
            )
    return observation


def isolated_trial(pair, history, token_ids, counts=None) -> tuple[bool, ...]:
    """Failed accept is discarded; it can never corrupt the next trial."""
    matchers = pair.matchers(history)
    observations = []
    for token_id in token_ids:
        result = tuple(matcher.accept_token(token_id) for matcher in matchers)
        if counts:
            counts.accept_trials += 1
        if result[0] != result[1]:
            raise AssertionError(
                f"accept_token differs at {history} + {token_id}: {result}"
            )
        observations.append(result[0])
        compare_state(*matchers)
        if not result[0] or matchers[0].is_terminated():
            break
    return tuple(observations)


def generated_sources() -> list[dict]:
    """Exact S3-R3-G seed/draw order; 32 infinite + 32 bounded languages."""
    result = []
    for family in ("U", "B"):
        seen = set()
        for index in range(4096):
            stream = SHA256Stream(f"S3-R3-G/{family}/{index}")

            def core(depth, stream=stream):
                kind = 0 if depth == 3 else stream.draw(3)
                if kind == 0:
                    return json.dumps(
                        ("a", "ab", "ac", "é", "中", "😀")[stream.draw(6)],
                        ensure_ascii=False,
                    )
                left, right = core(depth + 1), core(depth + 1)
                return f"({left}{' | ' if kind == 1 else ' '}{right})"

            expression = core(0)
            if family == "U":
                source = f'root ::= ({expression})* "d"\n'
            else:
                minimum = stream.draw(3)
                maximum = minimum + stream.draw(4 - minimum)
                source = f"root ::= ({expression}){{{minimum},{maximum}}}\n"
            if source not in seen:
                seen.add(source)
                result.append({"family": family, "seed_index": index, "source": source})
            if len(seen) == 32:
                break
        if len(seen) != 32:
            raise AssertionError("generated source quota not reached")
    return result


def generated_nfas() -> list[dict]:
    """Independent frozen byte-NFA recipe; not claimed as native frontend IR."""
    result = []
    for index in range(64):
        stream = SHA256Stream(f"S3-R3-FSM/{index}")
        size = 2 + stream.draw(15)
        edges = [[q, q + 1, [0x61]] for q in range(size - 1)]
        edges.append([1, 1, [0x62]])
        for state in range(size):
            for _ in range(stream.draw(4)):
                target, label_size = stream.draw(size), 1 + stream.draw(4)
                remaining, labels = list(range(256)), []
                for _ in range(label_size):
                    labels.append(remaining.pop(stream.draw(len(remaining))))
                edges.append([state, target, sorted(labels)])
        extra = 0
        if index % 4 == 0:
            edges.append([0, 1, None])
        elif index % 4 == 1:
            edges.append([size, size, [0x63]])
            extra = 1
        elif index % 4 == 2:
            edges.extend([[0, size, [0x63]], [size, size, [0x64]]])
            extra = 1
        else:
            edges.extend([[0, 0, [0x65, 0x66]], [0, 1, [0x65, 0x66]]])
        result.append(
            {"states": size + extra, "start": 0, "ends": [size - 1], "edges": edges}
        )
    return result


class T03GrammarTests(unittest.TestCase):
    """Small, real-compiler witnesses for each of the four required hooks."""

    def test_toy_main_all_profiles(self):
        for profile in PROFILE_IDS:
            with self.subTest(profile=profile):
                fixture = compiler_fixture("C_MAIN", profile_id=profile)
                pair = compile_pair(
                    backend().Grammar.from_ebnf(fixture.ebnf),
                    make_toy_tokenizer(fixture),
                    fixture.permutation,
                )
                self.assertEqual(
                    pair.original_plan["sorted_token_ids"],
                    list(fixture.ordinary_sigma_ids),
                )
                expected = {(): [0, 1, 3], (0,): [2], (0, 2): [5], (1,): [5], (3,): [5]}
                for history, allowed in expected.items():
                    self.assertEqual(
                        full_mask(pair, pair.matchers(history))[0], allowed
                    )
                terminal = pair.matchers((1, 5))
                self.assertTrue(terminal[0].is_terminated())
                for matcher in terminal:
                    matcher.rollback(1)
                self.assertEqual(full_mask(pair, terminal)[0], [5])
                for matcher in terminal:
                    matcher.reset()
                self.assertEqual(full_mask(pair, terminal)[0], [0, 1, 3])

    def test_candidate_intervals_keep_empty_ranges(self):
        for profile in PROFILE_IDS:
            with self.subTest(profile=profile):
                fixture = compiler_fixture("C_PLAN", profile_id=profile)
                pair = compile_pair(
                    backend().Grammar.from_ebnf(fixture.ebnf),
                    make_toy_tokenizer(fixture),
                    fixture.permutation,
                )
                root_id = pair.original_grammar["root_rule_id"]
                self.assertTrue(
                    any(
                        row["rule_id"] == root_id
                        and row["ranges"] == [[0, 2], [3, 3], [4, 4]]
                        and row["possible_token_num"] == 2
                        for row in pair.native_trace
                    )
                )
                self.assertEqual(full_mask(pair, pair.matchers())[0], [0, 1])

    def test_threshold_branch_events(self):
        for n in (998, 999, 1000):
            for profile in PROFILE_IDS:
                with self.subTest(n=n, profile=profile):
                    fixture = compiler_fixture(
                        "C_THRESHOLD", threshold_n=n, profile_id=profile
                    )
                    pair = compile_pair(
                        backend().Grammar.from_ebnf(fixture.ebnf),
                        make_toy_tokenizer(fixture),
                        fixture.permutation,
                    )
                    root_id = pair.original_grammar["root_rule_id"]
                    row = next(
                        row
                        for row in pair.native_trace
                        if row["rule_id"] == root_id
                        and row["ranges"] == [[0, 2], [n + 2, n + 2], [n + 2, n + 2]]
                    )
                    self.assertEqual(row["possible_token_num"], 2)
                    self.assertEqual(row["fill_reject_initial"], n < 1000)
                    self.assertEqual(row["fill_reject_final"], n == 998)
                    self.assertEqual(full_mask(pair, pair.matchers())[0], [0])

    def test_profile_ascii_branch(self):
        for profile in PROFILE_IDS:
            with self.subTest(profile=profile):
                fixture = compiler_fixture("C_ASCII", profile_id=profile)
                pair = compile_pair(
                    backend().Grammar.from_ebnf(fixture.ebnf),
                    make_toy_tokenizer(fixture),
                    fixture.permutation,
                )
                self.assertTrue(
                    any(row["fast_accepted_indices"] for row in pair.native_trace)
                )
                self.assertEqual(full_mask(pair, pair.matchers())[0], [0, 1, 3])
                self.assertEqual(
                    full_mask(pair, pair.matchers((0, 1, 0)))[0], [0, 1, 3]
                )

    def test_native_lookahead_query_observer(self):
        for case in range(5):
            for profile in PROFILE_IDS:
                with self.subTest(case=case, profile=profile):
                    fixture = compiler_fixture(
                        "C_OBSERVER", observer_case=case, profile_id=profile
                    )
                    pair = compile_pair(
                        backend().Grammar.from_ebnf(fixture.ebnf),
                        make_toy_tokenizer(fixture),
                        fixture.permutation,
                    )
                    self.assertEqual(
                        pair.original_plan["sorted_token_ids"],
                        list(fixture.ordinary_sigma_ids),
                    )
                    target_index = pair.original_plan["sorted_token_ids"].index(
                        fixture.expected["target_id"]
                    )
                    expected = [
                        target_index,
                        *[int(x) for x in fixture.expected["lookahead_result"]],
                    ]
                    probes = [
                        probe
                        for row in pair.native_trace
                        for probe in row["lookahead_probes"]
                    ]
                    self.assertIn(
                        expected,
                        probes,
                        "native optimizer must produce the reviewed lookahead witness",
                    )
                    full_mask(pair, pair.matchers())

    def test_ir_rejects_unknown_format_and_token_edges(self):
        fixture = compiler_fixture("C_MAIN")
        pair = compile_pair(
            backend().Grammar.from_ebnf(fixture.ebnf),
            make_toy_tokenizer(fixture),
            fixture.permutation,
        )
        invalid = copy.deepcopy(pair.mixed_grammar)
        invalid["__VERSION__"] = "unknown"
        with self.assertRaises(ValueError):
            validate_optimized_grammar(invalid)
        invalid = copy.deepcopy(pair.mixed_grammar)
        invalid["per_rule_fsms"][0][0][0]["edges"]["data_"][0][0] = -3
        with self.assertRaises(ValueError):
            validate_optimized_grammar(invalid)

    def test_semantic_oracle_is_independent_and_detects_defects(self):
        self.assertFalse(semantic_oracle("F13", b"ba").prefix_possible)
        self.assertTrue(semantic_oracle("F14", b"\r\r\n").complete_member)
        self.assertTrue(semantic_oracle("F05", b"abacd").complete_member)
        self.assertFalse(semantic_oracle("F05", b"abacx").prefix_possible)
        self.assertTrue(semantic_oracle("F08", b"[1.0]").complete_member)
        self.assertFalse(semantic_oracle("F08", b"[true]").complete_member)
        self.assertEqual(len(generated_sources()), 64)
        self.assertEqual(len(generated_nfas()), 64)


if __name__ == "__main__":
    unittest.main()
