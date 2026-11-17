"""Real XGrammar regressions for the Scheme3 character-budget transport.

The vocabulary is deliberately small and includes individual UTF-8 bytes, so
the same character can be consumed as one token or across several tokens. No
reference cache is copied to the mixed compiler. Production tokenizer assets
and the original 85-case target-vocabulary corpus are covered by the separate
report runner; this suite isolates boundary semantics cheaply.
"""

from __future__ import annotations

import copy
import json
import unittest
from dataclasses import dataclass

import torch
import xgrammar as xgr
from fixtures import profile_tables
from test_task03_grammar import normalized_cache

from mixed_tokenizer.grammar_ir import (
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
)
from mixed_tokenizer.permutation import BytePermutation

PROFILES = ("P0", "P4", "P6", "P10")
TEXT_RULE = 'start: body "!"\nbody[max_chars={budget}]: TEXT\nTEXT: /(\\n|.)*/'
# IDs 0..255 are raw bytes. Remaining entries exercise cached multi-byte and
# multi-character tokens, atomic-token edges, and a distinct EOS control ID.
EXTRA_TOKENS = (
    b"return",
    b"fixed",
    b"fixeda",
    b"ab",
    b"abc",
    b"abc!",
    b"ab!",
    "中".encode(),
    "中文".encode(),
    "已修复".encode(),
    "已修复好".encode(),
    "✅".encode(),
    "🦋".encode(),
    "✅🦋".encode(),
    "✅🦋A".encode(),
    "x\u0301".encode(),
    "x\u0301y".encode(),
    b"<|wide|>",
    b"<eos>",
)
VOCAB = tuple(bytes([byte]) for byte in range(256)) + EXTRA_TOKENS
EOS_ID = len(VOCAB) - 1
VOCAB_SIZE = 320


def token_id(value: str | bytes) -> int:
    return VOCAB.index(value.encode() if isinstance(value, str) else value)


def original_predicate() -> list[int]:
    """Independent native starts-codepoint predicate, including invalid UTF-8.

    This counts codepoint starts, not complete scalar decoding or graphemes.
    Tests must preserve native behavior for every byte rather than substitute
    Python's Unicode decoder, which rejects partial-token byte fragments.
    """
    return [int(byte < 0x80 or byte >= 0xC0) for byte in range(256)]


@dataclass
class BudgetPair:
    native: xgr.CompiledGrammar
    mixed: xgr.CompiledGrammar
    permutation: BytePermutation
    native_info: dict
    mixed_info: dict
    native_grammar: dict
    mixed_grammar: dict
    native_plan: dict
    mixed_plan: dict

    def matchers(self):
        return tuple(
            xgr.GrammarMatcher(compiled, max_rollback_tokens=-1)
            for compiled in (self.native, self.mixed)
        )


def compile_budget_pair(source, profile, *, source_kind="lark", vocab=VOCAB):
    """Run both real compilers, sharing only pre-cache grammar/plan inputs."""
    info = xgr.TokenizerInfo(
        list(vocab),
        vocab_type=xgr.VocabType.RAW,
        vocab_size=max(VOCAB_SIZE, len(vocab)),
        stop_token_ids=[len(vocab) - 1],
    )
    if source_kind == "lark":
        grammar = xgr.Grammar.from_lark(source, tokenizer_info=info)
    elif source_kind == "ebnf":
        grammar = xgr.Grammar.from_ebnf(source)
    else:
        grammar = xgr.Grammar.from_structural_tag(source)
    permutation = BytePermutation(profile_tables()[profile])
    original_compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    prepared = json.loads(
        original_compiler.prepare_byte_grammar(grammar, experimental_unproven=True)
    )
    original_grammar = json.loads(prepared["grammar_json"])
    mixed_grammar = translate_optimized_grammar(
        original_grammar, permutation, experimental_unproven=True
    )
    original_plan = json.loads(prepared["plan_json"])
    mixed_plan = translate_compilation_plan(original_plan, permutation)
    original_info = json.loads(info.serialize_json())
    mixed_info = translate_tokenizer_info(original_info, permutation)
    mixed_info_object = xgr.TokenizerInfo.deserialize_json(json.dumps(mixed_info))
    candidate_compiler = xgr.GrammarCompiler(
        mixed_info_object, max_threads=1, cache_enabled=False
    )
    native = original_compiler.compile_grammar(grammar)
    mixed = candidate_compiler.compile_optimized_byte_grammar(
        xgr.Grammar.deserialize_json(json.dumps(mixed_grammar)),
        json.dumps(mixed_plan),
        experimental_unproven=True,
    )
    return BudgetPair(
        native,
        mixed,
        permutation,
        original_info,
        mixed_info,
        original_grammar,
        mixed_grammar,
        original_plan,
        mixed_plan,
    )


def effective_mask(matcher, width=VOCAB_SIZE):
    mask = xgr.allocate_token_bitmask(1, width)
    needed = matcher.fill_next_token_bitmask(mask)
    # A false return means unrestricted sampling. Compare the actual effective
    # mask rather than uninitialized storage from an unused output buffer.
    if not needed:
        mask.fill_(-1)
    return needed, mask


class CharacterBudgetTests(unittest.TestCase):
    def assert_same_state(self, left, right):
        self.assertEqual(
            (left.is_completed(), left.is_terminated()),
            (right.is_completed(), right.is_terminated()),
        )

    def assert_same_mask(self, left, right, width=VOCAB_SIZE):
        self.assert_same_state(left, right)
        a_needed, a = effective_mask(left, width)
        b_needed, b = effective_mask(right, width)
        self.assertEqual(a_needed, b_needed)
        self.assertTrue(torch.equal(a, b), "full token mask differs")
        return a

    def assert_trace(self, pair, ids, *, accepted=True, complete=True):
        left, right = pair.matchers()
        all_accepted = True
        for current in ids:
            mask = self.assert_same_mask(
                left, right, pair.native.tokenizer_info.vocab_size
            )
            allowed = bool(int(mask[0, current // 32]) & (1 << (current % 32)))
            observed = left.accept_token(current), right.accept_token(current)
            self.assertEqual(observed[0], observed[1])
            # For these native-valid fixtures, mask/accept must agree as well
            # as native/mixed. Equality alone cannot hide an upstream defect.
            self.assertEqual(allowed, observed[0])
            if not observed[0]:
                all_accepted = False
                break
            self.assert_same_state(left, right)
        self.assertEqual(all_accepted, accepted)
        if accepted:
            self.assertEqual(left.is_completed(), complete)
            self.assert_same_mask(left, right, pair.native.tokenizer_info.vocab_size)
            if complete:
                self.assertTrue(left.accept_token(EOS_ID))
                self.assertTrue(right.accept_token(EOS_ID))
                self.assertTrue(left.is_terminated() and right.is_terminated())
        return left, right

    def assert_cache_equal(self, pair):
        self.assertEqual(normalized_cache(pair.native), normalized_cache(pair.mixed))

    def test_character_predicate_all_bytes_and_native_default(self):
        expected = original_predicate()
        starts = [byte for byte, enabled in enumerate(expected) if enabled]
        self.assertEqual(len(starts), 192)
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(TEXT_RULE.format(budget=2), profile)
                compiled_native = json.loads(pair.native.serialize_json())
                compiled_mixed = json.loads(pair.mixed.serialize_json())
                # Absence means the actual native predicate, not an all-zero
                # predicate. A candidate omission is valid only for identity.
                self.assertNotIn("utf8_start_bytes", compiled_native)
                for artifact in (pair.mixed_plan, compiled_mixed):
                    self.assertIn("utf8_start_bytes", artifact)
                    observed = artifact["utf8_start_bytes"]
                    self.assertEqual(
                        observed, [pair.permutation.table[b] for b in starts]
                    )
                    for byte in range(256):
                        self.assertEqual(
                            int(pair.permutation.table[byte] in observed),
                            expected[byte],
                        )
                # No change to the native TokenizerInfo serializer is needed:
                # the compiled character view owns the transported predicate.
                self.assertEqual(set(pair.native_info), set(pair.mixed_info))

    def test_legacy_non_character_compilation_remains_compatible(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair('start: "ok!"', profile)
                self.assertNotIn("utf8_start_bytes", pair.mixed_plan)
                self.assertNotIn(
                    "utf8_start_bytes", json.loads(pair.mixed.serialize_json())
                )
                self.assert_cache_equal(pair)
                self.assert_trace(pair, list(b"ok!"))

    def test_mixed_character_plan_requires_explicit_predicate(self):
        pair = compile_budget_pair(TEXT_RULE.format(budget=2), "P6")
        incomplete = copy.deepcopy(pair.mixed_plan)
        del incomplete["utf8_start_bytes"]
        compiler = xgr.GrammarCompiler(
            pair.mixed.tokenizer_info, max_threads=1, cache_enabled=False
        )
        with self.assertRaisesRegex(
            (ValueError, RuntimeError), "(?i)(utf8|char|predicate)"
        ):
            compiler.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pair.mixed_grammar)),
                json.dumps(incomplete),
                experimental_unproven=True,
            )

    def test_malformed_character_predicate_is_rejected(self):
        pair = compile_budget_pair(TEXT_RULE.format(budget=2), "P6")
        for bad in ([0] * 192, list(range(191)), list(range(191)) + [256]):
            with self.subTest(predicate_tail=bad[-3:]):
                plan = copy.deepcopy(pair.mixed_plan)
                plan["utf8_start_bytes"] = bad
                compiler = xgr.GrammarCompiler(
                    pair.mixed.tokenizer_info, max_threads=1, cache_enabled=False
                )
                with self.assertRaises((ValueError, RuntimeError)):
                    compiler.compile_optimized_byte_grammar(
                        xgr.Grammar.deserialize_json(json.dumps(pair.mixed_grammar)),
                        json.dumps(plan),
                        experimental_unproven=True,
                    )

    def test_minimal_runtime_validation_binds_predicate_to_ascii(self):
        from mixed_tokenizer.grammar_runtime import _validate_plan_fields

        pair = compile_budget_pair(TEXT_RULE.format(budget=2), "P6")
        self.assertEqual(
            _validate_plan_fields(pair.mixed_plan, pair.mixed_grammar), pair.mixed_plan
        )
        malformed = []
        missing = copy.deepcopy(pair.mixed_plan)
        missing.pop("utf8_start_bytes")
        malformed.append(missing)
        for replacement in (
            [0] * 192,
            pair.mixed_plan["utf8_start_bytes"][:-1],
            list(reversed(pair.mixed_plan["utf8_start_bytes"])),
        ):
            value = copy.deepcopy(pair.mixed_plan)
            value["utf8_start_bytes"] = replacement
            malformed.append(value)
        for plan in malformed:
            with (
                self.subTest(predicate=plan.get("utf8_start_bytes", "missing")),
                self.assertRaises(ValueError),
            ):
                _validate_plan_fields(plan, pair.mixed_grammar)
        legacy = compile_budget_pair('start: "ok!"', "P6")
        self.assertEqual(
            _validate_plan_fields(legacy.mixed_plan, legacy.mixed_grammar),
            legacy.mixed_plan,
        )

    def test_ascii_exact_boundary_and_reported_negative_witnesses(self):
        source = 'start: body "!"\nbody[max_chars=5]: /[a-z]*/'
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(source, profile)
                self.assert_cache_equal(pair)
                self.assert_trace(pair, [token_id("fixed"), ord("!")])
                self.assert_trace(pair, [token_id("return"), ord("!")], accepted=False)
                self.assert_trace(
                    pair, [token_id("fixed"), ord("a"), ord("!")], accepted=False
                )
                self.assert_trace(pair, [token_id("fixeda"), ord("!")], accepted=False)
                self.assert_trace(pair, [ord("!")])

    def test_unicode_scalar_boundaries_and_combining_marks(self):
        # These are the CHAR02--04 business boundaries. Combining x + acute
        # is two codepoints even though it is usually displayed as one glyph.
        for text, invalid, budget in (
            ("已修复", "已修复好", 3),
            ("✅🦋", "✅🦋A", 2),
            ("x\u0301", "x\u0301y", 2),
        ):
            for profile in PROFILES:
                with self.subTest(text=text, profile=profile):
                    pair = compile_budget_pair(TEXT_RULE.format(budget=budget), profile)
                    self.assert_cache_equal(pair)
                    self.assert_trace(pair, [token_id(text), ord("!")])
                    self.assert_trace(pair, list(text.encode()) + [ord("!")])
                    self.assert_trace(
                        pair, [token_id(invalid), ord("!")], accepted=False
                    )

    def test_zero_budget_and_empty_body(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(TEXT_RULE.format(budget=0), profile)
                self.assert_cache_equal(pair)
                self.assert_trace(pair, [ord("!")])
                self.assert_trace(pair, [ord("a"), ord("!")], accepted=False)
                self.assert_trace(pair, [token_id("中"), ord("!")], accepted=False)

    def test_structural_tag_character_content_excludes_wrapper(self):
        source = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<summary>",
                "content": {"type": "any_text", "max_chars": 3},
                "end": "</summary>",
            },
        }
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(
                    source, profile, source_kind="structural_tag"
                )
                self.assert_cache_equal(pair)
                # Native TagDispatch closes this budget prematurely if the
                # final scalar is split across tokens. Keep the valid target
                # tokenizer path separate from that native defect below.
                prefix, suffix = list(b"<summary>OK"), list(b"</summary>")
                self.assert_trace(pair, prefix + [token_id("中")] + suffix)
                self.assert_trace(
                    pair, prefix + [token_id("中文")] + suffix, accepted=False
                )

    def test_native_structural_tag_split_scalar_defect_is_preserved(self):
        source = {
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "<summary>",
                "content": {"type": "any_text", "max_chars": 3},
                "end": "</summary>",
            },
        }
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(
                    source, profile, source_kind="structural_tag"
                )
                left, right = pair.matchers()
                for byte in b"<summary>OK\xe4":
                    self.assert_same_mask(left, right)
                    self.assertTrue(
                        left.accept_token(byte) and right.accept_token(byte)
                    )
                mask = self.assert_same_mask(left, right)
                continuation = 0xB8
                self.assertFalse(
                    int(mask[0, continuation // 32]) & (1 << (continuation % 32))
                )
                self.assertFalse(left.accept_token(continuation))
                self.assertFalse(right.accept_token(continuation))

    def test_split_codepoint_rollback_fork_reset_and_roundtrip(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(TEXT_RULE.format(budget=1), profile)
                left, right = pair.matchers()
                for byte in "中".encode()[:2]:
                    self.assert_same_mask(left, right)
                    self.assertTrue(
                        left.accept_token(byte) and right.accept_token(byte)
                    )
                forked_left, forked_right = left.fork(), right.fork()
                last = "中".encode()[-1]
                for a, b in ((left, right), (forked_left, forked_right)):
                    self.assert_same_mask(a, b)
                    self.assertTrue(a.accept_token(last) and b.accept_token(last))
                    boundary = self.assert_same_mask(a, b).clone()
                    a.rollback(1)
                    b.rollback(1)
                    self.assert_same_mask(a, b)
                    self.assertTrue(a.accept_token(last) and b.accept_token(last))
                    self.assertTrue(torch.equal(boundary, self.assert_same_mask(a, b)))
                    a.reset()
                    b.reset()
                    self.assert_same_mask(a, b)
                # Reconstruct both TI and CompiledGrammar. The new predicate
                # must survive both serializers; cached equality is not enough.
                restored = []
                for compiled in (pair.native, pair.mixed):
                    ti = xgr.TokenizerInfo.deserialize_json(
                        compiled.tokenizer_info.serialize_json()
                    )
                    restored.append(
                        xgr.CompiledGrammar.deserialize_json(
                            compiled.serialize_json(), ti
                        )
                    )
                roundtripped = copy.copy(pair)
                roundtripped.native, roundtripped.mixed = restored
                self.assert_trace(roundtripped, list("中!".encode()))
                self.assert_trace(roundtripped, list("中a!".encode()), accepted=False)

    def test_nested_and_repeated_budget_entry_points(self):
        cases = (
            (
                'start: outer "!"\nouter[max_chars=3]: "x" inner\ninner[max_chars=5]: TEXT\nTEXT: /(\\n|.)*/',
                "xab!",
                "xabc!",
            ),
            (
                'start: item ":" item "!"\nitem[max_chars=2]: /[a-z]*/',
                "ab:ab!",
                "ab:abc!",
            ),
        )
        for source, valid, invalid in cases:
            for profile in PROFILES:
                with self.subTest(profile=profile, valid=valid):
                    pair = compile_budget_pair(source, profile)
                    self.assert_cache_equal(pair)
                    self.assert_trace(pair, list(valid.encode()))
                    self.assert_trace(pair, list(invalid.encode()), accepted=False)

    def test_token_budget_only_and_joint_budget(self):
        for profile in PROFILES:
            for attributes in ("max_tokens=2", "max_tokens=2, max_chars=3"):
                with self.subTest(profile=profile, attributes=attributes):
                    source = (
                        f'start: body "!"\nbody[{attributes}]: TEXT\nTEXT: /(\\n|.)*/'
                    )
                    pair = compile_budget_pair(source, profile)
                    self.assert_cache_equal(pair)
                    self.assert_trace(pair, [token_id("ab"), ord("a"), ord("!")])
                    self.assert_trace(
                        pair, [ord("a"), ord("a"), ord("a"), ord("!")], accepted=False
                    )
                    self.assert_trace(
                        pair,
                        [token_id("ab"), token_id("ab"), ord("!")],
                        accepted=attributes == "max_tokens=2",
                    )

    def test_atomic_token_keeps_native_character_accounting(self):
        wide = token_id("<|wide|>")
        source = f'root ::= body "!"\nbody[max_chars=1] ::= Token({wide})'
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(source, profile, source_kind="ebnf")
                self.assert_cache_equal(pair)
                # Its visible spelling is eight characters, but Token(id) is
                # an atomic control edge. Preserve native best-effort semantics.
                self.assert_trace(pair, [wide, ord("!")])

    def test_dense_accepted_bitset_at_character_boundary(self):
        # Interleaved allowed/rejected tokens force the native dense-bitset
        # cache representation. A count fix must work for that fast path too.
        accepted = [chr(0x1000 + index) for index in range(1024)]
        rejected = [chr(0x2000 + index) for index in range(1024)]
        vocab = tuple(
            value.encode() for pair in zip(accepted, rejected) for value in pair
        )
        vocab += (b"!", b"<eos>")
        source = (
            f'start: body "!"\nbody[max_chars=1]: /[{accepted[0]}-{accepted[-1]}]*/'
        )
        for profile in ("P4", "P6"):
            with self.subTest(profile=profile):
                pair = compile_budget_pair(source, profile, vocab=vocab)
                self.assert_cache_equal(pair)
                left, right = pair.matchers()
                mask = self.assert_same_mask(left, right, len(vocab))
                actual = [
                    tid
                    for tid in range(len(vocab))
                    if int(mask[0, tid // 32]) & (1 << (tid % 32))
                ]
                self.assertEqual(actual, list(range(0, 2048, 2)) + [2048])

    def test_accept_string_failure_is_transactional(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                pair = compile_budget_pair(TEXT_RULE.format(budget=2), profile)
                left, right = pair.matchers()
                invalid, valid = "中文a!".encode(), "中文!".encode()
                self.assertFalse(left.accept_string(invalid))
                self.assertFalse(right.accept_string(pair.permutation.apply(invalid)))
                self.assert_same_mask(left, right)
                self.assertTrue(left.accept_string(valid))
                self.assertTrue(right.accept_string(pair.permutation.apply(valid)))
                self.assert_same_state(left, right)
                self.assertTrue(left.is_completed())


if __name__ == "__main__":
    unittest.main(verbosity=2)
