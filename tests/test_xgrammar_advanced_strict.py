"""Fast native/mixed regressions for advanced strict XGrammar transport."""
from __future__ import annotations

import copy
import json
import unittest

import torch
import xgrammar as xgr
from fixtures import profile_tables

from mixed_tokenizer.grammar_ir import (
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
)
from mixed_tokenizer.permutation import BytePermutation

VOCAB = [bytes([index]) for index in range(256)] + [b"<tool>", b"</tool>", b"<think>", b"</think>", b"<eos>"]
EOS = 260
INFO = xgr.TokenizerInfo(VOCAB, vocab_type=xgr.VocabType.RAW, stop_token_ids=[EOS])


class AdvancedStrictTests(unittest.TestCase):
    def prepare(self, source, *, kind="ebnf", profile="P4", experimental=False):
        if kind == "ebnf":
            grammar = xgr.Grammar.from_ebnf(source)
        elif kind == "lark":
            grammar = xgr.Grammar.from_lark(source, tokenizer_info=INFO)
        else:
            grammar = xgr.Grammar.from_structural_tag(source, tokenizer_info=INFO)
        permutation = BytePermutation(profile_tables()[profile])
        original_compiler = xgr.GrammarCompiler(INFO, max_threads=1, cache_enabled=False)
        prepared = json.loads(original_compiler.prepare_byte_grammar(grammar, experimental_unproven=experimental))
        original_grammar = json.loads(prepared["grammar_json"])
        mixed_grammar = translate_optimized_grammar(original_grammar, permutation, experimental_unproven=experimental)
        mixed_plan = translate_compilation_plan(json.loads(prepared["plan_json"]), permutation)
        mixed_info_json = translate_tokenizer_info(json.loads(INFO.serialize_json()), permutation)
        mixed_info = xgr.TokenizerInfo.deserialize_json(json.dumps(mixed_info_json))
        native = original_compiler.compile_grammar(grammar)
        return {
            "grammar": grammar,
            "original_grammar": original_grammar,
            "mixed_grammar": mixed_grammar,
            "mixed_plan": mixed_plan,
            "mixed_info": mixed_info,
            "native": native,
        }

    def compile_mixed(self, pack, *, cache=False, threads=1):
        compiler = xgr.GrammarCompiler(pack["mixed_info"], max_threads=threads, cache_enabled=cache)
        return compiler, compiler.compile_optimized_byte_grammar(
            xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])),
            json.dumps(pack["mixed_plan"]),
        )

    def assert_mask(self, left, right):
        a = xgr.allocate_token_bitmask(1, len(VOCAB))
        b = xgr.allocate_token_bitmask(1, len(VOCAB))
        la = left.fill_next_token_bitmask(a)
        lb = right.fill_next_token_bitmask(b)
        self.assertEqual(la, lb)
        self.assertTrue(torch.equal(a, b))
        return a

    def assert_trace(self, native, mixed, ids, *, rollback=True):
        left, right = xgr.GrammarMatcher(native), xgr.GrammarMatcher(mixed)
        for token_id in list(ids) + [EOS]:
            self.assert_mask(left, right)
            self.assertEqual(left.accept_token(token_id), right.accept_token(token_id))
            self.assertEqual((left.is_completed(), left.is_terminated()), (right.is_completed(), right.is_terminated()))
        self.assertTrue(left.is_terminated() and right.is_terminated())
        if rollback and ids:
            fl, fr = left.fork(), right.fork()
            for a, b in ((left, right), (fl, fr)):
                a.rollback(2)
                b.rollback(2)
                self.assert_mask(a, b)
                for token_id in (ids[-1], EOS):
                    self.assertEqual(a.accept_token(token_id), b.accept_token(token_id))
                a.reset()
                b.reset()
                self.assert_mask(a, b)
                for token_id in ids:
                    self.assertEqual(a.accept_token(token_id), b.accept_token(token_id))
                self.assert_mask(a, b)

    def test_dynamic_lazy_suffix_and_stop_after_first(self):
        cases = [
            ("ebnf", 'root ::= TagDispatch(("<tool>", body), loop_after_dispatch=false)\nbody ::= "a"', list(b"<tool>a")),
            ("ebnf", 'root ::= "a" value "z"\nvalue[lazy] ::= "x"+', list(b"axz")),
            ("lark", 'start: r "c"\nr[suffix="b"]: /[a-z]*/', list(b"aabc")),
        ]
        dynamic = {
            "type": "structural_tag",
            "format": {
                "type": "triggered_tags", "triggers": ["<tool>"],
                "tags": [{"type": "tag", "begin": "<tool>", "content": {"type": "any_text", "excludes": ["</tool>"], "max_chars": 8}, "end": "</tool>"}],
                "at_least_one": False, "stop_after_first": True,
            },
        }
        cases.append(("structural_tag", dynamic, list(b"lead<tool>xy</tool>")))
        for kind, source, ids in cases:
            for profile in ("P4", "P6"):
                with self.subTest(kind=kind, profile=profile):
                    pack = self.prepare(source, kind=kind, profile=profile)
                    _, mixed = self.compile_mixed(pack)
                    self.assert_trace(pack["native"], mixed, ids)

    def test_token_exclude_and_special_token_triggered_tags(self):
        for token_id in (97, 258):
            with self.subTest(token=token_id):
                pack = self.prepare(f"root ::= Token({token_id})")
                _, mixed = self.compile_mixed(pack)
                left, right = xgr.GrammarMatcher(pack["native"]), xgr.GrammarMatcher(mixed)
                initial = self.assert_mask(left, right)
                allowed = [index for index in range(len(VOCAB)) if int(initial[0, index // 32]) & (1 << (index % 32))]
                self.assertEqual(allowed, [token_id])
                self.assert_trace(pack["native"], mixed, [token_id], rollback=False)
                # Control-edge auxiliaries are token IDs, never conjugated bytes.
                self.assertEqual(pack["original_grammar"]["complete_fsm"]["edge_aux_data"], pack["mixed_grammar"]["complete_fsm"]["edge_aux_data"])
        pack = self.prepare("root ::= ExcludeToken(258)")
        _, mixed = self.compile_mixed(pack)
        self.assert_trace(pack["native"], mixed, [98], rollback=False)
        left, right = xgr.GrammarMatcher(pack["native"]), xgr.GrammarMatcher(mixed)
        self.assertFalse(left.accept_token(258))
        self.assertFalse(right.accept_token(258))
        document = {
            "type": "structural_tag",
            "format": {
                "type": "token_triggered_tags", "trigger_tokens": [258],
                "tags": [{"type": "tag", "begin": {"type": "token", "token": 258}, "content": {"type": "const_string", "value": "a"}, "end": {"type": "token", "token": 259}}],
                "exclude_tokens": [256], "stop_after_first": True,
            },
        }
        pack = self.prepare(document, kind="structural_tag")
        _, mixed = self.compile_mixed(pack)
        self.assert_trace(pack["native"], mixed, [258, ord("a"), 259])
        original_data = pack["original_grammar"]["grammar_expr_data"]
        mixed_data = pack["mixed_grammar"]["grammar_expr_data"]
        # TokenTagDispatch's [count, ID, rule, ...] payload is unchanged. CSR
        # offsets may shrink as unrelated source AST slots are erased.
        for expr_id, start in enumerate(pack["original_grammar"]["grammar_expr_indptr"]):
            if original_data[start] == 11:
                size = original_data[start + 1]
                mixed_start = pack["mixed_grammar"]["grammar_expr_indptr"][expr_id]
                self.assertEqual(
                    original_data[start : start + 2 + size],
                    mixed_data[mixed_start : mixed_start + 2 + size],
                )

    def test_source_ast_erasure_and_substring(self):
        for source, forbidden in (
            ('root ::= "a" v\nv ::= Regex("[a-z]+")', list(b"[a-z]+")),
            ('root ::= Substring("secret", "x")', list(b"secret")),
        ):
            for profile in ("P4", "P6"):
                with self.subTest(source=source, profile=profile):
                    pack = self.prepare(source, profile=profile)
                    mixed = pack["mixed_grammar"]
                    data = mixed["grammar_expr_data"]
                    types = [data[start] for start in mixed["grammar_expr_indptr"]]
                    self.assertEqual(types, [5] * len(types))
                    self.assertFalse(any(data[index : index + len(forbidden)] == forbidden for index in range(len(data))))
                    self.assertNotIn(12, types)
                    self.assertNotIn(13, types)
                    # A newly injected raw Regex payload is not clean transport.
                    invalid = copy.deepcopy(mixed)
                    first = invalid["grammar_expr_indptr"][0]
                    invalid["grammar_expr_data"][first] = 12
                    with self.assertRaisesRegex(ValueError, "source regex|source AST payload"):
                        from mixed_tokenizer.grammar_ir import validate_optimized_grammar
                        validate_optimized_grammar(invalid)
        pack = self.prepare('root ::= Substring("secret", "x")')
        _, mixed = self.compile_mixed(pack)
        self.assert_trace(pack["native"], mixed, list(b"secretx"))

    def test_nested_dispatch_retains_only_required_ast(self):
        source = 'root ::= TagDispatch(("<outer>", outer), loop_after_dispatch=false)\nouter ::= TagDispatch(("<inner>", inner), loop_after_dispatch=false)\ninner ::= "a"'
        pack = self.prepare(source)
        mixed_ir = pack["mixed_grammar"]
        data = mixed_ir["grammar_expr_data"]
        expressions = [(data[start], data[start + 2 : start + 2 + data[start + 1]]) for start in mixed_ir["grammar_expr_indptr"]]
        body_types = [expressions[rule[1]][0] for rule in mixed_ir["rules"]]
        self.assertEqual(body_types.count(7), 2)
        self.assertTrue(set(type for type, _payload in expressions) <= {0, 5, 6, 7})
        for expr_type, payload in expressions:
            if expr_type == 0:
                self.assertNotIn(payload, (list(b"<outer>"), list(b"<inner>")))
        _, mixed = self.compile_mixed(pack)
        self.assert_trace(pack["native"], mixed, list(b"<outer><inner>a"))

    def test_token_then_character_budgets(self):
        for source, ids in (
            ('root[max_tokens=2] ::= "a"*', [97, 97]),
            ('root[max_chars=2] ::= "a"*', [97, 97]),
            ('root[max_tokens=2,max_chars=2] ::= "a"*', [97, 97]),
        ):
            with self.subTest(source=source):
                pack = self.prepare(source)
                self.assertIn("utf8_start_bytes", pack["mixed_plan"]) if "max_chars" in source else None
                _, mixed = self.compile_mixed(pack)
                self.assert_trace(pack["native"], mixed, ids)

    def test_cache_keys_include_advanced_semantics(self):
        sources = [
            ("root ::= Token(97)", [97]),
            ("root ::= Token(98)", [98]),
            ("root ::= ExcludeToken(97)", [98]),
            ("root ::= ExcludeToken(98)", [97]),
            ('root ::= "a" value "z"\nvalue[lazy] ::= "x"+', [97, 120, 122]),
            ('root ::= "a" value "z"\nvalue ::= "x"+', [97, 120, 122]),
            ('root[max_tokens=1] ::= "a"*', [97]),
            ('root[max_tokens=2] ::= "a"*', [97, 97]),
            ('root[max_chars=1] ::= "a"*', [97]),
            ('root[max_chars=2] ::= "a"*', [97, 97]),
        ]
        packs = [self.prepare(source) for source, _ids in sources]
        cached = xgr.GrammarCompiler(packs[0]["mixed_info"], max_threads=8, cache_enabled=True)
        for (source, ids), pack in zip(sources, packs):
            mixed = cached.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])), json.dumps(pack["mixed_plan"])
            )
            self.assert_trace(pack["native"], mixed, ids, rollback=False)
        # Same graph shape but different dynamic trigger bytes must not reuse
        # the first grammar's TagDispatch definite-accept cache.
        for trigger in ("<tool>", "<tag>"):
            source = f'root ::= TagDispatch(("{trigger}", body), loop_after_dispatch=false)\nbody ::= "a"'
            pack = self.prepare(source)
            mixed = cached.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])), json.dumps(pack["mixed_plan"])
            )
            self.assert_trace(pack["native"], mixed, list((trigger + "a").encode()), rollback=False)
        # Suffix marker identity and hidden observer metadata also participate.
        for marker, text in (("b", "aabc"), ("a", "aaac")):
            pack = self.prepare(f'start: r "c"\nr[suffix="{marker}"]: /[a-z]*/', kind="lark")
            mixed = cached.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])), json.dumps(pack["mixed_plan"])
            )
            self.assert_trace(pack["native"], mixed, list(text.encode()), rollback=False)
        # TokenTagDispatch IDs likewise remain part of the native cache key.
        for trigger in (258, 257):
            document = {
                "type": "structural_tag",
                "format": {
                    "type": "token_triggered_tags", "trigger_tokens": [trigger],
                    "tags": [{"type": "tag", "begin": {"type": "token", "token": trigger}, "content": {"type": "const_string", "value": "a"}, "end": {"type": "token", "token": 259}}],
                    "exclude_tokens": [256], "stop_after_first": True,
                },
            }
            pack = self.prepare(document, kind="structural_tag")
            mixed = cached.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])), json.dumps(pack["mixed_plan"])
            )
            self.assert_trace(pack["native"], mixed, [trigger, ord("a"), 259], rollback=False)
        # Nested dispatch retains each callee's own required AST, with no
        # cross-grammar reuse of the inner trigger's cache entry.
        for inner_trigger in ("<inner>", "<other>"):
            source = f'root ::= TagDispatch(("<outer>", outer), loop_after_dispatch=false)\nouter ::= TagDispatch(("{inner_trigger}", inner), loop_after_dispatch=false)\ninner ::= "a"'
            pack = self.prepare(source)
            mixed = cached.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])), json.dumps(pack["mixed_plan"])
            )
            self.assert_trace(pack["native"], mixed, list(("<outer>" + inner_trigger + "a").encode()), rollback=False)
        # Substring execution is entirely FSM-based after its raw AST is erased.
        for first, second in (("secret", "x"), ("other", "y")):
            pack = self.prepare(f'root ::= Substring("{first}", "{second}")')
            mixed = cached.compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(json.dumps(pack["mixed_grammar"])), json.dumps(pack["mixed_plan"])
            )
            self.assert_trace(pack["native"], mixed, list((first + second).encode()), rollback=False)
        stats = json.loads(cached.get_byte_cache_stats())
        self.assertGreater(stats["misses"], 0)
        self.assertGreater(stats["inserts"], 0)

    def test_capture_temperature_and_recursive_repeat_remain_closed(self):
        for source in (
            'root ::= "a" value "z"\nvalue[capture="v"] ::= "x"+',
            'root[temperature=0.5] ::= "a"+',
        ):
            with self.subTest(source=source):
                with self.assertRaisesRegex(RuntimeError, "capture"):
                    self.prepare(source)
        # Existing non-tail tests own the manual recursive RepeatRef transport
        # mutation; this test ensures the native-side strict gate has not moved.
        from mixed_tokenizer.grammar_ir import expected_rule_calls
        pack = self.prepare('root ::= "a"+', experimental=False)
        self.assertFalse(any(call["edge_kind"] == -4 and call["recursive"] for call in expected_rule_calls(pack["original_grammar"])))


if __name__ == "__main__":
    unittest.main(verbosity=2)
