"""Real native probes for explicitly unproved-scope compilation.

These tests isolate the new diagnostic contract. The identity-graph comparisons
prove that scope gates can be bypassed without dropping semantic metadata; they
do NOT claim that byte-permuted versions of these features are consistent. That
separate capability matrix must compare translated graphs and Matcher behavior.
"""

from __future__ import annotations

import copy
import json
import unittest

from test_task03_grammar import backend, normalized_cache


class ExperimentalNativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xgr = backend()
        cls.info = cls.xgr.TokenizerInfo(
            [bytes([index]) for index in range(256)] + [b"ab", b"aaa", b"<eos>"],
            vocab_type=cls.xgr.VocabType.RAW,
            stop_token_ids=[258],
        )

    def compiler(self, threads=8, cache=False):
        return self.xgr.GrammarCompiler(
            self.info, max_threads=threads, cache_enabled=cache
        )

    def prepare(self, compiler, source, *, experimental=False):
        grammar = self.xgr.Grammar.from_ebnf(source)
        package = json.loads(
            compiler.prepare_byte_grammar(grammar, experimental_unproven=experimental)
        )
        return (
            grammar,
            self.xgr.Grammar.deserialize_json(package["grammar_json"]),
            package,
        )

    def test_scope_relaxation_preserves_identity_graph_and_actual_native_cache(self):
        # Temperature is still outside the native byte-transport contract.
        source = 'root[temperature=0.5] ::= "a"+'
        for threads in (1, 8):
            compiler = self.compiler(threads)
            with self.subTest(threads=threads, feature="temperature"):
                with self.assertRaises(RuntimeError):
                    self.prepare(compiler, source)
                original, optimized, package = self.prepare(
                    compiler, source, experimental=True
                )
                with self.assertRaises(RuntimeError):
                    compiler.compile_optimized_byte_grammar(
                        optimized, package["plan_json"]
                    )
                candidate = compiler.compile_optimized_byte_grammar(
                    optimized,
                    package["plan_json"],
                    experimental_unproven=True,
                )
                reference = compiler.compile_grammar(original)
                self.assertEqual(
                    normalized_cache(candidate), normalized_cache(reference)
                )
                # Experimental compilation must preserve the original graph.
                compiled_graph = json.loads(candidate.serialize_json())["grammar"]
                prepared_graph = json.loads(package["grammar_json"])
                self.assertEqual(prepared_graph.pop("__VERSION__"), "v16")
                self.assertEqual(compiled_graph, prepared_graph)

    def test_supported_native_features_do_not_require_scope_relaxation(self):
        # These capabilities now have strict native/mixed coverage in
        # test_xgrammar_advanced_strict.py; keep the native default path open.
        sources = {
            "token": "root ::= Token(97)",
            "exclude_token": "root ::= ExcludeToken(97)",
            "token_budget": 'root[max_tokens=2] ::= "a"*',
            "character_budget": 'root[max_chars=2] ::= "a"*',
            "lazy": 'root ::= "a" value "z"\nvalue[lazy] ::= "x"+',
            "tag_dispatch": 'root ::= TagDispatch(("<t>", body))\nbody ::= "a"',
        }
        for threads in (1, 8):
            compiler = self.compiler(threads)
            for name, source in sources.items():
                with self.subTest(threads=threads, feature=name):
                    original, optimized, package = self.prepare(compiler, source)
                    candidate = compiler.compile_optimized_byte_grammar(
                        optimized, package["plan_json"]
                    )
                    reference = compiler.compile_grammar(original)
                    self.assertEqual(
                        normalized_cache(candidate), normalized_cache(reference)
                    )

    def test_token_only_empty_interval_is_real_and_missing_byte_plan_still_fails(self):
        compiler = self.compiler()
        _, grammar, package = self.prepare(
            compiler, "root ::= Token(97)", experimental=True
        )
        intervals = json.loads(package["plan_json"])["intervals"]
        self.assertTrue(intervals)
        self.assertTrue(all(row["ranges"] == [] for row in intervals))
        self.assertTrue(all(row["possible_token_num"] == 0 for row in intervals))
        compiler.compile_optimized_byte_grammar(
            grammar, package["plan_json"], experimental_unproven=True
        )

        _, grammar, package = self.prepare(compiler, 'root ::= "a"+')
        malformed = json.loads(package["plan_json"])
        malformed["intervals"][0]["ranges"] = []
        malformed["intervals"][0]["possible_token_num"] = 0
        with self.assertRaisesRegex(RuntimeError, "missing byte candidate intervals"):
            compiler.compile_optimized_byte_grammar(
                grammar, json.dumps(malformed), experimental_unproven=True
            )

    def test_unproven_mode_keeps_plan_layout_and_coverage_checks(self):
        compiler = self.compiler()
        _, grammar, package = self.prepare(compiler, 'root ::= "a"+')
        plan = json.loads(package["plan_json"])
        mutations = []
        invalid = copy.deepcopy(plan)
        invalid["sorted_token_ids"].reverse()
        mutations.append(invalid)
        invalid = copy.deepcopy(plan)
        invalid["intervals"] = []
        mutations.append(invalid)
        invalid = copy.deepcopy(plan)
        invalid["ascii_bytes"] = [0] * 128
        mutations.append(invalid)
        for index, invalid in enumerate(mutations):
            with self.subTest(mutation=index), self.assertRaises(RuntimeError):
                compiler.compile_optimized_byte_grammar(
                    grammar, json.dumps(invalid), experimental_unproven=True
                )

    def test_unproven_mode_rejects_rule_cache_before_queries(self):
        _, grammar, package = self.prepare(self.compiler(), 'root ::= "a"+')
        compiler = self.compiler(cache=True)
        with self.assertRaisesRegex(RuntimeError, "cache_enabled=False"):
            compiler.compile_optimized_byte_grammar(
                grammar, package["plan_json"], experimental_unproven=True
            )
        self.assertEqual(json.loads(compiler.get_byte_cache_stats())["lookups"], 0)

    def test_reference_and_proved_compilation_do_not_change_with_diagnostic_flag(self):
        compiler = self.compiler()
        original, grammar, package = self.prepare(
            compiler, 'root ::= "a" root "b" | ""'
        )
        # No byte plan means the ordinary native reference, including its
        # optimizer and helper behavior. The diagnostic flag must not alter it.
        ordinary = json.loads(compiler.inspect_compilation(original))
        diagnostic = json.loads(
            compiler.inspect_compilation(original, experimental_unproven=True)
        )
        self.assertEqual(ordinary["trace"], diagnostic["trace"])
        self.assertEqual(
            normalized_cache(
                self.xgr.CompiledGrammar.deserialize_json(
                    ordinary["compiled_grammar_json"], self.info
                )
            ),
            normalized_cache(
                self.xgr.CompiledGrammar.deserialize_json(
                    diagnostic["compiled_grammar_json"], self.info
                )
            ),
        )
        strict = compiler.compile_optimized_byte_grammar(grammar, package["plan_json"])
        experimental = compiler.compile_optimized_byte_grammar(
            grammar, package["plan_json"], experimental_unproven=True
        )
        self.assertEqual(normalized_cache(strict), normalized_cache(experimental))
        inspected = json.loads(
            compiler.inspect_compilation(
                grammar, package["plan_json"], experimental_unproven=True
            )
        )
        self.assertEqual(
            normalized_cache(
                self.xgr.CompiledGrammar.deserialize_json(
                    inspected["compiled_grammar_json"], self.info
                )
            ),
            normalized_cache(strict),
        )

    def test_diagnostic_flag_requires_an_explicit_boolean(self):
        compiler = self.compiler()
        original, grammar, package = self.prepare(compiler, 'root ::= "a"+')
        for invalid in (1, None, "true"):
            with self.subTest(value=invalid):
                with self.assertRaises(TypeError):
                    compiler.prepare_byte_grammar(
                        original, experimental_unproven=invalid
                    )
                with self.assertRaises(TypeError):
                    compiler.compile_optimized_byte_grammar(
                        grammar, package["plan_json"], experimental_unproven=invalid
                    )
                with self.assertRaises(TypeError):
                    compiler.inspect_compilation(
                        grammar, package["plan_json"], experimental_unproven=invalid
                    )


if __name__ == "__main__":
    unittest.main()
