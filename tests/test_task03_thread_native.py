"""Native scheme-3 threading gates and worker-failure recovery.

These checks call the rebuilt C++ library. The larger fixture/full-vocabulary
matrix lives in test_task03_threading; this file isolates the three extension
entry points, their resource bounds, and a failure raised inside a real worker.
"""

from __future__ import annotations

import copy
import json
import unittest
from functools import partial

from task03_fixtures import compiler_fixture
from test_task03_grammar import (
    backend,
    compile_pair,
    make_toy_tokenizer,
    normalized_cache,
)


class NativeThreadEntryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xgr = backend()
        cls.fixture = compiler_fixture("C_MAIN", profile_id="P4")
        cls.original_info = make_toy_tokenizer(cls.fixture)
        cls.pair = compile_pair(
            cls.xgr.Grammar.from_ebnf(cls.fixture.ebnf),
            cls.original_info,
            cls.fixture.permutation,
        )
        cls.info = cls.xgr.TokenizerInfo.deserialize_json(json.dumps(cls.pair.mixed_ti))
        cls.grammar = cls.xgr.Grammar.deserialize_json(
            json.dumps(cls.pair.mixed_grammar)
        )
        cls.plan_json = json.dumps(cls.pair.mixed_plan)

    def compiler(self, threads, *, cached=False, original=False):
        return self.xgr.GrammarCompiler(
            self.original_info if original else self.info,
            max_threads=threads,
            cache_enabled=cached,
        )

    def test_every_supported_thread_count_preserves_prepare_compile_and_trace(self):
        prepared_reference = None
        expected_cache = normalized_cache(self.pair.mixed)
        for threads in range(1, 9):
            with self.subTest(threads=threads):
                prepared = json.loads(
                    self.compiler(threads, original=True).prepare_byte_grammar(
                        self.xgr.Grammar.from_ebnf(self.fixture.ebnf)
                    )
                )
                # Preparation remains sequential and independent of the later
                # cache-building resource budget, including counts 3/5/6/7.
                if prepared_reference is None:
                    prepared_reference = prepared
                self.assertEqual(prepared, prepared_reference)
                compiler = self.compiler(threads)
                compiled = compiler.compile_optimized_byte_grammar(
                    self.grammar, self.plan_json
                )
                self.assertEqual(normalized_cache(compiled), expected_cache)
                inspected = json.loads(
                    compiler.inspect_compilation(self.grammar, self.plan_json)
                )
                self.assertEqual(inspected["trace"], self.pair.mixed_trace)
                observed = self.xgr.CompiledGrammar.deserialize_json(
                    inspected["compiled_grammar_json"], self.info
                )
                self.assertEqual(normalized_cache(observed), expected_cache)

    def test_invalid_thread_counts_fail_at_all_scheme3_entries(self):
        for threads in (-1, 0, 9):
            compiler = self.compiler(threads)
            operations = (
                partial(compiler.prepare_byte_grammar, self.grammar),
                partial(
                    compiler.compile_optimized_byte_grammar,
                    self.grammar,
                    self.plan_json,
                ),
                partial(compiler.inspect_compilation, self.grammar, self.plan_json),
            )
            for index, operation in enumerate(operations):
                with (
                    self.subTest(threads=threads, entry=index),
                    self.assertRaisesRegex(RuntimeError, r"max_threads in \[1, 8\]"),
                ):
                    operation()
        # The bound belongs only to the reviewed extension, not to XGrammar's
        # ordinary compile APIs or their existing resource policy.
        native = self.compiler(9, original=True).compile_grammar(
            self.xgr.Grammar.from_ebnf(self.fixture.ebnf)
        )
        self.assertEqual(normalized_cache(native), normalized_cache(self.pair.native))

    def test_rule_cache_remains_rejected_even_with_valid_thread_counts(self):
        for threads in (1, 8):
            compiler = self.compiler(threads, cached=True)
            for index, operation in enumerate(
                (
                    partial(compiler.prepare_byte_grammar, self.grammar),
                    partial(
                        compiler.compile_optimized_byte_grammar,
                        self.grammar,
                        self.plan_json,
                    ),
                    partial(compiler.inspect_compilation, self.grammar, self.plan_json),
                )
            ):
                with (
                    self.subTest(threads=threads, entry=index),
                    self.assertRaisesRegex(RuntimeError, "cache_enabled=False"),
                ):
                    operation()

    def test_worker_observer_exception_joins_and_compiler_recovers(self):
        fixture = compiler_fixture("C_OBSERVER", observer_case=3, profile_id="P4")
        pair = compile_pair(
            self.xgr.Grammar.from_ebnf(fixture.ebnf),
            make_toy_tokenizer(fixture),
            fixture.permutation,
        )
        bad_plan = copy.deepcopy(pair.mixed_plan)
        byte = pair.permutation.table[ord("x")]
        removed = False
        for observer in bad_plan["observers"]:
            for node in observer["nodes"]:
                if [byte, -1] in node["edges"]:
                    node["edges"].remove([byte, -1])
                    removed = True
        self.assertTrue(removed)
        info = self.xgr.TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti))
        grammar = self.xgr.Grammar.deserialize_json(json.dumps(pair.mixed_grammar))
        # Removing a failed edge leaves structural indexing valid. Probe raises
        # only when a state worker queries that missing suffix; this is not an
        # input-validator exception or a mocked ThreadPool failure.
        for threads in (2, 4, 8):
            compiler = self.xgr.GrammarCompiler(
                info, max_threads=threads, cache_enabled=False
            )
            for inspect in (False, True):
                call = (
                    compiler.inspect_compilation
                    if inspect
                    else compiler.compile_optimized_byte_grammar
                )
                with (
                    self.subTest(threads=threads, inspect=inspect),
                    self.assertRaisesRegex(
                        RuntimeError, "outside the exported suffix domain"
                    ),
                ):
                    call(grammar, json.dumps(bad_plan))
                recovered = compiler.compile_optimized_byte_grammar(
                    grammar, json.dumps(pair.mixed_plan)
                )
                self.assertEqual(
                    normalized_cache(recovered), normalized_cache(pair.mixed)
                )


if __name__ == "__main__":
    unittest.main()
