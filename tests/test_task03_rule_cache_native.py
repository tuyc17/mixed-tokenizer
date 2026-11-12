"""Native exact rule-cache invariants, including forced hash collisions.

These tests exercise the real extension. The direct C++ check deliberately
gives different contexts the same hash; equality must still compare contents.
The larger complete-vocabulary/cache matrix is owned by test_task03_rule_cache.
"""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from task03_fixtures import compiler_fixture, test_permutation
from test_task03_grammar import (
    backend,
    compile_pair,
    make_toy_tokenizer,
    normalized_cache,
)


class NativeRuleCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xgr = backend()
        cls.root = Path(__file__).resolve().parents[1]
        cls.info = cls.xgr.TokenizerInfo(
            [bytes([i]) for i in range(256)] + [b"abc", b"path!", b"<eos>"],
            vocab_type=cls.xgr.VocabType.RAW,
            stop_token_ids=[258],
        )
        cls.pairs = [
            compile_pair(
                cls.xgr.Grammar.from_ebnf(
                    f'root ::= "{prefix}:" path "!"\npath ::= [a-z_]+\n'
                ),
                cls.info,
                test_permutation("P4"),
            )
            for prefix in ("A", "B")
        ]
        cls.mixed_info = cls.xgr.TokenizerInfo.deserialize_json(
            json.dumps(cls.pairs[0].mixed_ti)
        )

    def compiler(self, threads=8, limit=-1, info=None, enabled=True):
        return self.xgr.GrammarCompiler(
            info or self.mixed_info,
            max_threads=threads,
            cache_enabled=enabled,
            cache_limit_bytes=limit,
        )

    def compile(self, compiler, pair, plan=None):
        return compiler.compile_optimized_byte_grammar(
            self.xgr.Grammar.deserialize_json(json.dumps(pair.mixed_grammar)),
            json.dumps(pair.mixed_plan if plan is None else plan),
        )

    @staticmethod
    def stats(compiler):
        return json.loads(compiler.get_byte_cache_stats())

    def test_different_grammars_hit_shared_rule_and_clear_restarts_cold(self):
        for threads in (1, 8):
            with self.subTest(threads=threads):
                compiler = self.compiler(threads)
                for pair in self.pairs:
                    result = self.compile(compiler, pair)
                    self.assertEqual(
                        normalized_cache(result), normalized_cache(pair.mixed)
                    )
                stats = self.stats(compiler)
                self.assertEqual(stats["lookups"], 8)
                self.assertEqual(stats["hits"], 1)
                self.assertEqual(stats["misses"], 7)
                self.assertEqual(stats["inserts"], 7)
                self.assertEqual(stats["entries"], 7)
                self.assertGreater(stats["key_bytes"], 0)
                self.assertGreaterEqual(stats["bytes"], stats["key_bytes"])
                self.compile(compiler, self.pairs[1])
                self.assertEqual(self.stats(compiler)["hits"], 5)
                compiler.clear_cache()
                stats = self.stats(compiler)
                for field in (
                    "hits",
                    "misses",
                    "entries",
                    "inserts",
                    "bytes",
                    "key_bytes",
                ):
                    self.assertEqual(stats[field], 0)
                self.compile(compiler, self.pairs[1])
                self.assertEqual(self.stats(compiler)["misses"], 4)

    def test_zero_capacity_and_disabled_cache_do_not_reuse(self):
        for enabled, limit in ((True, 0), (False, -1)):
            with self.subTest(enabled=enabled):
                compiler = self.compiler(limit=limit, enabled=enabled)
                for _ in range(2):
                    self.assertEqual(
                        normalized_cache(self.compile(compiler, self.pairs[0])),
                        normalized_cache(self.pairs[0].mixed),
                    )
                stats = self.stats(compiler)
                self.assertEqual(stats["enabled"], enabled)
                self.assertEqual(stats["entries"], 0)
                self.assertEqual(stats["bytes"], 0)
                self.assertEqual(stats["hits"], 0)
                self.assertEqual(stats["misses"], 8 if enabled else 0)
                self.assertEqual(stats["rejected_inserts"], 8 if enabled else 0)

    def test_ordinary_native_cache_stays_separate_and_clear_recompiles(self):
        grammar = self.xgr.Grammar.from_ebnf('root ::= "abc"\n')
        reference = self.compiler(info=self.info, enabled=False).compile_grammar(
            grammar
        )
        for limit in (-1, 1 << 20):
            with self.subTest(limit=limit):
                compiler = self.compiler(info=self.info, limit=limit)
                first = compiler.compile_grammar(grammar)
                filled_bytes = compiler.get_cache_size_bytes()
                repeated = compiler.compile_grammar(grammar)
                self.assertEqual(normalized_cache(repeated), normalized_cache(first))
                self.assertEqual(compiler.get_cache_size_bytes(), filled_bytes)
                self.assertEqual(normalized_cache(first), normalized_cache(reference))
                self.assertGreater(compiler.get_cache_size_bytes(), 0)
                self.assertEqual(self.stats(compiler)["lookups"], 0)
                self.assertEqual(self.stats(compiler)["entries"], 0)
                compiler.clear_cache()
                # Upstream unlimited whole-Grammar Clear leaves its size counter
                # stale. Test a real build after clearing for both modes, and
                # size reset only for the existing bounded implementation.
                if limit != -1:
                    self.assertEqual(compiler.get_cache_size_bytes(), 0)
                cleared_bytes = compiler.get_cache_size_bytes()
                rebuilt = compiler.compile_grammar(grammar)
                self.assertGreater(compiler.get_cache_size_bytes(), cleared_bytes)
                self.assertEqual(normalized_cache(rebuilt), normalized_cache(reference))

    def test_warm_cache_does_not_skip_plan_validation(self):
        compiler = self.compiler()
        pair = self.pairs[0]
        self.compile(compiler, pair)
        before = self.stats(compiler)
        for field in ("intervals", "sorted_token_ids", "trie_subtree_nodes_range"):
            bad_plan = copy.deepcopy(pair.mixed_plan)
            bad_plan[field].pop()
            with (
                self.subTest(field=field),
                self.assertRaises((ValueError, RuntimeError)),
            ):
                self.compile(compiler, pair, bad_plan)
            self.assertEqual(self.stats(compiler), before)
        self.assertEqual(
            normalized_cache(self.compile(compiler, pair)), normalized_cache(pair.mixed)
        )

    def test_worker_failure_publishes_no_new_entries_then_recovers(self):
        fixture = compiler_fixture("C_OBSERVER", observer_case=3, profile_id="P4")
        pair = compile_pair(
            self.xgr.Grammar.from_ebnf(fixture.ebnf),
            make_toy_tokenizer(fixture),
            fixture.permutation,
        )
        bad = copy.deepcopy(pair.mixed_plan)
        removed = 0
        for observer in bad["observers"]:
            for node in observer["nodes"]:
                edge = [pair.permutation.table[ord("x")], -1]
                if edge in node["edges"]:
                    node["edges"].remove(edge)
                    removed += 1
        self.assertGreater(removed, 0)
        info = self.xgr.TokenizerInfo.deserialize_json(json.dumps(pair.mixed_ti))
        for threads in (1, 8):
            compiler = self.compiler(threads, info=info)
            with (
                self.subTest(threads=threads),
                self.assertRaisesRegex(
                    RuntimeError, "outside the exported suffix domain"
                ),
            ):
                self.compile(compiler, pair, bad)
            self.assertEqual(self.stats(compiler)["inserts"], 0)
            self.assertEqual(self.stats(compiler)["entries"], 0)
            self.assertEqual(
                normalized_cache(self.compile(compiler, pair)),
                normalized_cache(pair.mixed),
            )
            warm = self.stats(compiler)
            with self.assertRaisesRegex(
                RuntimeError, "outside the exported suffix domain"
            ):
                self.compile(compiler, pair, bad)
            # Existing valid entries can hit, but the failed plan adds none.
            self.assertEqual(self.stats(compiler)["inserts"], warm["inserts"])
            self.assertEqual(self.stats(compiler)["entries"], warm["entries"])

    def test_cpp_forced_hash_collision_checks_exact_context_and_namespace(self):
        vendor = self.root / "artifacts/t03/vendor/xgrammar"
        compiler = shutil.which("c++")
        library = vendor / "build/libxgrammar.a"
        if compiler is None or not library.is_file():
            self.skipTest(
                "direct collision test requires C++ compiler and rebuilt libxgrammar.a"
            )
        source = r"""
#include "grammar_functor.h"
#include "compiled_grammar_impl.h"
#include <cassert>
#include <iostream>
int main() {
  using namespace xgrammar;
  RuleLevelCache cache;
  auto a = std::make_shared<const std::string>("context-A");
  auto b = std::make_shared<const std::string>("context-B");
  auto a_copy = std::make_shared<const std::string>("context-A");
  RuleLevelCache::ByteKey ka{a, 0, "state"}, kb{b, 0, "state"}, same{a_copy, 0, "state"};
  AdaptiveTokenMask mask;
  mask.store_type = AdaptiveTokenMask::StoreType::kAccepted;
  mask.accepted_indices = {3};
  assert(cache.AddByteCache(ka, mask));
  assert(!cache.GetByteCache(kb).has_value());
  assert(cache.GetByteCache(same)->accepted_indices == std::vector<int32_t>{3});
  assert(!cache.GetCache(0, 0, 0, 0).has_value());
  mask.accepted_indices = {7};
  assert(cache.AddByteCache(kb, mask));
  assert(cache.GetByteCache(ka)->accepted_indices == std::vector<int32_t>{3});
  assert(cache.GetByteCache(kb)->accepted_indices == std::vector<int32_t>{7});
  RuleLevelCache bounded(16384);
  std::weak_ptr<const std::string> first;
  for (int i = 0; i < 12; ++i) {
    auto context = std::make_shared<const std::string>(std::string(128, 'x') + std::to_string(i));
    if (i == 0) first = context;
    assert(bounded.AddByteCache({context, 0, "state"}, mask));
  }
  assert(first.expired());  // Eviction must release pooled-node key references.
  bounded.ClearCache();
  std::cout << cache.GetByteCacheStats() << std::endl;
}
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "collision.cc").write_text(source)
            command = [
                compiler,
                "-std=c++17",
                "-DXGRAMMAR_ENABLE_CPPTRACE=0",
                "-I" + str(vendor / "cpp"),
                "-I" + str(vendor / "include"),
                "-I" + str(vendor / "3rdparty/picojson"),
                "-I" + str(vendor / "3rdparty/dlpack/include"),
                str(path / "collision.cc"),
                str(library),
                "-pthread",
                "-o",
                str(path / "collision"),
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            result = subprocess.run(
                [str(path / "collision")], check=True, capture_output=True, text=True
            )
            stats = json.loads(result.stdout)
            self.assertEqual(stats["hits"], 3)
            self.assertEqual(stats["misses"], 1)
            self.assertEqual(stats["entries"], 2)


if __name__ == "__main__":
    unittest.main()
