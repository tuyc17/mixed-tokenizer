"""V3: real cross-Grammar rule-cache reuse, isolation and Matcher equivalence.

A rule hit is a native cache statistic from a new compilation.  Returning the
same Python CompiledGrammar from compile_handle is deliberately tested as a
separate layer.  Native semantic defects remain diagnostics and are not counted
as successful schema support.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import unittest
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_task03_threading as threading_tests
import test_task03_validation_equivalence as lifecycle_tests
from task03_fixtures import compiler_fixture, semantic_oracle, test_permutation
from test_task03_grammar import (
    backend,
    generated_sources,
    make_toy_tokenizer,
    normalized_cache,
    source_grammar,
)
from unittest_reporting import report_completion_status, runner_result_entries

from mixed_tokenizer.grammar_ir import (
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
)
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer

ROOT = Path(__file__).resolve().parents[1]
THREADS = (1, 8)
STAT_KEYS = {
    "enabled",
    "lookups",
    "hits",
    "misses",
    "inserts",
    "evictions",
    "entries",
    "rejected_inserts",
    "bytes",
    "key_bytes",
    "limit_bytes",
}
SHARED_SOURCES = {
    "RC_A": 'root ::= "A:" path "!"\npath ::= [a-z_]+',
    "RC_B": 'root ::= "B:" path "!"\npath ::= [a-z_]+',
    "RC_C": 'root ::= "C:" path "?"\npath ::= [a-z_]+',
}
SHARED_WITNESSES = {
    "RC_A": "A:alpha_beta!",
    "RC_B": "B:alpha_beta!",
    "RC_C": "C:alpha_beta?",
}


def cache_stats(compiler):
    result = json.loads(compiler.get_byte_cache_stats())
    if not STAT_KEYS <= result.keys():
        raise AssertionError(("missing native rule-cache statistics", result.keys()))
    return result


def stats_delta(before, after):
    return {
        key: after[key] - before[key]
        for key in (
            "lookups",
            "hits",
            "misses",
            "inserts",
            "evictions",
            "rejected_inserts",
        )
    }


def new_compiler(tokenizer_info, *, enabled, threads=8, limit=-1):
    return backend().GrammarCompiler(
        tokenizer_info,
        max_threads=threads,
        cache_enabled=enabled,
        cache_limit_bytes=limit,
    )


@dataclass
class PreparedCase:
    source: object
    original_ti: object
    mixed_ti: object
    original_grammar: dict
    mixed_grammar: object
    mixed_plan: dict
    plan_json: str
    profile: str

    def build(self, compiler, plan=None):
        return compiler.compile_optimized_byte_grammar(
            self.mixed_grammar, self.plan_json if plan is None else json.dumps(plan)
        )


def prepare_case(grammar, tokenizer_info, profile, *, mixed_ti=None):
    xgr = backend()
    permutation = test_permutation(profile)
    prepared = json.loads(
        new_compiler(tokenizer_info, enabled=False, threads=1).prepare_byte_grammar(
            grammar
        )
    )
    original = json.loads(prepared["grammar_json"])
    translated = translate_optimized_grammar(original, permutation)
    plan = translate_compilation_plan(json.loads(prepared["plan_json"]), permutation)
    if mixed_ti is None:
        mixed_ti = xgr.TokenizerInfo.deserialize_json(
            json.dumps(
                translate_tokenizer_info(
                    json.loads(tokenizer_info.serialize_json()), permutation
                )
            )
        )
    return PreparedCase(
        grammar,
        tokenizer_info,
        mixed_ti,
        original,
        xgr.Grammar.deserialize_json(json.dumps(translated)),
        plan,
        json.dumps(plan),
        profile,
    )


class RuleCacheEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        cls.xgr = backend()
        cls.native_ti = cls.xgr.TokenizerInfo.deserialize_json(
            (ROOT / "artifacts/t03/reference_tokenizer_info.json").read_text()
        )
        ti_json = json.loads(cls.native_ti.serialize_json())
        cls.mixed_tis = {
            profile: cls.xgr.TokenizerInfo.deserialize_json(
                json.dumps(translate_tokenizer_info(ti_json, test_permutation(profile)))
            )
            for profile in ("P4", "P6", "P9")
        }
        cls.tokenizer = Tokenizer.from_file(
            str(Path(os.environ["MIXED_TOKENIZER_SOURCE_DIR"]) / "tokenizer.json")
        )
        cls.report = {
            "status": "RUNNING",
            "compiler_or_matcher_mocked": False,
            "threads": list(THREADS),
            "shared_grammar": [],
            "full_vocabulary": [],
            "hooks": [],
            "generated": [],
            "mutations": [],
            "lifecycle": [],
            "isolation": [],
            "native_defects": [],
            "completed_tests": [],
            "unittest_errors": [],
            "unittest_failures": [],
            "runtime_settings": [],
        }

    def tearDown(self):
        entries = runner_result_entries(self)
        if entries is None:
            self.report["runner_failure_accounting"] = "pytest-junit"
            return
        self.report["runner_failure_accounting"] = "unittest-result"
        for name, values in entries.items():
            self.report["unittest_" + name] = values

    @classmethod
    def tearDownClass(cls):
        complete = (
            len(cls.report["completed_tests"]) == 9
            and not cls.report["unittest_errors"]
            and not cls.report["unittest_failures"]
        )
        cls.report["status"] = report_completion_status(
            cls.report, complete, failed="INCOMPLETE"
        )
        cls.report["full_vocabulary_mask_comparisons"] = sum(
            row["full_mask_comparisons"]
            for row in cls.report["full_vocabulary"] + cls.report["shared_grammar"]
        )
        cls.report["source_sha256"] = hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest()
        output = Path(
            os.environ.get(
                "MIXED_GRAMMAR_RULE_CACHE_REPORT",
                ROOT / "artifacts/t03/rule-cache/unit-report.json",
            )
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(cls.report, ensure_ascii=False, indent=2) + "\n")

    def compare_full(self, reference, candidate, witness):
        helper = lifecycle_tests.ValidationEquivalenceTests("runTest")
        helper.xgr = self.xgr
        ids = self.tokenizer.encode(witness, add_special_tokens=False).ids
        self.assertEqual(normalized_cache(reference), normalized_cache(candidate))
        return helper.compare_matchers(reference, candidate, ids, 248320)

    def compare_toy(self, reference, candidate, info):
        helper = threading_tests.ThreadingEquivalenceTests("runTest")
        helper.xgr = self.xgr
        ti = json.loads(info.serialize_json())
        self.assertEqual(normalized_cache(reference), normalized_cache(candidate))
        return helper.compare_small_matchers(
            reference, candidate, ti["vocab_size"], ti["stop_token_ids"]
        )

    def test_different_grammars_reuse_common_rules_in_new_compilations(self):
        for profile in ("P4", "P6"):
            packs = {
                name: prepare_case(
                    self.xgr.Grammar.from_ebnf(source),
                    self.native_ti,
                    profile,
                    mixed_ti=self.mixed_tis[profile],
                )
                for name, source in SHARED_SOURCES.items()
            }
            self.assertNotEqual(
                packs["RC_A"].mixed_grammar.serialize_json(),
                packs["RC_B"].mixed_grammar.serialize_json(),
            )
            for threads in THREADS:
                cached = new_compiler(
                    self.mixed_tis[profile], enabled=True, threads=threads
                )
                for name, pack in packs.items():
                    reference = new_compiler(
                        self.native_ti, enabled=False, threads=threads
                    ).compile_grammar(pack.source)
                    before = cache_stats(cached)
                    compiled = pack.build(cached)
                    after = cache_stats(cached)
                    delta = stats_delta(before, after)
                    if name == "RC_A":
                        self.assertEqual(delta["hits"], 0)
                        self.assertGreater(delta["misses"], 0)
                    elif name == "RC_B":
                        self.assertGreater(
                            delta["hits"],
                            0,
                            "different Grammar must reuse a public path rule",
                        )
                        self.assertGreater(
                            delta["misses"], 0, "changed root must still be rebuilt"
                        )
                    row = self.compare_full(reference, compiled, SHARED_WITNESSES[name])
                    row.update(
                        profile=profile,
                        threads=threads,
                        grammar=name,
                        stats_delta=delta,
                        final_stats=after,
                    )
                    self.report["shared_grammar"].append(row)
        self.report["completed_tests"].append("different_grammar_actual_rule_hits")

    def test_full_vocabulary_cache_off_cold_on_and_warm_rule_rebuild(self):
        for profile in ("P4", "P6"):
            for fixture, witness in lifecycle_tests.WITNESSES.items():
                pack = prepare_case(
                    source_grammar(fixture),
                    self.native_ti,
                    profile,
                    mixed_ti=self.mixed_tis[profile],
                )
                reference = new_compiler(self.native_ti, enabled=False).compile_grammar(
                    pack.source
                )
                for threads in THREADS:
                    disabled = new_compiler(
                        pack.mixed_ti, enabled=False, threads=threads
                    )
                    self.assertEqual(
                        normalized_cache(reference),
                        normalized_cache(pack.build(disabled)),
                    )
                    self.assertEqual(cache_stats(disabled)["lookups"], 0)
                    cached = new_compiler(pack.mixed_ti, enabled=True, threads=threads)
                    previous = None
                    for stage in ("cold_on", "warm_rule_recompile"):
                        before = cache_stats(cached)
                        compiled = pack.build(cached)
                        self.assertIsNot(compiled, previous)
                        delta = stats_delta(before, cache_stats(cached))
                        self.assertGreater(
                            delta["misses" if stage == "cold_on" else "hits"], 0
                        )
                        self.assertEqual(
                            delta["hits" if stage == "cold_on" else "misses"], 0
                        )
                        row = self.compare_full(reference, compiled, witness)
                        row.update(
                            profile=profile,
                            threads=threads,
                            fixture=fixture,
                            stage=stage,
                            stats_delta=delta,
                        )
                        self.report["full_vocabulary"].append(row)
                        previous = compiled
        self.report["completed_tests"].append("full_vocabulary_off_cold_warm")

    def test_four_hooks_thresholds_unicode_and_observers(self):
        recipes = (
            [("C_MAIN", {}), ("C_PLAN", {}), ("C_ASCII", {})]
            + [("C_THRESHOLD", {"threshold_n": number}) for number in (998, 999, 1000)]
            + [("C_OBSERVER", {"observer_case": number}) for number in range(5)]
        )
        for profile in ("P4", "P6"):
            for name, options in recipes:
                fixture = compiler_fixture(name, profile_id=profile, **options)
                ti = make_toy_tokenizer(fixture)
                pack = prepare_case(
                    self.xgr.Grammar.from_ebnf(fixture.ebnf), ti, profile
                )
                reference = new_compiler(ti, enabled=False).compile_grammar(pack.source)
                for threads in THREADS:
                    compiler = new_compiler(
                        pack.mixed_ti, enabled=True, threads=threads
                    )
                    for stage in ("cold", "warm"):
                        before = cache_stats(compiler)
                        candidate = pack.build(compiler)
                        comparisons = self.compare_toy(reference, candidate, ti)
                        delta = stats_delta(before, cache_stats(compiler))
                        self.assertGreater(
                            delta["misses" if stage == "cold" else "hits"], 0
                        )
                        self.report["hooks"].append(
                            {
                                "profile": profile,
                                "threads": threads,
                                "fixture": name,
                                "options": options,
                                "stage": stage,
                                "full_mask_comparisons": comparisons,
                                "stats_delta": delta,
                            }
                        )
        self.report["completed_tests"].append("four_hooks_thresholds_observer")

    def test_general_fsm_generated_loops_and_bounded_languages(self):
        vocab = [bytes([value]) for value in range(256)] + [
            b"ab",
            b"ac",
            "é".encode(),
            "中".encode(),
            "😀".encode(),
            b"<eos>",
        ]
        ti = self.xgr.TokenizerInfo(
            vocab,
            vocab_type=self.xgr.VocabType.RAW,
            vocab_size=len(vocab) + 2,
            stop_token_ids=[len(vocab) - 1],
        )
        for index, item in enumerate(generated_sources()):
            for profile in ("P4", "P6"):
                pack = prepare_case(
                    self.xgr.Grammar.from_ebnf(item["source"]), ti, profile
                )
                reference = new_compiler(ti, enabled=False).compile_grammar(pack.source)
                for threads in THREADS:
                    compiler = new_compiler(
                        pack.mixed_ti, enabled=True, threads=threads
                    )
                    cold = pack.build(compiler)
                    before = cache_stats(compiler)
                    warm = pack.build(compiler)
                    self.compare_toy(reference, cold, ti)
                    comparisons = self.compare_toy(reference, warm, ti)
                    delta = stats_delta(before, cache_stats(compiler))
                    # A zero-length finite language can have no scanable states.
                    self.assertEqual(delta["misses"], 0)
                    self.report["generated"].append(
                        {
                            "index": index,
                            "family": item["family"],
                            "profile": profile,
                            "threads": threads,
                            "full_mask_comparisons": comparisons,
                            "warm_stats_delta": delta,
                        }
                    )
        self.report["completed_tests"].append("64_general_fsm_sources")

    def test_helper_plan_changes_cannot_reuse_stale_rule_results(self):
        for threads in THREADS:
            recipes = [
                ("ascii_predicate", "C_ASCII", {}),
                ("empty_candidate_interval", "C_PLAN", {}),
                ("observer_machine", "C_OBSERVER", {"observer_case": 1}),
                ("exact_lookahead_flag", "C_OBSERVER", {"observer_case": 2}),
                ("root_role", "C_OBSERVER", {"observer_case": 2}),
            ]
            for mutation, name, options in recipes:
                fixture = compiler_fixture(name, profile_id="P4", **options)
                pack = prepare_case(
                    self.xgr.Grammar.from_ebnf(fixture.ebnf),
                    make_toy_tokenizer(fixture),
                    "P4",
                )
                cached = new_compiler(pack.mixed_ti, enabled=True, threads=threads)
                original = pack.build(cached)
                changed = copy.deepcopy(pack.mixed_plan)
                changed_pack = pack
                if mutation == "ascii_predicate":
                    changed["ascii_bytes"] = sorted(
                        set(range(256)) - set(changed["ascii_bytes"])
                    )
                elif mutation == "empty_candidate_interval":
                    row = next(
                        row
                        for row in changed["intervals"]
                        if len(row["ranges"]) > 1
                        and any(a == b for a, b in row["ranges"])
                    )
                    index = next(
                        index for index, (a, b) in enumerate(row["ranges"]) if a == b
                    )
                    row["ranges"].pop(index)
                elif mutation in ("exact_lookahead_flag", "root_role"):
                    grammar_json = json.loads(pack.mixed_grammar.serialize_json())
                    if mutation == "exact_lookahead_flag":
                        rule = next(
                            rule for rule in grammar_json["rules"] if rule[2] >= 0
                        )
                        rule[3] = not rule[3]
                    else:
                        old_root = grammar_json["root_rule_id"]
                        new_root = next(
                            row["rule_id"]
                            for row in changed["intervals"]
                            if row["rule_id"] != old_root
                        )
                        grammar_json["root_rule_id"] = new_root
                        self.assertNotEqual(new_root, old_root)
                    # These accepted serialized-IR diagnostic mutations isolate
                    # key inputs; they are not claimed as outputs of the native
                    # semantic frontend for an unchanged source schema.
                    changed_pack = replace(
                        pack,
                        mixed_grammar=self.xgr.Grammar.deserialize_json(
                            json.dumps(grammar_json)
                        ),
                    )
                else:
                    # Use a second genuinely compiled observer (b -> bc),
                    # retaining the current Grammar's observer ID.  Both
                    # machines have the complete, same tokenizer suffix domain;
                    # this is a valid helper-domain mutation, not a malformed
                    # hand-built leaf that merely trips the plan validator.
                    donor_fixture = compiler_fixture(
                        "C_OBSERVER", profile_id="P4", observer_case=2
                    )
                    donor = prepare_case(
                        self.xgr.Grammar.from_ebnf(donor_fixture.ebnf),
                        make_toy_tokenizer(donor_fixture),
                        "P4",
                    )
                    replacement = copy.deepcopy(donor.mixed_plan["observers"][0])
                    replacement["lookahead_id"] = changed["observers"][0][
                        "lookahead_id"
                    ]
                    changed["observers"][0] = replacement
                expected = changed_pack.build(
                    new_compiler(pack.mixed_ti, enabled=False, threads=threads), changed
                )
                if mutation == "observer_machine":
                    self.assertNotEqual(
                        normalized_cache(expected),
                        normalized_cache(original),
                        "the observer-domain witness must change actual classification",
                    )
                before = cache_stats(cached)
                actual = changed_pack.build(cached, changed)
                delta = stats_delta(before, cache_stats(cached))
                self.assertGreater(
                    delta["misses"],
                    0,
                    "changed helper input must not reuse its old final mask",
                )
                self.assertEqual(normalized_cache(expected), normalized_cache(actual))
                self.assertEqual(
                    normalized_cache(original), normalized_cache(pack.build(cached))
                )
                invalid = copy.deepcopy(changed)
                invalid["intervals"].pop()
                before_invalid = cache_stats(cached)
                with self.assertRaisesRegex(
                    Exception, "interval state coverage mismatch"
                ):
                    pack.build(cached, invalid)
                self.assertEqual(
                    cache_stats(cached),
                    before_invalid,
                    "structural validation precedes any cache lookup",
                )
                bad_count = copy.deepcopy(changed)
                bad_count["intervals"][0]["possible_token_num"] += 1
                before_count = cache_stats(cached)
                with self.assertRaisesRegex(Exception, "possible token count mismatch"):
                    changed_pack.build(cached, bad_count)
                self.assertEqual(cache_stats(cached), before_count)
                self.report["mutations"].append(
                    {
                        "threads": threads,
                        "mutation": mutation,
                        "stats_delta": delta,
                        "cache_off_equivalent": True,
                        "invalid_plan_rejected_before_lookup": True,
                        "count_mismatch_rejected_before_lookup": True,
                        "serialized_IR_diagnostic_mutation": mutation
                        in ("root_role", "exact_lookahead_flag"),
                    }
                )
        self.report["completed_tests"].append(
            "helper_plan_key_and_prelookup_validation"
        )

    def test_clear_zero_budget_eviction_and_worker_failure_transaction(self):
        for threads in THREADS:
            fixture = compiler_fixture("C_OBSERVER", profile_id="P4", observer_case=3)
            ti = make_toy_tokenizer(fixture)
            pack = prepare_case(self.xgr.Grammar.from_ebnf(fixture.ebnf), ti, "P4")
            reference = pack.build(
                new_compiler(pack.mixed_ti, enabled=False, threads=threads)
            )
            cached = new_compiler(pack.mixed_ti, enabled=True, threads=threads)
            pack.build(cached)
            cached.clear_cache()
            self.assertEqual(cache_stats(cached)["entries"], 0)
            self.assertEqual(cache_stats(cached)["lookups"], 0)
            self.assertEqual(
                normalized_cache(pack.build(cached)), normalized_cache(reference)
            )
            broken = copy.deepcopy(pack.mixed_plan)
            bad_byte = test_permutation("P4").table[ord("x")]
            removed = False
            for observer in broken["observers"]:
                for node in observer["nodes"]:
                    for edge in node["edges"][:]:
                        if edge == [bad_byte, -1]:
                            node["edges"].remove(edge)
                            removed = True
            self.assertTrue(removed)
            before = cache_stats(cached)
            with self.assertRaisesRegex(
                Exception, "outside the exported suffix domain"
            ):
                pack.build(cached, broken)
            after = cache_stats(cached)
            for key in ("entries", "inserts", "bytes", "key_bytes"):
                self.assertEqual(
                    after[key],
                    before[key],
                    "failed compilation may not publish partial results",
                )
            # A different Grammar ensures recovery executes a new compile; it is
            # not merely returning an already-built Python handle or context.
            fresh = prepare_case(
                self.xgr.Grammar.from_ebnf('root ::= "a" | "ab"'),
                ti,
                "P4",
                mixed_ti=pack.mixed_ti,
            )
            before_recovery = cache_stats(cached)
            recovered = fresh.build(cached)
            self.assertEqual(
                normalized_cache(recovered),
                normalized_cache(
                    fresh.build(new_compiler(pack.mixed_ti, enabled=False))
                ),
            )
            self.assertGreater(
                stats_delta(before_recovery, cache_stats(cached))["misses"], 0
            )
            zero = new_compiler(pack.mixed_ti, enabled=True, threads=threads, limit=0)
            for _ in range(2):
                self.assertEqual(
                    normalized_cache(pack.build(zero)), normalized_cache(reference)
                )
            zero_stats = cache_stats(zero)
            self.assertEqual(zero_stats["hits"], 0)
            self.assertEqual(zero_stats["entries"], 0)
            self.assertGreater(zero_stats["rejected_inserts"], 0)
            self.report["lifecycle"].append(
                {
                    "threads": threads,
                    "failure_before": before,
                    "failure_after": after,
                    "zero_budget": zero_stats,
                    "new_grammar_recovered": True,
                }
            )
        # Use many differently keyed tiny roots under a bounded native budget to
        # exercise actual LRU eviction rather than only insertion rejection.
        fixture = compiler_fixture("C_MAIN", profile_id="P4")
        ti = make_toy_tokenizer(fixture)
        probe = prepare_case(self.xgr.Grammar.from_ebnf(fixture.ebnf), ti, "P4")
        bounded = new_compiler(probe.mixed_ti, enabled=True, limit=262144)
        for variant in range(64):
            literal = "a" * 10 + format(variant, "06b").replace("0", "a").replace(
                "1", "b"
            )
            pack = prepare_case(
                self.xgr.Grammar.from_ebnf('root ::= "' + literal + '"'),
                ti,
                "P4",
                mixed_ti=probe.mixed_ti,
            )
            self.assertEqual(
                normalized_cache(pack.build(bounded)),
                normalized_cache(
                    pack.build(new_compiler(pack.mixed_ti, enabled=False))
                ),
            )
        statistics = cache_stats(bounded)
        self.assertGreater(statistics["inserts"], 0)
        self.assertGreater(statistics["evictions"], 0)
        self.report["lifecycle"].append({"bounded_eviction": statistics})
        self.report["completed_tests"].append(
            "clear_budget_eviction_atomic_failure_recovery"
        )

    def test_profiles_and_tokenizer_info_are_compiler_local(self):
        grammar = self.xgr.Grammar.from_ebnf('root ::= ("ab" | "ac")* "d"')
        compilers, packs = {}, {}
        for profile in ("P4", "P6"):
            pack = prepare_case(
                grammar, self.native_ti, profile, mixed_ti=self.mixed_tis[profile]
            )
            compiler = new_compiler(pack.mixed_ti, enabled=True)
            self.assertEqual(cache_stats(compiler)["entries"], 0)
            pack.build(compiler)
            compilers[profile], packs[profile] = compiler, pack
        before_p6 = cache_stats(compilers["P6"])
        packs["P4"].build(compilers["P4"])
        self.assertEqual(cache_stats(compilers["P6"]), before_p6)
        # A new TokenizerInfo with a different ID-to-byte assignment must get a
        # new compiler/cache even when the text Grammar is exactly the same.
        for vocab in ([b"a", b"b", b"ab", b"<eos>"], [b"b", b"a", b"ab", b"<eos>"]):
            ti = self.xgr.TokenizerInfo(
                vocab, vocab_type=self.xgr.VocabType.RAW, stop_token_ids=[3]
            )
            pack = prepare_case(self.xgr.Grammar.from_ebnf('root ::= "a"'), ti, "P4")
            compiler = new_compiler(pack.mixed_ti, enabled=True)
            self.assertEqual(cache_stats(compiler)["entries"], 0)
            cached = pack.build(compiler)
            self.assertEqual(cache_stats(compiler)["hits"], 0)
            self.compare_toy(
                new_compiler(ti, enabled=False).compile_grammar(pack.source), cached, ti
            )
            self.report["isolation"].append(
                {
                    "vocab_sha256": hashlib.sha256(
                        ti.serialize_json().encode()
                    ).hexdigest(),
                    "stats": cache_stats(compiler),
                }
            )
        self.report["completed_tests"].append("profile_and_TokenizerInfo_isolation")

    def test_runtime_settings_freeze_and_opt_in_diagnostics(self):
        manifest = json.loads(
            (ROOT / "artifacts/t03/e2e-inputs/e2e-manifest.json").read_text()
        )
        config = manifest["profiles"]["P4"]
        deployment = Path(config["deployment"]) / "tokenizer"
        mixed = MixedTokenizer.from_file(deployment / "mixed_tokenizer.json")
        handle = next(case for case in manifest["cases"] if case["fixture"] == "F05")[
            "handles"
        ]["P4"]

        def adapter():
            return SimpleNamespace(mixed=mixed, deployment_directory=deployment)

        base = {
            "MIXED_GRAMMAR_DIRECTORY": config["grammar_directory"],
            "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
            "MIXED_GRAMMAR_MAX_THREADS": "8",
            "MIXED_GRAMMAR_RULE_CACHE": "1",
            "MIXED_GRAMMAR_CACHE_LIMIT_BYTES": "67108864",
            "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "0",
        }
        with patch.dict(os.environ, base):
            with patch.dict(os.environ):
                os.environ.pop("MIXED_GRAMMAR_RULE_CACHE", None)
                default_compiler = MixedGrammarCompiler(
                    adapter(), mixed.model_vocab_size
                )
                self.assertFalse(default_compiler.rule_cache_enabled)
                default_compiler.compile_handle(handle)
                self.assertEqual(default_compiler.get_rule_cache_stats()["lookups"], 0)
                self.report["default_rule_cache_enabled"] = False
            compiler = MixedGrammarCompiler(adapter(), mixed.model_vocab_size)
            self.assertTrue(compiler.rule_cache_enabled)
            # This guard mocks only an optional observation method.  Actual
            # native compilation, caches and Matchers remain untouched.
            with patch.object(
                compiler._compiler,
                "get_byte_cache_stats",
                side_effect=AssertionError(
                    "disabled diagnostics must not read native stats"
                ),
            ):
                first = compiler.compile_handle(handle)
                self.assertIs(first, compiler.compile_handle(handle))
            self.assertGreater(compiler.get_rule_cache_stats()["inserts"], 0)
            for name, value in (
                ("MIXED_GRAMMAR_RULE_CACHE", "0"),
                ("MIXED_GRAMMAR_CACHE_LIMIT_BYTES", "-1"),
                ("MIXED_GRAMMAR_CACHE_DIAGNOSTICS", "1"),
            ):
                with (
                    patch.dict(os.environ, {name: value}),
                    self.assertRaises(ValueError),
                ):
                    compiler.compile_handle(handle)
            for value in ("-1", "0", "67108864"):
                with patch.dict(os.environ, {"MIXED_GRAMMAR_CACHE_LIMIT_BYTES": value}):
                    current = MixedGrammarCompiler(adapter(), mixed.model_vocab_size)
                    current.compile_handle(handle)
                    stats = current.get_rule_cache_stats()
                    self.assertEqual(stats["entries"] == 0, value == "0")
                    self.report["runtime_settings"].append(
                        {"limit": value, "stats": stats}
                    )
            with patch.dict(os.environ, {"MIXED_GRAMMAR_RULE_CACHE": "0"}):
                current = MixedGrammarCompiler(adapter(), mixed.model_vocab_size)
                self.assertFalse(current.rule_cache_enabled)
                current.compile_handle(handle)
                self.assertEqual(current.get_rule_cache_stats()["lookups"], 0)
            for name, values in {
                "MIXED_GRAMMAR_RULE_CACHE": ("", "true", "2", "01"),
                "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": ("", "true", "2"),
                "MIXED_GRAMMAR_CACHE_LIMIT_BYTES": (
                    "",
                    "-2",
                    "01",
                    "+1",
                    "1.0",
                    str(2**63),
                ),
            }.items():
                for value in values:
                    with (
                        patch.dict(os.environ, {name: value}),
                        self.assertRaises(ValueError),
                    ):
                        MixedGrammarCompiler(adapter(), mixed.model_vocab_size)
            with patch.dict(os.environ, {"MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "1"}):
                current = MixedGrammarCompiler(adapter(), mixed.model_vocab_size)
                with self.assertLogs("vllm.mixed_grammar", level="INFO") as logs:
                    current.compile_handle(handle)
                    current.compile_handle(handle)
                compile_logs = [
                    line
                    for line in logs.output
                    if "Mixed Grammar compiled handle=" in line
                ]
                self.assertEqual(
                    len(compile_logs),
                    1,
                    "only a real cold context build emits rule-cache evidence",
                )
        self.report["completed_tests"].append("runtime_settings_freeze_and_diagnostics")

    def test_known_native_defects_remain_rejected_with_cache_enabled(self):
        import torch

        from mixed_tokenizer.grammar_build import validate_source_schema
        from mixed_tokenizer.grammar_gate import semantic_gate

        for fixture, profile in (("F13", "P4"), ("F14", "P9"), ("F15", "P4")):
            pack = prepare_case(
                source_grammar(fixture),
                self.native_ti,
                profile,
                mixed_ti=self.mixed_tis[profile],
            )
            if fixture in ("F13", "F14"):
                with self.assertRaisesRegex(ValueError, fixture):
                    semantic_gate(pack.original_grammar)
            else:
                with self.assertRaises(ValueError):
                    validate_source_schema(
                        "json_schema",
                        {
                            "type": "string",
                            "minLength": 1,
                            "maxLength": 3,
                            "pattern": "^[a-c]+$",
                        },
                    )
            reference = new_compiler(self.native_ti, enabled=False).compile_grammar(
                pack.source
            )
            for threads in THREADS:
                compiler = new_compiler(pack.mixed_ti, enabled=True, threads=threads)
                pack.build(compiler)
                actual = pack.build(compiler)
                self.assertEqual(normalized_cache(reference), normalized_cache(actual))
                matchers = [
                    self.xgr.GrammarMatcher(value) for value in (reference, actual)
                ]
                masks = [self.xgr.allocate_token_bitmask(1, 248320) for _ in matchers]
                raw = {"F13": b"ba", "F14": b"\r\r\n", "F15": b'"aaaa"'}[fixture]
                ids = {"F13": [4494], "F14": [5744]}.get(
                    fixture,
                    self.tokenizer.encode(raw.decode(), add_special_tokens=False).ids,
                )
                for token_id in ids:
                    flags = [
                        matcher.fill_next_token_bitmask(mask)
                        for matcher, mask in zip(matchers, masks, strict=True)
                    ]
                    self.assertEqual(flags[0], flags[1])
                    self.assertTrue(torch.equal(*masks))
                    allowed = bool(
                        int(masks[0][0, token_id // 32]) & (1 << (token_id % 32))
                    )
                    accepted = [matcher.accept_token(token_id) for matcher in matchers]
                    self.assertEqual(accepted[0], accepted[1])
                    self.assertEqual(
                        (allowed, accepted[0]),
                        {
                            "F13": (True, False),
                            "F14": (False, True),
                            "F15": (True, True),
                        }[fixture],
                    )
                observation = semantic_oracle(fixture, raw)
                self.assertEqual(observation.complete_member, fixture == "F14")
                self.report["native_defects"].append(
                    {
                        "fixture": fixture,
                        "profile": profile,
                        "threads": threads,
                        "normal_admission": "REJECT",
                        "diagnostic": "REPRODUCES_NATIVE_DEFECT_NOT_SEMANTIC_PASS",
                        "cache_stats": cache_stats(compiler),
                    }
                )
        self.report["completed_tests"].append("native_defect_diagnostics_and_admission")


if __name__ == "__main__":
    unittest.main()
