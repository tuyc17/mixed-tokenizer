"""Actual minimal/debug CompiledGrammar and Matcher equivalence.

This suite builds both sides independently through the real patched compiler.
No compiled result, token cache or mask is copied from one side to the other.
Fixed original-text witnesses are tokenized with the pinned complete tokenizer;
comparison always covers every model-vocabulary bit, including padding slots.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_task03_grammar import normalized_cache

from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.grammar_runtime import (
    MixedGrammarCompiler,
    validate_mixed_handle,
)
from mixed_tokenizer.runtime import MixedTokenizer

WITNESSES = {
    "F05": "abac" * 8 + "d",
    "F07": '{"ok":true,"v":"中"}',
    "F11": '{"action":"run_tests","path":"tests/unit_test.py"}',
    "F12": "é中😀é中😀!",
}


class ValidationEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import xgrammar as xgr
        from tokenizers import Tokenizer

        cls.xgr = xgr
        cls.root = Path(__file__).resolve().parents[1]
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", cls.root / "artifacts/t03/e2e-inputs"
            )
        )
        cls.manifest = load_json(inputs / "e2e-manifest.json")
        source = os.environ.get("MIXED_TOKENIZER_SOURCE_DIR")
        if not source:
            raise RuntimeError("set MIXED_TOKENIZER_SOURCE_DIR to the pinned tokenizer")
        tokenizer_path = Path(source) / "tokenizer.json"
        cls.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        cls.mixed = {}
        cls.handles = {}
        for profile in ("P4", "P6"):
            config = cls.manifest["profiles"][profile]
            deployment = Path(config["deployment"]) / "tokenizer"
            cls.mixed[profile] = MixedTokenizer.from_file(
                deployment / "mixed_tokenizer.json"
            )
            cls.handles[profile] = {
                fixture: next(
                    case for case in cls.manifest["cases"] if case["fixture"] == fixture
                )["handles"][profile]
                for fixture in WITNESSES
            }
        cls.report = {
            "status": "RUNNING",
            "scope": "real minimal/debug mixed compilation, complete target vocabulary",
            "compiler_mocked": False,
            "matcher_mocked": False,
            "tokenizer_sha256": hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
            "pairs": [],
            "binding_guards": [],
        }

    @classmethod
    def tearDownClass(cls):
        cls.report["status"] = (
            "PASS"
            if len(cls.report["pairs"]) == 8 and len(cls.report["binding_guards"]) == 2
            else "INCOMPLETE"
        )
        cls.report["compiled_cache_pairs"] = len(cls.report["pairs"])
        cls.report["full_mask_comparisons"] = sum(
            row["full_mask_comparisons"] for row in cls.report["pairs"]
        )
        cls.report["accept_result_comparisons"] = sum(
            row["accept_result_comparisons"] for row in cls.report["pairs"]
        )
        output = Path(
            os.environ.get(
                "MIXED_GRAMMAR_EQUIVALENCE_REPORT",
                cls.root / "artifacts/t03/validation-optimization/equivalence.json",
            )
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(cls.report, ensure_ascii=False, indent=2) + "\n")

    def test_actual_compiled_caches_and_matcher_lifecycle_match_between_modes(self):
        for profile in ("P4", "P6"):
            config = self.manifest["profiles"][profile]
            width = self.mixed[profile].model_vocab_size
            self.assertEqual(width, 248320)
            contexts = {}
            owners = []
            for mode in ("0", "1"):
                # Different tokenizer instances guarantee independently built
                # native compilers and eliminate shared compiled-context reuse.
                adapter = SimpleNamespace(
                    mixed=self.mixed[profile],
                    deployment_directory=Path(config["deployment"]) / "tokenizer",
                )
                with patch.dict(
                    os.environ,
                    {
                        "MIXED_GRAMMAR_DIRECTORY": config["grammar_directory"],
                        "MIXED_GRAMMAR_DEBUG_VALIDATION": mode,
                    },
                ):
                    compiler = MixedGrammarCompiler(adapter, width)
                    contexts[mode] = {
                        fixture: compiler.compile_handle(self.handles[profile][fixture])
                        for fixture in WITNESSES
                    }
                    owners.append(compiler)
            for fixture, text in WITNESSES.items():
                with self.subTest(profile=profile, fixture=fixture):
                    minimal, debug = contexts["0"][fixture], contexts["1"][fixture]
                    self.assertIsNot(minimal, debug)
                    left_cache = normalized_cache(minimal)
                    self.assertEqual(left_cache, normalized_cache(debug))
                    ids = self.tokenizer.encode(text, add_special_tokens=False).ids
                    self.assertTrue(ids)
                    row = self.compare_matchers(minimal, debug, ids, width)
                    row.update(
                        profile=profile,
                        fixture=fixture,
                        witness=text,
                        token_ids=ids,
                        normalized_cache_entries=len(left_cache),
                        normalized_cache_sha256=hashlib.sha256(
                            canonical_json(left_cache)
                        ).hexdigest(),
                    )
                    self.report["pairs"].append(row)
            # Keep native compiler/TI owners alive until their complete matrix
            # finishes, even though native CompiledGrammar also retains inputs.
            self.assertEqual(len(owners), 2)

    def compare_matchers(self, minimal, debug, ids, width):
        import torch

        matchers = [
            self.xgr.GrammarMatcher(context, max_rollback_tokens=len(ids) + 2)
            for context in (minimal, debug)
        ]
        masks = [self.xgr.allocate_token_bitmask(1, width) for _ in matchers]
        row = {
            "mask_width": width,
            "mask_words": masks[0].shape[1],
            "full_mask_comparisons": 0,
            "accept_result_comparisons": 0,
            "rollback_operations_per_matcher": 0,
            "reset_operations_per_matcher": 0,
        }
        self.assertEqual(row["mask_words"], 7760)

        def compare_mask():
            apply = [
                matcher.fill_next_token_bitmask(mask)
                for matcher, mask in zip(matchers, masks, strict=True)
            ]
            self.assertEqual(apply[0], apply[1])
            self.assertTrue(torch.equal(*masks))
            self.assertEqual(matchers[0].is_completed(), matchers[1].is_completed())
            self.assertEqual(matchers[0].is_terminated(), matchers[1].is_terminated())
            row["full_mask_comparisons"] += 1
            return masks[0].clone()

        def accept(token_id):
            results = [matcher.accept_token(token_id) for matcher in matchers]
            row["accept_result_comparisons"] += 1
            self.assertEqual(results, [True, True])
            self.assertEqual(matchers[0].is_completed(), matchers[1].is_completed())
            self.assertEqual(matchers[0].is_terminated(), matchers[1].is_terminated())

        current = initial = compare_mask()
        for token_id in ids:
            self.assertTrue(int(current[0, token_id // 32]) & (1 << (token_id % 32)))
            accept(token_id)
            after = compare_mask()
            for matcher in matchers:
                matcher.rollback(1)
            row["rollback_operations_per_matcher"] += 1
            restored = compare_mask()
            self.assertTrue(torch.equal(restored, current))
            accept(token_id)
            current = compare_mask()
            self.assertTrue(torch.equal(current, after))
        self.assertTrue(all(matcher.is_completed() for matcher in matchers))
        self.assertFalse(any(matcher.is_terminated() for matcher in matchers))
        stop_id = 248046  # Frozen TokenizerInfo stop identity in the T03 profile.
        self.assertTrue(int(current[0, stop_id // 32]) & (1 << (stop_id % 32)))
        accept(stop_id)
        self.assertTrue(all(matcher.is_terminated() for matcher in matchers))
        for matcher in matchers:
            matcher.rollback(1)
        row["rollback_operations_per_matcher"] += 1
        self.assertTrue(torch.equal(compare_mask(), current))
        self.assertFalse(any(matcher.is_terminated() for matcher in matchers))
        for matcher in matchers:
            matcher.reset()
        row["reset_operations_per_matcher"] += 1
        self.assertTrue(torch.equal(compare_mask(), initial))
        self.assertFalse(any(matcher.is_completed() for matcher in matchers))
        return row

    def test_real_p6_grammar_cannot_enter_p4_registry(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            p4 = self.manifest["profiles"]["P4"]
            p6 = self.manifest["profiles"]["P6"]
            handle = self.handles["P6"]["F05"]
            (directory / (handle + ".json")).write_bytes(
                (Path(p6["grammar_directory"]) / (handle + ".json")).read_bytes()
            )
            for mode in ("0", "1"):
                adapter = SimpleNamespace(
                    mixed=self.mixed["P4"],
                    deployment_directory=Path(p4["deployment"]) / "tokenizer",
                )
                with (
                    patch.dict(
                        os.environ,
                        {
                            "MIXED_GRAMMAR_DIRECTORY": str(directory),
                            "MIXED_GRAMMAR_DEBUG_VALIDATION": mode,
                        },
                    ),
                    self.assertRaisesRegex(ValueError, "profile identity mismatch"),
                ):
                    validate_mixed_handle(adapter, handle)
            self.report["binding_guards"].append(
                "real_P6_handle_rejected_by_P4_both_modes"
            )

    def test_new_instance_rejects_changed_grammar_with_unchanged_profile(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            config = self.manifest["profiles"]["P4"]
            original_profile = (
                Path(config["deployment"]) / "tokenizer/grammar_profile.json"
            ).read_bytes()
            (directory / "grammar_profile.json").write_bytes(original_profile)
            handle = self.handles["P4"]["F05"]
            grammar = load_json(Path(config["grammar_directory"]) / (handle + ".json"))
            path = directory / (handle + ".json")
            path.write_bytes(canonical_json(grammar))
            with patch.dict(
                os.environ,
                {
                    "MIXED_GRAMMAR_DIRECTORY": str(directory),
                    "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                },
            ):
                old_adapter = SimpleNamespace(
                    mixed=self.mixed["P4"], deployment_directory=directory
                )
                validate_mixed_handle(old_adapter, handle)
                changed = copy.deepcopy(grammar)
                changed["payload"]["plan_json"]["ascii_bytes"][0] ^= 1
                path.write_bytes(canonical_json(changed))
                validate_mixed_handle(old_adapter, handle)
                new_adapter = SimpleNamespace(
                    mixed=self.mixed["P4"], deployment_directory=directory
                )
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    validate_mixed_handle(new_adapter, handle)
                self.assertEqual(
                    (directory / "grammar_profile.json").read_bytes(), original_profile
                )
            self.report["binding_guards"].append(
                "new_instance_rejects_changed_grammar_with_valid_profile"
            )


if __name__ == "__main__":
    unittest.main()
