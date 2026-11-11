"""Real prepared-artifact boundaries and native frontend admission regressions.

Run prepare_task03_e2e.py first. This suite uses the full target TokenizerInfo,
not a reduced substitute, and mutates only temporary copies of its artifacts.
"""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.codec import canonical_json, digest_json, load_json
from mixed_tokenizer.grammar_build import source_grammar, validate_source_schema
from mixed_tokenizer.grammar_runtime import (
    MixedGrammarCompiler,
    _validate_tokenizer_info,
    validate_mixed_handle,
)
from mixed_tokenizer.runtime import MixedTokenizer


class SourceAdmissionTests(unittest.TestCase):
    def test_native_unsupported_schema_features_remain_rejected(self):
        sources = (
            {"type": "array", "items": {"type": "integer"}, "uniqueItems": True},
            {"type": "number", "multipleOf": 3},
            {"allOf": [{"type": "string"}, {"enum": ["yes", "no"]}]},
            {"type": "string", "pattern": "^[a-c]+$", "maxLength": 3},
            {"type": "object", "properties": {}, "propertyNames": {"pattern": "a"}},
            {"pattern": "a+", "maxLength": 1},
            {"properties": {"x": {"format": "date", "minLength": 1}}},
        )
        for source in sources:
            with self.subTest(source=source), self.assertRaises(ValueError):
                validate_source_schema("json_schema", source)

    def test_valid_agent_source_and_keyword_names_are_allowed(self):
        from task03_fixtures import grammar_fixture

        fixture = grammar_fixture("F11")
        validate_source_schema(fixture["format"], fixture["source"])
        validate_source_schema(
            "json_schema",
            {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "maxLength": {"type": "integer"},
                },
                "required": ["pattern", "maxLength"],
                "additionalProperties": False,
            },
        )

    def test_json_nesting_and_explicit_regex_nul_are_rejected(self):
        from vllm.exceptions import VLLMValidationError

        nested = {"type": "string"}
        for _ in range(100):
            nested = {"properties": {"x": nested}}
        with self.assertRaises(VLLMValidationError):
            validate_source_schema("json_schema", nested)
        with self.assertRaisesRegex(ValueError, "NUL"):
            source_grammar("regex", "a\x00b")


class PreparedRuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", root / "artifacts/t03/e2e-inputs"
            )
        )
        manifest = load_json(inputs / "e2e-manifest.json")
        profile = manifest["profiles"]["P4"]
        deployment = Path(profile["deployment"]) / "tokenizer"
        cls.mixed = MixedTokenizer.from_file(deployment / "mixed_tokenizer.json")
        cls.profile = load_json(deployment / "grammar_profile.json")
        cls.handle = next(row for row in manifest["cases"] if row["fixture"] == "F05")[
            "handles"
        ]["P4"]
        directory = Path(profile["grammar_directory"])
        cls.grammar = load_json(directory / (cls.handle + ".json"))
        cls.diagnostic = load_json(directory / (profile["diagnostic_handle"] + ".json"))

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.adapter = SimpleNamespace(
            mixed=self.mixed, deployment_directory=self.directory
        )
        (self.directory / "grammar_profile.json").write_bytes(
            canonical_json(self.profile)
        )
        self._publish(self.grammar)
        environment = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": str(self.directory),
                # Historical corruption checks are retained as opt-in producer
                # diagnostics; default snapshot behavior has its own suite.
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "1",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)

    def _publish(self, envelope):
        handle = "mgram_" + envelope["sha256"]
        (self.directory / (handle + ".json")).write_bytes(canonical_json(envelope))
        return handle

    def _mutated(self, change):
        document = copy.deepcopy(self.grammar)
        change(document["payload"])
        document["sha256"] = digest_json(document["payload"])
        return self._publish(document)

    def test_full_hf_padding_preserved_but_not_promoted_to_tokens(self):
        original = self.profile["payload"]["tokenizer_info"]
        self.assertEqual(len(original["decoded_vocab"]), self.mixed.model_vocab_size)
        _validate_tokenizer_info(original, self.mixed)
        first = self.mixed.real_token_count
        for mutation in ("nonempty", "regular", "not_special"):
            with self.subTest(mutation=mutation):
                info = copy.deepcopy(original)
                if mutation == "nonempty":
                    info["decoded_vocab"][first] = "x"
                elif mutation == "regular":
                    info["sorted_decoded_vocab"].append([first, ""])
                    info["trie_subtree_nodes_range"].append(
                        len(info["sorted_decoded_vocab"])
                    )
                else:
                    info["special_token_ids"].remove(first)
                with self.assertRaises(ValueError):
                    _validate_tokenizer_info(info, self.mixed)

    def test_diagnostic_profile_version_and_source_ast_rejected(self):
        diagnostic = self._publish(self.diagnostic)
        with self.assertRaises(ValueError):
            validate_mixed_handle(self.adapter, diagnostic)
        mutations = (
            lambda p: p.update(profile_id="00000000-0000-4000-8000-000000000000"),
            lambda p: p.update(serializer_version="future"),
            lambda p: p["grammar_json"]["rules"][0].__setitem__(0, "original_name"),
            lambda p: p["plan_json"]["intervals"].pop(),
        )
        for change in mutations:
            handle = self._mutated(change)
            with self.subTest(handle=handle), self.assertRaises(ValueError):
                validate_mixed_handle(self.adapter, handle)

    def test_native_rebuild_reuse_and_per_request_matcher_isolation(self):
        import xgrammar as xgr

        compiler = MixedGrammarCompiler(self.adapter, self.mixed.model_vocab_size)
        compiled = compiler.compile_handle(self.handle)
        self.assertIs(compiler.compile_handle(self.handle), compiled)
        first, second = xgr.GrammarMatcher(compiled), xgr.GrammarMatcher(compiled)
        # Original byte d has the same ID after permutation. This fixture is
        # (ab|ac)*d, so a one-token d completes only the first request.
        from tokenizers import Tokenizer

        source = Path(os.environ["MIXED_TOKENIZER_SOURCE_DIR"])
        token_id = (
            Tokenizer.from_file(str(source / "tokenizer.json"))
            .encode("d", add_special_tokens=False)
            .ids[0]
        )
        self.assertTrue(first.accept_token(token_id))
        self.assertTrue(first.is_completed())
        self.assertFalse(second.is_completed())

    def test_cached_result_does_not_hide_disk_corruption_or_profile_rotation(self):
        compiler = MixedGrammarCompiler(self.adapter, self.mixed.model_vocab_size)
        compiler.compile_handle(self.handle)
        path = self.directory / (self.handle + ".json")
        document = copy.deepcopy(self.grammar)
        document["payload"]["plan_json"]["ascii_bytes"][0] ^= 1
        path.write_bytes(canonical_json(document))
        with self.assertRaises(ValueError):
            compiler.compile_handle(self.handle)
        self._publish(self.grammar)
        rotated = copy.deepcopy(self.profile)
        rotated["payload"]["profile_id"] = "00000000-0000-4000-8000-000000000000"
        rotated["sha256"] = digest_json(rotated["payload"])
        (self.directory / "grammar_profile.json").write_bytes(canonical_json(rotated))
        with self.assertRaises(ValueError):
            compiler.compile_handle(self.handle)


if __name__ == "__main__":
    unittest.main()
