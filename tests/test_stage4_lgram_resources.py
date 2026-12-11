"""Stage-4 native LLGuidance resource-limit and prepared-integrity tests."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

import torch
from llguidance import LLParserLimits, prepare_scheme3_grammar
from vllm.v1.structured_output.backend_guidance import Scheme3GuidanceGrammar

from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 248320


class Stage4LgramResourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = ROOT / "artifacts/t03/e2e/P6"
        cls.deployment = cls.bundle / "service"
        cls.source = ROOT / "artifacts/t03/source-qwen38-27b"
        cls.tempdir = tempfile.TemporaryDirectory(prefix="stage4-lgram-resources-")
        cls.grammars = Path(cls.tempdir.name) / "grammars"
        cls.grammars.mkdir()
        cls.old_environment = {
            key: os.environ.get(key)
            for key in ("MIXED_GRAMMAR_DIRECTORY", "MIXED_GRAMMAR_DEBUG_VALIDATION")
        }
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(cls.grammars)
        os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = "0"
        cls.compiler = MixedLLGuidanceCompiler(
            MixedVllmTokenizer(cls.deployment / "tokenizer"), VOCAB_SIZE
        )
        cls.native = (cls.source / "tokenizer.json").read_bytes()
        cls.mixed = (cls.deployment / "tokenizer/mixed_tokenizer.json").read_bytes()
        mapping = json.loads(
            (cls.bundle / "trusted-bundle/trusted/byte_permutation.json").read_text()
        )
        cls.permutation = base64.b64decode(mapping["table_base64"], validate=True)
        cls.grammar = serialize_llguidance_grammar(
            "regex", "a+", normalize_frontend_options("regex")
        )

    @classmethod
    def tearDownClass(cls):
        for key, value in cls.old_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls.tempdir.cleanup()

    def prepare(self, limits=None):
        prepared = prepare_scheme3_grammar(
            self.grammar,
            self.native,
            self.mixed,
            self.permutation,
            limits=limits,
        )
        handle = "lgram_" + hashlib.sha256(prepared).hexdigest()
        (self.grammars / (handle + ".json")).write_bytes(prepared)
        return handle, prepared

    def publish_bytes(self, prepared):
        handle = "lgram_" + hashlib.sha256(prepared).hexdigest()
        (self.grammars / (handle + ".json")).write_bytes(prepared)
        return handle

    def test_default_prepare_digest_and_real_matcher_accept(self):
        handle, prepared = self.prepare()
        self.assertEqual(handle, "lgram_" + hashlib.sha256(prepared).hexdigest())
        self.assertFalse(handle.startswith("mgram_"))
        matcher = self.compiler.create_matcher(handle)
        self.assertFalse(matcher.is_error())
        self.assertTrue(matcher.consume_tokens([64]))
        self.assertTrue(matcher.is_accepting())
        independent = self.compiler.create_matcher(handle)
        self.assertFalse(independent.is_accepting())
        self.assertTrue(independent.consume_tokens([64]))

    def test_prepare_resource_limits_reject_before_publication(self):
        for limits in (
            LLParserLimits(max_grammar_size=1),
            LLParserLimits(initial_lexer_fuel=1),
            LLParserLimits(max_lexer_states=1),
        ):
            with (
                self.subTest(limits=type(limits).__name__),
                self.assertRaises(ValueError),
            ):
                self.prepare(limits)

    def test_decode_step_fuel_fails_closed_and_sanitizes_logs(self):
        # Fuel=1 does not make this compiled-forcing path construct another
        # lexer expression in either native or deployed mode, so neither errors.
        # Zero deterministically exhausts the same runtime lexer-fuel budget
        # before any expression is constructed; preparation still succeeds.
        # This strengthens, rather than weakens, the fail-closed resource test.
        limits = LLParserLimits(step_lexer_fuel=0)
        from llguidance import LLMatcher
        from llguidance.hf import from_tokenizer
        from transformers import AutoTokenizer

        native_tokenizer = AutoTokenizer.from_pretrained(
            self.source, local_files_only=True
        )
        native = LLMatcher(
            from_tokenizer(native_tokenizer, VOCAB_SIZE), self.grammar, limits=limits
        )
        native.compute_bitmask()
        self.assertTrue(native.is_error())
        self.assertFalse(native.is_accepting())

        handle, _ = self.prepare(limits)
        matcher = self.compiler.create_matcher(handle)
        self.assertFalse(matcher.is_error())
        matcher.compute_bitmask()
        self.assertTrue(matcher.is_error())
        self.assertFalse(matcher.is_accepting())
        mask = matcher.compute_bitmask()
        allowed = {
            token
            for token in range(VOCAB_SIZE)
            if mask[token // 8] & (1 << (token % 8))
        }
        self.assertTrue(allowed)
        self.assertLessEqual(allowed, set(self.compiler.eos_token_ids))
        grammar = Scheme3GuidanceGrammar(
            matcher, VOCAB_SIZE, self.compiler.eos_token_ids
        )
        bitmask = torch.zeros((1, VOCAB_SIZE // 32), dtype=torch.int32)
        self.assertEqual(bitmask.numpy().tobytes(), bytes(len(mask)))
        with self.assertLogs(
            "vllm.v1.structured_output.backend_guidance", level="WARNING"
        ) as captured:
            grammar.fill_bitmask(bitmask, 0)
            self.assertEqual(bitmask.numpy().tobytes(), mask)
            self.assertFalse(grammar.accept_tokens("resource", [64]))
            self.assertEqual(grammar.validate_tokens([64]), [])
        logs = "\n".join(captured.output)
        self.assertIn("Prepared LLGuidance matcher entered an error state", logs)
        self.assertNotIn("a+", logs)
        self.assertNotIn("source-qwen38-27b", logs)
        self.assertNotIn("permutation", logs)

    def test_tampered_prepared_payload_binding_is_rejected(self):
        _, prepared = self.prepare()
        document = json.loads(prepared)
        digest = document["payload_sha256"]
        document["payload_sha256"] = ("0" if digest[0] != "0" else "1") + digest[1:]
        tampered = json.dumps(
            document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
        self.assertNotEqual(tampered, prepared)
        handle = self.publish_bytes(tampered)
        with self.assertRaises(ValueError):
            self.compiler.create_matcher(handle)


if __name__ == "__main__":
    unittest.main()
