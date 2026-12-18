"""Real P4/P6/P7-P10 coverage for the Stage-3 LLGuidance production path."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from llguidance import LLMatcher
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.exceptions import VLLMValidationError
from vllm.v1.structured_output.backend_guidance import (
    GuidanceBackend,
    Scheme3GuidanceGrammar,
)
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.grammar_build import build_grammar, source_grammar
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler, validate_mixed_handle
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(
    os.environ.get(
        "SCHEME3_TEST_ARTIFACTS",
        "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03",
    )
)
EXTRA_ROOT_VALUE = os.environ.get("SCHEME3_EXTRA_ARTIFACTS")
EXTRA_ROOT = Path(EXTRA_ROOT_VALUE) if EXTRA_ROOT_VALUE else None
BASE_PROFILES = ("P4", "P6")
EXTRA_PROFILES = ("P7", "P8", "P9", "P10")
PROFILES = BASE_PROFILES + (EXTRA_PROFILES if EXTRA_ROOT else ())
VOCAB_SIZE = 248320
SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "pattern": "^[A-Za-z0-9 é中文-]+$"},
        "code": {"type": "string", "pattern": '^[a-z0-9\\\\\\"\\n-]+$'},
        "n": {"type": "number", "multipleOf": 3},
    },
    "required": ["name", "code", "n"],
    "additionalProperties": False,
}
DOCUMENT = '{"name":"Aé中文-9","code":"a0\\n\\\\\\"","n":12}'


def paths(profile: str):
    if profile in BASE_PROFILES:
        base = ROOT / "e2e" / profile
        return (
            base / "trusted-bundle/runtime/mixed_tokenizer.json",
            base / "trusted-bundle/trusted/byte_permutation.json",
            base / "service/tokenizer/grammar_profile.json",
            base / "service/tokenizer",
        )
    assert EXTRA_ROOT is not None
    base = EXTRA_ROOT / profile / "trusted-bundle"
    return (
        base / "runtime/mixed_tokenizer.json",
        base / "trusted/byte_permutation.json",
        base / "runtime/no-xgrammar-profile.json",
        None,
    )


def allowed(bitmask: bytes, token_id: int) -> bool:
    offset = (token_id // 32) * 4
    word = int.from_bytes(bitmask[offset : offset + 4], "little")
    return bool(word & (1 << (token_id % 32)))


class RealDualBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        required = [ROOT / "source-qwen38-27b"]
        for profile in PROFILES:
            artifact, mapping, _, deployment = paths(profile)
            required.extend((artifact, mapping))
            if deployment is not None:
                required.append(deployment)
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise unittest.SkipTest(f"real Scheme-3 fixtures unavailable: {missing}")
        cls.temporary = tempfile.TemporaryDirectory(prefix="scheme3-stage3-real-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        cls.fixtures = {}
        for profile in PROFILES:
            artifact, mapping, profile_path, deployment = paths(profile)
            output = cls.work / profile / "grammars"
            result = build_grammar(
                ROOT / "source-qwen38-27b",
                artifact,
                mapping,
                profile_path,
                "json_schema",
                SCHEMA,
                output,
                backend="auto",
            )
            if deployment is None:
                deployment = build_tokenizer_deployment(
                    artifact, cls.work / profile / "deployment"
                )
            runtime = MixedTokenizer.from_file(artifact)
            prepared = Path(result["path"]).read_bytes()
            cls.fixtures[profile] = {
                "artifact": artifact,
                "mapping": mapping,
                "result": result,
                "runtime": runtime,
                "adapter": MixedVllmTokenizer(deployment),
                "prepared": prepared,
                "directory": output,
            }

    def tokens_for(self, profile: str, text: str) -> list[int]:
        fixture = self.fixtures[profile]
        mapping = json.loads(fixture["mapping"].read_text())
        permutation = base64.b64decode(mapping["table_base64"], validate=True)
        return fixture["runtime"].encode_segment(text.encode().translate(permutation))

    def token_history(self, profile: str) -> list[int]:
        return self.tokens_for(profile, DOCUMENT)

    def check_profile(self, profile: str):
        fixture = self.fixtures[profile]
        result = fixture["result"]
        handle = result["handle"]
        self.assertEqual(result["backend"], "guidance")
        self.assertEqual(result["selection"], "auto_fallback")
        self.assertEqual(result["fallback_reason"], "native-json-schema-feature")
        self.assertTrue(handle.startswith("lgram_"))
        self.assertEqual(hashlib.sha256(fixture["prepared"]).hexdigest(), handle[6:])
        for private_marker in (b"multipleOf", b"additionalProperties", b"table_base64"):
            self.assertNotIn(private_marker, fixture["prepared"])
        self.assertEqual(
            sorted(path.name for path in fixture["directory"].glob("*.json")),
            [handle + ".json"],
        )
        adapter = fixture["adapter"]
        with patch.dict(
            os.environ,
            {"MIXED_GRAMMAR_DIRECTORY": str(fixture["directory"])},
            clear=False,
        ):
            self.assertEqual(validate_mixed_handle(adapter, handle), "guidance")
            compiler = MixedLLGuidanceCompiler(adapter, VOCAB_SIZE)
            env = compiler._env
            matcher = compiler.create_matcher(handle)
            independent = compiler.create_matcher(handle)
            self.assertIs(compiler._env, env)
            self.assertIsNot(matcher, independent)
        oracle = LLMatcher.from_scheme3(
            fixture["artifact"].read_bytes(), fixture["prepared"]
        )
        initial = matcher.compute_bitmask()
        self.assertEqual(initial, independent.compute_bitmask())
        self.assertEqual(initial, oracle.compute_bitmask())
        self.assertEqual(len(initial), VOCAB_SIZE // 32 * 4)
        tokens = self.token_history(profile)
        self.assertEqual(matcher.validate_tokens(tokens), len(tokens))
        self.assertTrue(matcher.consume_token(tokens[0]))
        self.assertEqual(independent.compute_bitmask(), initial)
        self.assertTrue(matcher.rollback(1))
        self.assertEqual(matcher.compute_bitmask(), initial)
        for index, token in enumerate(tokens):
            self.assertTrue(
                allowed(matcher.compute_bitmask(), token),
                f"{profile}: token {token} masked at prefix {index}",
            )
            self.assertTrue(matcher.consume_token(token))
            self.assertFalse(matcher.is_error(), matcher.get_error())
        self.assertTrue(matcher.is_accepting())
        stopped = matcher.deep_copy()
        # The deployed stock-HF policy uses primary tokenizer EOS. Generation
        # EOS 248044 remains an outer request stop, not a matcher terminal.
        self.assertTrue(stopped.consume_token(248046))
        self.assertTrue(stopped.is_stopped())
        self.assertTrue(matcher.rollback(1))
        self.assertFalse(matcher.is_accepting())
        self.assertTrue(matcher.consume_token(tokens[-1]))
        self.assertTrue(matcher.reset())
        self.assertEqual(matcher.compute_bitmask(), initial)
        self.assertTrue(matcher.consume_tokens(tokens))
        self.assertTrue(matcher.is_accepting())

    def test_real_p4_p6_auto_lgram_runtime(self):
        for profile in BASE_PROFILES:
            with self.subTest(profile=profile):
                self.check_profile(profile)

    def test_real_p7_p10_auto_lgram_runtime(self):
        if EXTRA_ROOT is None:
            self.skipTest("SCHEME3_EXTRA_ARTIFACTS is required for P7-P10")
        for profile in EXTRA_PROFILES:
            with self.subTest(profile=profile):
                self.check_profile(profile)

    def test_real_p6_vllm_guidance_mask_consume_rollback_reset(self):
        fixture = self.fixtures["P6"]
        handle = fixture["result"]["handle"]
        adapter = fixture["adapter"]
        engine = SimpleNamespace(
            structured_outputs_config=StructuredOutputsConfig(backend="auto"),
            speculative_config=None,
            model_config=SimpleNamespace(
                try_get_generation_config=lambda: {"eos_token_id": [5, 6]}
            ),
        )
        with patch.dict(
            os.environ,
            {"MIXED_GRAMMAR_DIRECTORY": str(fixture["directory"])},
            clear=False,
        ):
            backend = GuidanceBackend(engine, adapter, VOCAB_SIZE)
            stops = set(adapter.mixed.control_ids["generation_eos"])
            grammar = backend.compile_grammar(
                StructuredOutputOptions.SERIALIZED_GRAMMAR,
                handle,
                stop_token_ids=stops,
            )
            bitmask = backend.allocate_token_bitmask(1)
            grammar.fill_bitmask(bitmask, 0)
            self.assertEqual(tuple(bitmask.shape), (1, VOCAB_SIZE // 32))
            token = self.token_history("P6")[0]
            self.assertEqual(grammar.validate_tokens([token]), [token])
            self.assertTrue(grammar.accept_tokens("real-p6", [token]))
            grammar.rollback(1)
            grammar.reset()
            reset_mask = backend.allocate_token_bitmask(1)
            grammar.fill_bitmask(reset_mask, 0)
            self.assertTrue((reset_mask == bitmask).all())
            with self.assertRaises(VLLMValidationError):
                backend.compile_grammar(
                    StructuredOutputOptions.SERIALIZED_GRAMMAR,
                    handle,
                    stop_token_ids=stops | {1},
                )

    def test_real_p6_default_exact_and_explicit_relaxed_vllm(self):
        from mixed_tokenizer.trusted_constraints import (
            EXACT_GUIDANCE_SEMANTICS,
            RELAXED_GUIDANCE_SEMANTICS,
            GrammarSpec,
            TrustedGrammarFactory,
        )

        artifact, mapping, profile, deployment = paths("P6")
        adapter = MixedVllmTokenizer(deployment)
        output = self.work / "P6" / "request-semantics-e2e"
        factory = TrustedGrammarFactory(
            source_dir=ROOT / "source-qwen38-27b",
            artifact=artifact,
            trusted_map=mapping,
            profile=profile,
            output_dir=output,
            backend="guidance",
        )
        spec = GrammarSpec("json_schema", SCHEMA)
        default = factory.compile(spec)
        explicit = factory.compile(GrammarSpec("json_schema", SCHEMA, semantics="exact"))
        relaxed = factory.compile(GrammarSpec("json_schema", SCHEMA, semantics="relaxed"))
        self.assertEqual(default["semantics"], EXACT_GUIDANCE_SEMANTICS)
        self.assertEqual(explicit["semantics"], EXACT_GUIDANCE_SEMANTICS)
        self.assertEqual(default["handle"], explicit["handle"])
        self.assertEqual(relaxed["semantics"], RELAXED_GUIDANCE_SEMANTICS)
        self.assertNotEqual(default["handle"], relaxed["handle"])

        stops = set(adapter.mixed.control_ids["generation_eos"])
        engine = SimpleNamespace(
            structured_outputs_config=StructuredOutputsConfig(backend="auto"),
            speculative_config=None,
            model_config=SimpleNamespace(
                try_get_generation_config=lambda: {"eos_token_id": sorted(stops)}
            ),
        )
        tokens = self.token_history("P6")
        for result in (default, relaxed):
            with self.subTest(semantics=result["semantics"]), patch.dict(
                os.environ,
                {
                    "MIXED_GRAMMAR_DIRECTORY": str(output),
                    "MIXED_GRAMMAR_PROCESS_ISOLATION": "0",
                },
                clear=False,
            ):
                backend = GuidanceBackend(engine, adapter, VOCAB_SIZE)
                grammar = backend.compile_grammar(
                    StructuredOutputOptions.SERIALIZED_GRAMMAR,
                    result["handle"],
                    stop_token_ids=stops,
                )
                initial = grammar.ll_matcher.compute_bitmask()
                for token in tokens:
                    self.assertTrue(
                        allowed(grammar.ll_matcher.compute_bitmask(), token),
                        f"{result['semantics']}: token {token} masked",
                    )
                    self.assertTrue(grammar.accept_tokens("request-semantics", [token]))
                self.assertTrue(grammar.ll_matcher.is_accepting())
                grammar.rollback(1)
                grammar.reset()
                self.assertEqual(grammar.ll_matcher.compute_bitmask(), initial)

    def test_real_p6_json_string_direct_and_auto_fallback(self):
        artifact, mapping, profile, deployment = paths("P6")
        source = json.dumps(
            {
                "type": "object",
                "properties": {"n": {"type": "number", "multipleOf": 0.25}},
                "required": ["n"],
                "additionalProperties": False,
            }
        )
        results = {}
        for backend in ("guidance", "auto"):
            output = self.work / "P6" / f"json-string-{backend}"
            result = build_grammar(
                ROOT / "source-qwen38-27b",
                artifact,
                mapping,
                profile,
                "json_schema",
                source,
                output,
                backend=backend,
            )
            results[backend] = (result, Path(result["path"]).read_bytes(), output)
        self.assertEqual(results["guidance"][0]["selection"], "explicit")
        self.assertEqual(results["auto"][0]["selection"], "auto_fallback")
        self.assertEqual(
            results["auto"][0]["fallback_reason"], "native-json-schema-feature"
        )
        self.assertEqual(results["guidance"][1], results["auto"][1])
        result, _, output = results["auto"]
        with patch.dict(
            os.environ, {"MIXED_GRAMMAR_DIRECTORY": str(output)}, clear=False
        ):
            matcher = MixedLLGuidanceCompiler(
                MixedVllmTokenizer(deployment), VOCAB_SIZE
            ).create_matcher(result["handle"])
        tokens = self.tokens_for("P6", '{"n":1.50}')
        self.assertTrue(matcher.consume_tokens(tokens))
        self.assertTrue(matcher.is_accepting())

    def test_real_p6_explicit_guidance_text_frontends(self):
        artifact, mapping, profile, deployment = paths("P6")
        output = self.work / "P6" / "explicit-guidance-frontends"
        adapter = MixedVllmTokenizer(deployment)
        cases = (
            ("regex", "a+", "aaa"),
            ("lark", 'start: "a"+', "aaa"),
            ("grammar", 'start: "a"+', "aaa"),
            ("ebnf", 'start ::= "a"+', "aaa"),
            ("choice", ["a", "bbb"], "bbb"),
        )
        with patch.dict(
            os.environ, {"MIXED_GRAMMAR_DIRECTORY": str(output)}, clear=False
        ):
            compiler = None
            for kind, source, document in cases:
                with self.subTest(kind=kind):
                    result = build_grammar(
                        ROOT / "source-qwen38-27b",
                        artifact,
                        mapping,
                        profile,
                        kind,
                        source,
                        output,
                        backend="guidance",
                    )
                    self.assertEqual(result["selection"], "explicit")
                    if compiler is None:
                        compiler = MixedLLGuidanceCompiler(adapter, VOCAB_SIZE)
                    matcher = compiler.create_matcher(result["handle"])
                    tokens = self.tokens_for("P6", document)
                    self.assertEqual(matcher.validate_tokens(tokens), len(tokens))
                    self.assertTrue(matcher.consume_tokens(tokens))
                    self.assertTrue(matcher.is_accepting())

    def test_real_p6_structural_tag_auto_xgrammar_native_mixed(self):
        import torch
        import xgrammar as xgr
        from transformers import AutoTokenizer

        artifact, mapping, profile, deployment = paths("P6")
        output = self.work / "P6" / "structural-tag"
        source = {
            "triggers": ["<tool>"],
            "structures": [
                {
                    "begin": "<tool>",
                    "schema": {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                    "end": "</tool>",
                }
            ],
        }
        result = build_grammar(
            ROOT / "source-qwen38-27b", artifact, mapping, profile,
            "structural_tag", source, output, backend="auto",
        )
        self.assertEqual(result["backend"], "xgrammar")
        self.assertEqual(result["selection"], "auto")
        self.assertNotIn("fallback_reason", result)
        self.assertTrue(result["handle"].startswith("mgram_"))
        string_result = build_grammar(
            ROOT / "source-qwen38-27b", artifact, mapping, profile,
            "structural_tag", json.dumps(source),
            self.work / "P6" / "structural-tag-string", backend="auto",
        )
        self.assertEqual(string_result["backend"], "xgrammar")
        self.assertEqual(string_result["selection"], "auto")
        self.assertNotIn("fallback_reason", string_result)
        self.assertEqual(
            Path(string_result["path"]).read_bytes(), Path(result["path"]).read_bytes()
        )

        adapter = MixedVllmTokenizer(deployment)
        native_tokenizer = AutoTokenizer.from_pretrained(
            ROOT / "source-qwen38-27b", local_files_only=True
        )
        info = xgr.TokenizerInfo.from_huggingface(
            native_tokenizer, vocab_size=VOCAB_SIZE
        )
        native = xgr.GrammarCompiler(
            info, max_threads=1, cache_enabled=False
        ).compile_grammar(
            source_grammar("structural_tag", source, tokenizer_info=info)
        )
        with patch.dict(
            os.environ, {"MIXED_GRAMMAR_DIRECTORY": str(output)}, clear=False
        ):
            self.assertEqual(validate_mixed_handle(adapter, result["handle"]), "xgrammar")
            mixed = MixedGrammarCompiler(
                adapter, VOCAB_SIZE, experimental_unproven=False
            ).compile_handle(result["handle"])
        left, right = xgr.GrammarMatcher(native), xgr.GrammarMatcher(mixed)
        document = '<tool>{"value":1}</tool>'
        tokens = self.tokens_for("P6", document)
        self.assertEqual(
            tokens, native_tokenizer.encode(document, add_special_tokens=False)
        )
        for index, token in enumerate(tokens):
            masks = [xgr.allocate_token_bitmask(1, VOCAB_SIZE) for _ in range(2)]
            applied = [
                matcher.fill_next_token_bitmask(bitmask)
                for matcher, bitmask in zip((left, right), masks)
            ]
            self.assertEqual(applied[0], applied[1])
            self.assertTrue(
                torch.equal(masks[0], masks[1]),
                f"native/mixed structural-tag mask differs at prefix {index}",
            )
            self.assertTrue(left.accept_token(token))
            self.assertTrue(right.accept_token(token))
            self.assertEqual(
                (left.is_completed(), left.is_terminated()),
                (right.is_completed(), right.is_terminated()),
            )
        self.assertTrue(left.is_completed() and right.is_completed())
        self.assertTrue(left.accept_token(248046))
        self.assertTrue(right.accept_token(248046))
        self.assertTrue(left.is_terminated() and right.is_terminated())

        permutation = load_trusted_mapping(
            mapping,
            profile_id=adapter.mixed.profile_id,
            artifact_digest=adapter.mixed.artifact_digest,
            permutation_commitment=adapter.mixed.permutation_commitment,
        )
        restored = permutation.restore(
            carrier_to_bytes(adapter.decode(tokens, skip_special_tokens=False))
        ).decode("utf-8")
        self.assertEqual(native_tokenizer.decode(tokens, skip_special_tokens=False), document)
        self.assertEqual(restored, document)

    def test_real_p6_compatible_auto_still_emits_only_mgram(self):
        artifact, mapping, profile, _ = paths("P6")
        output = self.work / "P6" / "auto-xgrammar"
        result = build_grammar(
            ROOT / "source-qwen38-27b",
            artifact,
            mapping,
            profile,
            "json_schema",
            {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
            output,
            backend="auto",
        )
        self.assertEqual(result["backend"], "xgrammar")
        self.assertEqual(result["selection"], "auto")
        self.assertEqual(
            sorted(path.name for path in output.glob("*.json")),
            [result["handle"] + ".json"],
        )
        self.assertTrue(result["handle"].startswith("mgram_"))


class NativeGuidancePreservationTests(unittest.TestCase):
    def test_local_native_tokenizer_still_uses_native_guidance_path(self):
        from transformers import AutoTokenizer

        source = ROOT / "source-qwen38-27b"
        if not (source / "tokenizer.json").is_file():
            self.skipTest("local native tokenizer is unavailable")
        tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.assertFalse(hasattr(tokenizer, "mixed"))
        engine = SimpleNamespace(
            structured_outputs_config=StructuredOutputsConfig(
                backend="guidance", disable_any_whitespace=True
            ),
            speculative_config=None,
        )
        backend = GuidanceBackend(engine, tokenizer, VOCAB_SIZE)
        self.assertIsNotNone(backend.ll_tokenizer)
        schema = {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        }
        grammar = backend.compile_grammar(
            StructuredOutputOptions.JSON,
            json.dumps(schema, separators=(",", ":")),
        )
        self.assertNotIsInstance(grammar, Scheme3GuidanceGrammar)
        bitmask = backend.allocate_token_bitmask(1)
        grammar.fill_bitmask(bitmask, 0)
        initial = bitmask.clone()
        tokens = tokenizer.encode('{"answer":"ok"}', add_special_tokens=False)
        for token in tokens:
            self.assertEqual(grammar.validate_tokens([token]), [token])
            self.assertTrue(grammar.accept_tokens("native", [token]))
        self.assertTrue(grammar.ll_matcher.is_accepting())
        grammar.rollback(len(tokens))
        grammar.reset()
        reset_mask = backend.allocate_token_bitmask(1)
        grammar.fill_bitmask(reset_mask, 0)
        self.assertTrue((reset_mask == initial).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
