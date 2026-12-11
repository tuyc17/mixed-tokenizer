"""Terminal EOS contract tests for canonical native and Scheme-3 mixed Guidance."""

from __future__ import annotations

import base64
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.exceptions import VLLMValidationError
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.backend_guidance import (
    GuidanceBackend,
    Scheme3GuidanceGrammar,
)
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.frontend import TrustedOutputDecoder
from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.llguidance_build import build_llguidance_grammar
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.profiles import PROFILES as PROFILE_CONFIG
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

BASE = Path(
    "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/presearch-nine-v2"
)
VOCAB_SIZE = 163840
T = 163585
G = 163586
LGRAM = "lgram_" + "b" * 64
PROFILES = {
    "qwen36-27b": {"terminal": (248046, 248044), "prefix": [24], "text": "9"},
    "kimi-k26": {"terminal": (T, G), "prefix": [6706], "text": "600"},
}


def allowed(mask: torch.Tensor, token: int) -> bool:
    return bool(int(mask[token // 32]) & (1 << (token % 32)))


def allowed_bytes(mask: bytes, token: int) -> bool:
    offset = (token // 32) * 4
    word = int.from_bytes(mask[offset : offset + 4], "little")
    return bool(word & (1 << (token % 32)))


def engine_config(stop_token_ids=(T, G)) -> SimpleNamespace:
    stops = sorted(stop_token_ids)
    return SimpleNamespace(
        structured_outputs_config=StructuredOutputsConfig(backend="guidance"),
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        model_config=SimpleNamespace(
            try_get_generation_config=lambda: {"eos_token_id": stops}
        ),
    )


def request_stops(adapter) -> SamplingParams:
    params = SamplingParams()
    params.update_from_generation_config(
        {"eos_token_id": list(adapter.mixed.control_ids["generation_eos"])},
        adapter.eos_token_id,
    )
    return params


def wait_until_ready(grammar) -> None:
    deadline = time.monotonic() + 120
    while not grammar.poll_ready():
        if time.monotonic() >= deadline:
            raise TimeoutError("native worker did not become ready")
        time.sleep(0.01)


def real_deployment(artifact: Path, output: Path):
    deployment = build_tokenizer_deployment(artifact, output)
    return MixedVllmTokenizer(deployment)


class _AcceptingMatcher:
    def __init__(self):
        self.rollbacks = []

    def is_error(self):
        return False

    def is_stopped(self):
        return True

    def consume_tokens(self, tokens):
        return True

    def rollback(self, count):
        self.rollbacks.append(count)

    def reset(self):
        pass


class Scheme3WrapperMatrixTests(unittest.TestCase):
    def test_stock_hf_eos_and_request_stop_matrix(self):
        cases = (
            ("same", [T], [T], {T}, {T}),
            ("tokenizer-not-in-generation", [T], [G], {T, G}, {T}),
            ("empty-generation", [T], [], {T}, {T}),
            ("multiple", [T, G], [G, T + 1], {T, G, T + 1}, {T, G}),
        )
        for name, tokenizer_eos, generation_eos, expected_stops, matcher_eos in cases:
            with self.subTest(name=name):
                backend = GuidanceBackend.__new__(GuidanceBackend)
                backend.tokenizer = SimpleNamespace(
                    mixed=SimpleNamespace(
                        control_ids={
                            "tokenizer_eos": tokenizer_eos,
                            "generation_eos": generation_eos,
                        }
                    )
                )
                backend._mixed_byte_mode = True
                backend._mixed_process_isolation = False
                backend.vocab_size = VOCAB_SIZE
                backend.vllm_config = engine_config(expected_stops)
                backend.mixed_compiler = SimpleNamespace(
                    create_matcher=lambda handle: _AcceptingMatcher(),
                    eos_token_ids=frozenset(matcher_eos),
                )
                if name == "multiple":
                    with self.assertRaisesRegex(
                        ValueError, "mixed Guidance requires one tokenizer EOS"
                    ):
                        GuidanceBackend.compile_grammar(
                            backend,
                            StructuredOutputOptions.SERIALIZED_GRAMMAR,
                            LGRAM,
                            stop_token_ids=set(expected_stops),
                        )
                    continue
                grammar = GuidanceBackend.compile_grammar(
                    backend,
                    StructuredOutputOptions.SERIALIZED_GRAMMAR,
                    LGRAM,
                    stop_token_ids=set(expected_stops),
                )
                self.assertEqual(grammar.eos_token_ids, frozenset(matcher_eos))
                for eos in sorted(expected_stops):
                    self.assertTrue(grammar.accept_tokens(name, [eos]))
                    self.assertEqual(grammar.is_terminated(), eos in matcher_eos)
                    if eos in matcher_eos:
                        grammar.rollback(1)
                        self.assertFalse(grammar.is_terminated())
                        self.assertEqual(grammar.ll_matcher.rollbacks[-1], 0)
                with self.assertRaises(VLLMValidationError):
                    GuidanceBackend.compile_grammar(
                        backend,
                        StructuredOutputOptions.SERIALIZED_GRAMMAR,
                        LGRAM,
                        stop_token_ids=set(expected_stops) | {T + 2},
                    )

    def test_stock_hf_policy_rejects_missing_tokenizer_eos(self):
        backend = GuidanceBackend.__new__(GuidanceBackend)
        backend.tokenizer = SimpleNamespace(
            mixed=SimpleNamespace(
                control_ids={"tokenizer_eos": [], "generation_eos": [G]}
            )
        )
        backend._mixed_byte_mode = True
        backend.vllm_config = engine_config({G})
        with self.assertRaisesRegex(
            ValueError, "artifact tokenizer EOS must be a nonempty integer list"
        ):
            GuidanceBackend.compile_grammar(
                backend,
                StructuredOutputOptions.SERIALIZED_GRAMMAR,
                LGRAM,
                stop_token_ids={G},
            )


class RealTerminalEosTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="scheme3-terminal-eos-")
        cls.addClassCleanup(cls.temporary.cleanup)
        work = Path(cls.temporary.name)
        cls.fixtures = {}
        missing = []
        for profile, expected in PROFILES.items():
            root = BASE / profile
            artifact = root / "bundle/runtime/mixed_tokenizer.json"
            mapping = root / "bundle/trusted/byte_permutation.json"
            build = root / "multipleof-build.json"
            for path in (artifact, mapping, build):
                if not path.is_file():
                    missing.append(str(path))
            if missing:
                continue
            runtime = MixedTokenizer.from_file(artifact)
            adapter = real_deployment(artifact, work / profile / "deployment")
            # Recompile against the current ABI and direct-map semantics. The
            # historical prepared bytes are inputs to old evidence, not a
            # substitute for this regression's fresh compiler output.
            built = build_llguidance_grammar(
                BASE.parents[2]
                / "model-materials"
                / PROFILE_CONFIG[profile].material_dir,
                artifact,
                mapping,
                "json_schema",
                {"type": "number", "multipleOf": 0.3, "minimum": 0.3},
                work / profile / "lgram",
                frontend_options={"any_whitespace": True},
                model_profile=PROFILE_CONFIG[profile],
            )
            build_data = built
            prepared = Path(build_data["path"])
            permutation = BytePermutation(
                base64.b64decode(json.loads(mapping.read_text())["table_base64"])
            )
            cls.fixtures[profile] = {
                "adapter": adapter,
                "artifact": artifact,
                "prepared": Path(build_data["path"]).read_bytes(),
                "handle": build_data["handle"],
                "directory": prepared.parent,
                "permutation": permutation,
                "vocab_size": runtime.model_vocab_size,
                "native_tiktoken": runtime.native_tiktoken,
                **expected,
            }
        if missing:
            raise unittest.SkipTest(f"terminal fixtures unavailable: {missing}")

    def compile(self, profile: str):
        fixture = self.fixtures[profile]
        adapter = fixture["adapter"]
        params = request_stops(adapter)
        self.assertEqual(params.eos_token_id, fixture["terminal"][0])
        self.assertEqual(params.all_stop_token_ids, set(fixture["terminal"]))
        backend = GuidanceBackend(
            engine_config(params.all_stop_token_ids), adapter, fixture["vocab_size"]
        )
        grammar = backend.compile_grammar(
            StructuredOutputOptions.SERIALIZED_GRAMMAR,
            fixture["handle"],
            stop_token_ids=params.all_stop_token_ids,
        )
        return backend, grammar, params

    def assert_outer_stop_and_visible_text(self, profile: str, eos: int):
        fixture = self.fixtures[profile]
        adapter = fixture["adapter"]
        params = request_stops(adapter)
        request = SimpleNamespace(
            pooling_params=None,
            sampling_params=params,
            output_token_ids=[eos],
            status=RequestStatus.RUNNING,
            stop_reason=None,
            num_tokens=1,
            num_output_tokens=1,
            max_tokens=16,
        )
        self.assertTrue(check_stop(request, 1000))
        self.assertEqual(request.status, RequestStatus.FINISHED_STOPPED)
        detok_request = SimpleNamespace(
            request_id=f"{profile}-{eos}",
            sampling_params=params,
            prompt_token_ids=[],
            prompt_embeds=None,
        )
        detok = IncrementalDetokenizer.from_new_request(adapter, detok_request)
        detok.update(fixture["prefix"], False)
        detok.update([eos], True)
        carrier = detok.get_next_output_text(finished=True, delta=False)
        restored = TrustedOutputDecoder(fixture["permutation"]).feed_bytes(
            carrier_to_bytes(carrier), final=True
        )
        self.assertEqual(restored, fixture["text"])

    def test_real_direct_matcher_wrapper_request_and_visible_text(self):
        for profile in PROFILES:
            fixture = self.fixtures[profile]
            with (
                self.subTest(profile=profile),
                patch.dict(
                    os.environ,
                    {
                        "MIXED_GRAMMAR_PROCESS_ISOLATION": "0",
                        "MIXED_GRAMMAR_DIRECTORY": str(fixture["directory"]),
                    },
                    clear=False,
                ),
            ):
                backend, grammar, _ = self.compile(profile)
                self.assertIsInstance(grammar, Scheme3GuidanceGrammar)
                matcher_eos = (
                    frozenset(fixture["terminal"])
                    if fixture["native_tiktoken"]
                    else frozenset((fixture["terminal"][0],))
                )
                self.assertEqual(backend.mixed_compiler.eos_token_ids, matcher_eos)
                matcher = backend.mixed_compiler.create_matcher(fixture["handle"])
                self.assertTrue(matcher.consume_tokens(fixture["prefix"]))
                self.assertTrue(matcher.is_accepting())
                accepting_mask = matcher.compute_bitmask()
                for eos in fixture["terminal"]:
                    primary = eos == fixture["terminal"][0]
                    is_matcher_eos = eos in matcher_eos
                    terminal = matcher.deep_copy()
                    self.assertEqual(terminal.consume_token(eos), is_matcher_eos)
                    self.assertTrue(terminal.is_stopped())
                    self.assertEqual(terminal.is_error(), not is_matcher_eos)
                    if is_matcher_eos:
                        self.assertFalse(terminal.get_error())
                self.assertTrue(grammar.accept_tokens(profile, fixture["prefix"]))
                bitmask = backend.allocate_token_bitmask(1)
                grammar.fill_bitmask(bitmask, 0)
                self.assertEqual(bitmask[0].numpy().tobytes(), accepting_mask)
                for eos in fixture["terminal"]:
                    primary = eos == fixture["terminal"][0]
                    is_matcher_eos = eos in matcher_eos
                    self.assertEqual(allowed(bitmask[0], eos), is_matcher_eos)
                    self.assertEqual(grammar.accept_tokens(profile, [eos]), is_matcher_eos)
                    self.assertEqual(grammar.is_terminated(), is_matcher_eos)
                    if is_matcher_eos:
                        grammar.rollback(1)
                        self.assertFalse(grammar.is_terminated())
                        after_rollback = backend.allocate_token_bitmask(1)
                        grammar.fill_bitmask(after_rollback, 0)
                        self.assertEqual(
                            after_rollback[0].numpy().tobytes(), accepting_mask
                        )
                    self.assert_outer_stop_and_visible_text(profile, eos)
                    if not primary:
                        grammar.reset()

    def test_canonical_direct_oracle_remains_a_separate_union_reference(self):
        from llguidance import LLMatcher, LLScheme3Env

        fixture = self.fixtures["qwen36-27b"]
        with self.assertRaisesRegex(ValueError, "unknown Scheme-3 terminal policy"):
            LLScheme3Env(
                fixture["artifact"].read_bytes(), terminal_policy="not-a-policy"
            )
        for terminal_policy in ("canonical", "stock-hf"):
            with self.subTest(terminal_policy=terminal_policy):
                env = LLScheme3Env(
                    fixture["artifact"].read_bytes(), terminal_policy=terminal_policy
                )
                matcher = env.create_matcher(fixture["prepared"])
                self.assertTrue(matcher.consume_tokens(fixture["prefix"]))
                mask = matcher.compute_bitmask()
                for eos in fixture["terminal"]:
                    primary = eos == fixture["terminal"][0]
                    expected = primary or terminal_policy == "canonical"
                    self.assertEqual(allowed_bytes(mask, eos), expected)
        artifact = fixture["artifact"].read_bytes()
        default_env = LLScheme3Env(artifact)
        default_matcher = default_env.create_matcher(fixture["prepared"])
        self.assertTrue(default_matcher.consume_tokens(fixture["prefix"]))
        default_mask = default_matcher.compute_bitmask()
        oracle = LLMatcher.from_scheme3(artifact, fixture["prepared"])
        self.assertTrue(oracle.consume_tokens(fixture["prefix"]))
        mask = oracle.compute_bitmask()
        self.assertEqual(default_mask, mask)
        for eos in fixture["terminal"]:
            self.assertTrue(allowed_bytes(default_mask, eos))
            self.assertTrue(allowed_bytes(mask, eos))

    def test_real_spawned_worker_uses_same_stock_hf_contract(self):
        profile = "qwen36-27b"
        fixture = self.fixtures[profile]
        with patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_PROCESS_ISOLATION": "1",
                "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "120",
                "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "60",
                "MIXED_GRAMMAR_DIRECTORY": str(fixture["directory"]),
            },
            clear=False,
        ):
            backend, grammar, _ = self.compile(profile)
            try:
                wait_until_ready(grammar)
                self.assertTrue(grammar.accept_tokens(profile, fixture["prefix"]))
                bitmask = backend.allocate_token_bitmask(1)
                grammar.fill_bitmask(bitmask, 0)
                for eos in fixture["terminal"]:
                    primary = eos == fixture["terminal"][0]
                    self.assertEqual(allowed(bitmask[0], eos), primary)
                    self.assertEqual(grammar.accept_tokens(profile, [eos]), primary)
                    self.assertEqual(grammar.is_terminated(), primary)
                    if primary:
                        grammar.rollback(1)
                        self.assertFalse(grammar.is_terminated())
                    else:
                        grammar.reset()
            finally:
                grammar.close()
                backend.destroy()


class SplitEosProcessTests(unittest.TestCase):
    """Spawn the real worker with a supported T-not-in-generation fixture."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="scheme3-split-eos-worker-")
        cls.addClassCleanup(cls.temporary.cleanup)
        root = BASE / "qwen36-27b"
        work = Path(cls.temporary.name)
        envelope = json.loads(
            (root / "bundle/runtime/mixed_tokenizer.json").read_text()
        )
        controls = envelope["payload"]["control_ids"]
        cls.t = controls["tokenizer_eos"][0]
        cls.g = next(token for token in controls["generation_eos"] if token != cls.t)
        # Change only this disposable control-plane copy. Token bytes, BPE,
        # permutation and the source artifacts remain byte-for-byte untouched.
        controls["generation_eos"] = [cls.g]
        envelope["sha256"] = digest_json(envelope["payload"])
        artifact = work / "mixed_tokenizer.json"
        artifact.write_bytes(canonical_json(envelope))
        runtime = MixedTokenizer.from_file(artifact)
        mapping_value = json.loads(
            (root / "bundle/trusted/byte_permutation.json").read_text()
        )
        mapping_value["artifact_sha256"] = runtime.artifact_digest
        mapping = work / "byte_permutation.json"
        mapping.write_bytes(canonical_json(mapping_value))
        deployment = build_tokenizer_deployment(artifact, work / "deployment")
        cls.adapter = MixedVllmTokenizer(deployment)
        source = (
            BASE.parents[2]
            / "model-materials"
            / PROFILE_CONFIG["qwen36-27b"].material_dir
        )
        cls.built = build_grammar(
            source,
            artifact,
            mapping,
            root / "service/tokenizer/grammar_profile.json",
            "json_schema",
            {"type": "number", "multipleOf": 0.3, "minimum": 0.3},
            work / "grammars",
            backend="guidance",
            model_profile=PROFILE_CONFIG["qwen36-27b"],
        )
        cls.prefix = [24]

    def test_spawned_worker_consumes_tokenizer_eos_and_rolls_back(self):
        params = request_stops(self.adapter)
        self.assertEqual(params.eos_token_id, self.t)
        self.assertEqual(params.all_stop_token_ids, {self.t, self.g})
        with patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_PROCESS_ISOLATION": "1",
                "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S": "120",
                "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S": "60",
                "MIXED_GRAMMAR_DIRECTORY": str(Path(self.built["path"]).parent),
            },
            clear=False,
        ):
            backend = GuidanceBackend(
                engine_config(params.all_stop_token_ids),
                self.adapter,
                self.adapter.mixed.model_vocab_size,
            )
            grammar = backend.compile_grammar(
                StructuredOutputOptions.SERIALIZED_GRAMMAR,
                self.built["handle"],
                stop_token_ids=params.all_stop_token_ids,
            )
            try:
                wait_until_ready(grammar)
                self.assertTrue(grammar.accept_tokens("split-eos", self.prefix))
                self.assertNotEqual(grammar.process_id, os.getpid())
                bitmask = backend.allocate_token_bitmask(1)
                grammar.fill_bitmask(bitmask, 0)
                self.assertTrue(allowed(bitmask[0], self.t))
                self.assertFalse(allowed(bitmask[0], self.g))
                self.assertTrue(grammar.accept_tokens("split-eos", [self.t]))
                self.assertTrue(grammar.is_terminated())
                grammar.rollback(1)
                self.assertFalse(grammar.is_terminated())
                self.assertFalse(grammar.accept_tokens("split-eos", [self.g]))
                self.assertFalse(grammar.is_terminated())
                grammar.reset()
                self.assertFalse(grammar.is_terminated())
            finally:
                grammar.close()
                backend.destroy()


class K3StockSupportTests(unittest.TestCase):
    def test_k3_stock_guidance_is_unsupported_without_mixed_parity_claim(self):
        from transformers import AutoTokenizer

        source = BASE.parents[2] / "model-materials" / PROFILE_CONFIG["kimi-k3"].material_dir
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                source, local_files_only=True, trust_remote_code=False
            )
        except ValueError:
            tokenizer = AutoTokenizer.from_pretrained(
                source, local_files_only=True, trust_remote_code=True
            )
        self.assertEqual(type(tokenizer).__name__, "TikTokenTokenizer")
        self.assertFalse(GuidanceBackend.is_tokenizer_supported(tokenizer))


if __name__ == "__main__":
    unittest.main(verbosity=2)
