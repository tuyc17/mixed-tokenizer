"""Real stock-HF Guidance versus mixed Guidance terminal parity.

The canonical LLMatcher.from_scheme3 union oracle is intentionally tested
separately in test_terminal_eos.py; it is not a stock-HF baseline.
"""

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

from transformers import AutoTokenizer
from vllm.config.structured_outputs import StructuredOutputsConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.utils import check_stop
from vllm.v1.engine.detokenizer import IncrementalDetokenizer
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output.backend_guidance import GuidanceBackend
from vllm.v1.structured_output.backend_types import StructuredOutputOptions
from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer

from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.frontend import TrustedOutputDecoder
from mixed_tokenizer.llguidance_build import build_llguidance_grammar
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path("/home/administrator/Constrained-Decoding2")
BASE = ROOT / "mixed-tokenizer/artifacts/presearch-nine-v2"
MATERIALS = ROOT / "model-materials"
SCHEMA = {"type": "number", "multipleOf": 0.3, "minimum": 0.3}
# SmolVLM is the separately reviewed S6 multimodal profile, not a member of
# presearch-nine-v2; its processor/vision/E2E parity is tested in test_s6_*.
# Kimi profiles use their production TikToken adapter rather than the unrelated
# HF fallback, whose single-EOS Guidance semantics are not the serving baseline.
SUPPORTED = tuple(name for name in PROFILES if name != "smolvlm2-256m-instruct")


def engine_config(effective_eos=None) -> SimpleNamespace:
    model_config = None
    if effective_eos is not None:
        eos = list(effective_eos)
        model_config = SimpleNamespace(
            try_get_generation_config=lambda: {"eos_token_id": eos}
        )
    return SimpleNamespace(
        structured_outputs_config=StructuredOutputsConfig(backend="guidance"),
        model_config=model_config,
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )


def sampling_params(reference) -> SamplingParams:
    params = SamplingParams()
    params.update_from_generation_config(
        {"eos_token_id": list(reference.control_ids["generation_eos"])},
        reference.control_ids["tokenizer_eos"][0],
    )
    return params


def native_tokenizer(profile) -> object:
    source = MATERIALS / profile.material_dir
    if (source / "effective_tiktoken.json").is_file() or (
        source / "tiktoken.model"
    ).is_file():
        return KimiTikTokenTokenizer.from_pretrained(
            source, local_files_only=True, trust_remote_code=False
        )
    return AutoTokenizer.from_pretrained(
        source, local_files_only=True, trust_remote_code=False
    )


def outer_stop(params: SamplingParams, token: int) -> tuple:
    request = SimpleNamespace(
        pooling_params=None,
        sampling_params=params,
        output_token_ids=[token],
        status=RequestStatus.RUNNING,
        stop_reason=None,
        num_tokens=1,
        num_output_tokens=1,
        max_tokens=1024,
    )
    stopped = check_stop(request, 1000)
    return stopped, request.status, request.stop_reason


def final_text(tokenizer, params: SamplingParams, prefix: list[int], eos: int) -> str:
    request = SimpleNamespace(
        request_id="stock-hf-terminal-parity",
        sampling_params=params,
        prompt_token_ids=[],
        prompt_embeds=None,
    )
    detok = IncrementalDetokenizer.from_new_request(tokenizer, request)
    detok.update(prefix, False)
    detok.update([eos], True)
    return detok.get_next_output_text(finished=True, delta=False)


class StockHfNineModelParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="stock-hf-nine-parity-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixtures = {}
        missing = []
        for name in SUPPORTED:
            profile = PROFILES[name]
            root = BASE / name
            artifact = root / "bundle/runtime/mixed_tokenizer.json"
            mapping = root / "bundle/trusted/byte_permutation.json"
            build = root / "multipleof-build.json"
            forward = root / "forward-results.json"
            for path in (artifact, mapping, build, forward):
                if not path.is_file():
                    missing.append(str(path))
            if missing:
                continue
            reference = load_reference(MATERIALS / profile.material_dir, profile)
            native = native_tokenizer(profile)
            if not GuidanceBackend.is_tokenizer_supported(native):
                raise AssertionError(f"expected real stock-HF support for {name}")
            adapter = MixedVllmTokenizer(
                build_tokenizer_deployment(
                    artifact, Path(cls.temporary.name) / name / "deployment"
                )
            )
            # The historical prepared files predate GuidanceNativeSemantics.
            # Recompile into this test's temporary directory; never invent an
            # empty guidance section for an old artifact whose digest binds it.
            prepared_result = build_llguidance_grammar(
                MATERIALS / profile.material_dir,
                artifact,
                mapping,
                "json_schema",
                SCHEMA,
                Path(cls.temporary.name) / name / "lgram",
                model_profile=profile,
            )
            prepared = Path(prepared_result["path"])
            runs = json.loads(forward.read_text())["runs"]
            prefix = next(
                row["token_ids"]
                for row in runs
                if row["case"] == "llguidance-multipleof" and row["mode"] == "greedy"
            )
            params = sampling_params(reference)
            cls.fixtures[name] = {
                "profile": profile,
                "reference": reference,
                "native": native,
                "adapter": adapter,
                "artifact": artifact,
                "handle": prepared_result["handle"],
                "directory": prepared.parent,
                "permutation": BytePermutation(
                    base64.b64decode(json.loads(mapping.read_text())["table_base64"])
                ),
                "prefix": prefix,
                "params": params,
                "terminals": sorted(params.all_stop_token_ids),
            }
        if missing:
            raise unittest.SkipTest(f"stock-HF fixtures unavailable: {missing}")

    def compile_pair(self, name: str):
        fixture = self.fixtures[name]
        vocab_size = fixture["profile"].model_vocab_size
        native_backend = GuidanceBackend(
            engine_config(), fixture["native"], vocab_size
        )
        native = native_backend.compile_grammar(
            StructuredOutputOptions.JSON,
            json.dumps(SCHEMA, separators=(",", ":")),
        )
        mixed_backend = GuidanceBackend(
            engine_config(fixture["terminals"]), fixture["adapter"], vocab_size
        )
        mixed = mixed_backend.compile_grammar(
            StructuredOutputOptions.SERIALIZED_GRAMMAR,
            fixture["handle"],
            stop_token_ids=fixture["params"].all_stop_token_ids,
        )
        return native_backend, native, mixed_backend, mixed

    def assert_mask_equal(self, native_backend, native, mixed_backend, mixed):
        native_mask = native_backend.allocate_token_bitmask(1)
        mixed_mask = mixed_backend.allocate_token_bitmask(1)
        native.fill_bitmask(native_mask, 0)
        mixed.fill_bitmask(mixed_mask, 0)
        self.assertEqual(native_mask.numpy().tobytes(), mixed_mask.numpy().tobytes())
        return native_mask

    def test_real_stock_native_mixed_bit_parity_and_terminal_lifecycle(self):
        for name in SUPPORTED:
            fixture = self.fixtures[name]
            with (
                self.subTest(profile=name),
                patch.dict(
                    os.environ,
                    {
                        "MIXED_GRAMMAR_PROCESS_ISOLATION": "0",
                        "MIXED_GRAMMAR_DIRECTORY": str(fixture["directory"]),
                    },
                    clear=False,
                ),
            ):
                nb, native, mb, mixed = self.compile_pair(name)
                for token in fixture["prefix"]:
                    self.assert_mask_equal(nb, native, mb, mixed)
                    self.assertEqual(native.validate_tokens([token]), [token])
                    self.assertEqual(mixed.validate_tokens([token]), [token])
                    self.assertTrue(native.accept_tokens(name, [token]))
                    self.assertTrue(mixed.accept_tokens(name, [token]))
                self.assertTrue(native.ll_matcher.is_accepting())
                self.assertTrue(mixed.ll_matcher.is_accepting())
                accepting = self.assert_mask_equal(nb, native, mb, mixed)
                primary = fixture["reference"].control_ids["tokenizer_eos"][0]
                native_tiktoken = fixture["reference"].native_tiktoken_model is not None
                matcher_eos = (
                    frozenset(fixture["terminals"])
                    if native_tiktoken
                    else frozenset({primary})
                )
                self.assertEqual(mb.mixed_compiler.eos_token_ids, matcher_eos)
                self.assertEqual(mixed.eos_token_ids, matcher_eos)

                for eos in fixture["terminals"]:
                    nb, native, mb, mixed = self.compile_pair(name)
                    self.assertTrue(native.accept_tokens(name, fixture["prefix"]))
                    self.assertTrue(mixed.accept_tokens(name, fixture["prefix"]))
                    is_primary = eos == primary
                    is_matcher_eos = eos in matcher_eos
                    self.assertEqual(native.accept_tokens(name, [eos]), is_matcher_eos)
                    self.assertEqual(mixed.accept_tokens(name, [eos]), is_matcher_eos)
                    self.assertEqual(native.is_terminated(), is_matcher_eos)
                    self.assertEqual(mixed.is_terminated(), is_matcher_eos)
                    if is_matcher_eos:
                        native.rollback(1)
                        mixed.rollback(1)
                        self.assertFalse(native.is_terminated())
                        self.assertFalse(mixed.is_terminated())
                        restored = self.assert_mask_equal(nb, native, mb, mixed)
                        self.assertEqual(
                            restored.numpy().tobytes(), accepting.numpy().tobytes()
                        )
                    native.reset()
                    mixed.reset()
                    self.assertFalse(native.is_terminated())
                    self.assertFalse(mixed.is_terminated())
                    if is_matcher_eos:
                        self.assert_mask_equal(nb, native, mb, mixed)
                    # HF generation-only G is outside the sampler mask. Stock
                    # leaves a sticky native parser error; mixed rejects before
                    # native. Native TikToken declares both as real matcher EOS.

                    self.assertEqual(
                        outer_stop(fixture["params"], eos),
                        (True, RequestStatus.FINISHED_STOPPED, None if is_primary else eos),
                    )
                    native_text = final_text(
                        fixture["native"], fixture["params"], fixture["prefix"], eos
                    )
                    carrier = final_text(
                        fixture["adapter"], fixture["params"], fixture["prefix"], eos
                    )
                    mixed_text = TrustedOutputDecoder(fixture["permutation"]).feed_bytes(
                        carrier_to_bytes(carrier), final=True
                    )
                    self.assertEqual(mixed_text, native_text)
                if os.environ.get("SCHEME3_TERMINAL_EVIDENCE") == "1":
                    print(
                        json.dumps(
                            {
                                "profile": name,
                                "status": "PASS",
                                "adapter_class": type(fixture["native"]).__name__,
                                "prefix": fixture["prefix"],
                                "primary_eos": primary,
                                "matcher_eos": sorted(matcher_eos),
                                "request_all_stop": fixture["terminals"],
                                "accepting_mask_sha256": hashlib.sha256(
                                    accepting.numpy().tobytes()
                                ).hexdigest(),
                                "valid_path_mask_consume_wrapper_request_text_equal": True,
                                "primary_rollback_reset_mask_equal": True,
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
