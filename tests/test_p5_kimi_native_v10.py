import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xgrammar as xgr

ROOT = Path(__file__).resolve().parents[1]

from mixed_tokenizer.grammar_build import _expand_native_literal, build_grammar
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.p5_text import load_p5_text_manifest
from mixed_tokenizer.p5_inputs import build_profile_parser_bindings
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.trusted_constraints import tools_spec
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from run_features_e2e import (_mask_differential, _native_byte_vocab, _native_bytes_for_ids,
    _native_tool_call_observation, _native_tool_validation, structured_cases)
from run_p5_nine_preflight import tool_witnesses


class KimiNativeV10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_env = dict(os.environ)
        cls.temp = tempfile.TemporaryDirectory(prefix="p5-kimi-native-v10-")
        cls.handles = Path(cls.temp.name) / "handles"
        cls.handles.mkdir()
        os.environ.update(MIXED_GRAMMAR_DIRECTORY=str(cls.handles), MIXED_GRAMMAR_MAX_THREADS="1",
            MIXED_GRAMMAR_RULE_CACHE="0", MIXED_GRAMMAR_WORKER_MAX_PROCESSES="1",
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_TARGET_DEVICE="cpu")
        cls.manifest = load_p5_text_manifest(ROOT / "verification/manifests/nine-model-p5-text-v1.json")
        fixture = json.loads((ROOT / "verification/evidence/p5-v10-real-native-f3-required-ids-v6.json").read_text())
        cls.profiles, cls.references, cls.specs = {}, {}, {}
        cls.replays, cls.initial_masks, cls.bindings, cls.witnesses = {}, {}, {}, {}
        for entry in fixture["records"]:
            alias = entry["profile"]
            profile = cls.manifest.by_alias(alias)
            reference = load_reference(profile.source_dir, profile.model_profile)
            case = next(item for item in structured_cases("tools", "") if item["name"] == "required")
            spec = tools_spec(case["tools"], case["tool_choice"], model=profile.structural_tag_model,
                parallel_tool_calls=case["parallel_tool_calls"])
            cls.profiles[alias], cls.references[alias], cls.specs[alias] = profile, reference, spec
            cls.bindings[alias] = build_profile_parser_bindings(profile)
            cls.witnesses[alias] = tool_witnesses(profile)
            deployment = ROOT / "artifacts/p5-text-inputs-v10" / alias / "base-service"
            for backend in ("xgrammar", "guidance"):
                built = build_grammar(profile.source_dir, deployment / "tokenizer/mixed_tokenizer.json",
                    profile.trusted_map, deployment / "tokenizer/grammar_profile.json", spec.kind,
                    spec.source, cls.handles, backend=backend, model_profile=profile.model_profile)
                cls.replays[alias, backend] = _mask_differential(profile, reference, deployment,
                    cls.handles, spec, built, entry["native_output_token_ids"])
                cls.initial_masks[alias, backend] = cls._initial_mask(profile, deployment, backend, built)

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.original_env)
        cls.temp.cleanup()

    @staticmethod
    def _initial_mask(profile, deployment, backend, built):
        adapter = MixedVllmTokenizer(deployment / "tokenizer")
        size = profile.model_profile.model_vocab_size
        mask = xgr.allocate_token_bitmask(1, size)
        if backend == "xgrammar":
            context = MixedGrammarCompiler(adapter, size).compile_handle(built["handle"])
            matcher = xgr.GrammarMatcher(context)
            matcher.fill_next_token_bitmask(mask, 0)
        else:
            import llguidance.torch as llguidance_torch
            matcher = MixedLLGuidanceCompiler(adapter, size).create_matcher(built["handle"])
            llguidance_torch.fill_next_token_bitmask(matcher, mask, 0)
        return mask[0].numpy().view(np.uint32).copy()

    def assert_initial_allowed(self, alias, backend, token_id):
        mask = self.initial_masks[alias, backend]
        allowed = bool((mask[token_id // 32] >> np.uint32(token_id % 32)) & 1)
        self.assertTrue(allowed, (alias, backend, token_id))

    def test_01_literal_and_special_alternatives_are_a_union(self):
        lowered = _expand_native_literal("prefix<|marker|>suffix", [("<|marker|>", [99])])
        self.assertEqual(lowered, [{"type": "const_string", "value": "prefix"},
            {"type": "or", "elements": [{"type": "const_string", "value": "<|marker|>"},
            {"type": "token", "token": 99}]}, {"type": "const_string", "value": "suffix"}])

    def test_02_kimi26_initial_ordinary_and_special_ids_both_survive(self):
        for backend in ("xgrammar", "guidance"):
            self.assert_initial_allowed("kimi26", backend, 27)
            self.assert_initial_allowed("kimi26", backend, 163595)
            first = self.replays["kimi26", backend]["steps"][0]
            self.assertEqual(first["selected_token"], 163595)
            self.assertTrue(first["native_selected_allowed"])
            self.assertTrue(first["mixed_selected_allowed"])

    def test_03_every_real_native_mask_state_matches(self):
        for key, replay in self.replays.items():
            with self.subTest(profile=key[0], backend=key[1]):
                self.assertTrue(replay["all_masks_equal"])
                self.assertTrue(replay["all_real_tokens_consumed"])
                self.assertEqual(len(replay["steps"]), 257)
                self.assertFalse(replay["final_native_accepting"])
                self.assertFalse(replay["final_mixed_accepting"])

    def test_04_kimi3_initial_invalid_special_and_ff_ids_survive(self):
        diagnostic = json.loads((ROOT /
            "verification/evidence/p5-v10-union-guidance-initial-mask-diagnostics.json").read_text())
        record = next(item for item in diagnostic["records"] if item["profile"] == "kimi3")
        native_only = {item["id"] for item in record["differences"]
            if item["native"] == 1 and item["mixed"] == 0}
        ordinary = {token_id for token_id in native_only if token_id < 163584}
        special = native_only - ordinary
        self.assertEqual(len(ordinary), 242)
        self.assertEqual(len(special), 252)
        self.assertIn(187, ordinary)
        self.assertEqual(len(native_only), 494)
        for backend in ("xgrammar", "guidance"):
            for token_id in sorted(native_only):
                self.assert_initial_allowed("kimi3", backend, token_id)

    def test_05_native_bytes_include_ordinary_added_and_fail_unknown(self):
        k26 = _native_byte_vocab(self.references["kimi26"])
        self.assertEqual(k26[27], b"<")
        self.assertEqual(k26[163595], b"<|tool_calls_section_begin|>")
        self.assertEqual(_native_bytes_for_ids(k26, [27, 163595]), b"<<|tool_calls_section_begin|>")
        k3 = _native_byte_vocab(self.references["kimi3"])
        self.assertEqual(k3[187], b"\xff")
        self.assertEqual(k3[163589], b"<|sep|>")
        self.assertEqual(_native_bytes_for_ids(k3, [187, 163589]), b"\xff<|sep|>")
        with self.assertRaisesRegex(ValueError, "unknown native token ID"):
            _native_bytes_for_ids(k3, [max(k3) + 1])

    def test_06_native_valid_and_strict_negative_tool_calls(self):
        for alias in ("kimi26", "kimi3"):
            profile, bound, witnesses = self.profiles[alias], self.bindings[alias], self.witnesses[alias]
            for name in ("required", "named"):
                case = next(item for item in structured_cases("tools", "") if item["name"] == name)
                valid = _native_tool_validation(profile, bound, case, witnesses["valid"])
                self.assertTrue(valid["valid"], (alias, name, valid))
                self.assertEqual(valid["calls"], 1)
                self.assertEqual(valid["name"], "get_weather")
                self.assertEqual(valid["arguments"], {"city": "Paris"})
                for negative in ("wrong_city", "padded_city", "multi"):
                    with self.subTest(profile=alias, case=name, negative=negative):
                        with self.assertRaises(AssertionError):
                            _native_tool_validation(profile, bound, case, witnesses[negative])

    def test_07_partial_placeholder_is_not_explicit_closed_missing_city(self):
        alias = "kimi26"
        profile, bound = self.profiles[alias], self.bindings[alias]
        case = next(item for item in structured_cases("tools", "") if item["name"] == "required")
        valid = self.witnesses[alias]["valid"]
        partial = valid[: valid.index('{"city":"Paris"}')] + "{}"
        observation = _native_tool_call_observation(profile, bound, case, partial, self.specs[alias])
        self.assertTrue(observation["closure_markers_available"])
        self.assertFalse(observation["explicit_structural_closure"])
        self.assertEqual(observation["complete_calls"], 0)
        closed = valid.replace('{"city":"Paris"}', "{}")
        observation = _native_tool_call_observation(profile, bound, case, closed, self.specs[alias])
        self.assertTrue(observation["explicit_structural_closure"])
        self.assertGreaterEqual(observation["complete_calls"], 1)
        with self.assertRaises(AssertionError):
            _native_tool_validation(profile, bound, case, closed)

    def test_08_none_remains_a_zero_call_valid_case(self):
        case = next(item for item in structured_cases("tools", "") if item["name"] == "none")
        self.assertTrue(case["unconstrained"])
        for alias in ("kimi26", "kimi3"):
            result = _native_tool_validation(self.profiles[alias], self.bindings[alias], case,
                self.witnesses[alias]["plain"])
            self.assertTrue(result["valid"], (alias, result))
            self.assertEqual(result["calls"], 0)


if __name__ == "__main__":
    unittest.main()
