"""Exact Qwen3.6 implementation-v10 real-output validator regressions."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from mixed_tokenizer.grammar_build import COMPILE_OPTIONS, build_grammar, source_grammar
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.p5_inputs import build_profile_parser_bindings
from mixed_tokenizer.p5_text import load_p5_text_manifest
from mixed_tokenizer.trusted_constraints import TrustedGrammarFactory, response_format_spec, tools_spec
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from run_features_e2e import _native_tool_validation, structured_cases


VALID_CALL = (
    "<tool_call>\n<function=get_weather>\n"
    "<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
)
WRONG_CITY_CALL = VALID_CALL.replace("Paris", "London")
PADDED_CITY_CALL = (
    "<tool_call>\n<function=get_weather>\n\n"
    "<parameter=city> Paris </parameter>\n\n</function>\n</tool_call>"
)
EXACT_FAILED_NONE_TEXT = "corr節約科院 abbinheritอาณา應宾客"
EXACT_FAILED_JSON_OBJECT_IDS = [4754,
 208600,
 229904,
 217433,
 223908,
 241666,
 167052,
 186266,
 89555,
 170838,
 198915,
 195816,
 28446,
 165866,
 113739,
 56131,
 223174,
 71242,
 205465,
 159907,
 109896,
 80203,
 205205,
 23247,
 217531,
 234470,
 72147,
 161223,
 89408,
 127133,
 230585,
 167067,
 142972,
 29412,
 176112,
 205320,
 11112,
 187520,
 11668,
 187669,
 195710,
 90796,
 116683,
 150623,
 40813,
 89650,
 139098,
 103404,
 22092,
 167571,
 235249,
 196343,
 71649,
 138464,
 141300,
 1273,
 133332,
 119174,
 52226,
 21229,
 206929,
 35764,
 120671,
 231857,
 91618,
 74596,
 183568,
 61660,
 204849,
 22618,
 69231,
 242445,
 32597,
 145252,
 33346,
 122393,
 201506,
 160175,
 65245,
 51890,
 193617,
 166047,
 7272,
 121334,
 80541,
 158881,
 93285,
 154027,
 138063,
 76863,
 169079,
 213324,
 246503,
 57237,
 140415,
 242008]


class Qwen36NativeToolValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        )
        cls.profile = manifest.by_alias("qwen36")
        cls.bound = build_profile_parser_bindings(cls.profile)
        cls.cases = {
            case["name"]: case
            for case in structured_cases("tools", "Deterministic seed.")
        }

    def validate(self, mode: str, text: str):
        return _native_tool_validation(
            self.profile, self.bound, self.cases[mode], text
        )

    def test_exact_failed_none_text_has_zero_real_parser_calls(self):
        result = self.validate("none", EXACT_FAILED_NONE_TEXT)
        self.assertTrue(result["valid"])
        self.assertEqual(result["calls"], 0)
        self.assertEqual(result["native_parser"], "qwen3")
        self.assertEqual(result["tool_choice"], "none")

    def test_auto_required_named_positive_real_xml_calls(self):
        for mode in ("auto", "required", "named"):
            with self.subTest(mode=mode):
                result = self.validate(mode, VALID_CALL)
                self.assertTrue(result["valid"])
                self.assertEqual(result["calls"], 1)
                self.assertEqual(result["name"], "get_weather")
                self.assertEqual(result["arguments"], {"city": "Paris"})

    def test_wrong_arguments_and_missing_required_calls_remain_rejected(self):
        for mode in ("auto", "required", "named"):
            with self.subTest(mode=mode, negative="wrong_city"):
                with self.assertRaises(AssertionError):
                    self.validate(mode, WRONG_CITY_CALL)
        for mode in ("required", "named"):
            with self.subTest(mode=mode, negative="missing_call"):
                with self.assertRaises(AssertionError):
                    self.validate(mode, EXACT_FAILED_NONE_TEXT)

    def test_auto_rejects_multiple_calls_in_single_call_case(self):
        with self.assertRaises(AssertionError):
            self.validate("auto", VALID_CALL + VALID_CALL)

    def test_none_cannot_bypass_unexpected_parser_call_count(self):
        unexpected = SimpleNamespace(
            tool_calls=[
                SimpleNamespace(
                    function=SimpleNamespace(
                        name="get_weather", arguments='{"city":"Paris"}'
                    )
                )
            ],
            content=None,
        )
        target = "vllm.parser.engine.parser_engine.ParserEngine.extract_tool_calls_from_content"
        with patch(target, return_value=unexpected) as parser:
            with self.assertRaises(AssertionError):
                self.validate("none", EXACT_FAILED_NONE_TEXT)
        parser.assert_called_once()


class Qwen36JsonObjectExactReplayTests(unittest.TestCase):
    """The failed 96-token output is a legal prefix, not a mask bypass."""

    @classmethod
    def setUpClass(cls):
        import xgrammar as xgr
        from transformers import AutoTokenizer

        cls.xgr = xgr
        cls.original_env = dict(os.environ)
        cls.temp = tempfile.TemporaryDirectory(prefix="p5-qwen36-v10-f2-")
        grammar_dir = Path(cls.temp.name) / "grammars"
        os.environ.update(
            MIXED_GRAMMAR_DIRECTORY=str(grammar_dir),
            MIXED_GRAMMAR_MAX_THREADS="1",
            MIXED_GRAMMAR_RULE_CACHE="0",
            MIXED_GRAMMAR_DEBUG_VALIDATION="0",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        deployment = ROOT / "artifacts/p5-text-inputs-v4/qwen36/base-service"
        source = Path("/home/administrator/Constrained-Decoding2/model-materials/Qwen3.6-27B")
        cls.original = AutoTokenizer.from_pretrained(source, local_files_only=True)
        cls.tokenizer_info = xgr.TokenizerInfo.from_huggingface(
            cls.original, vocab_size=248320
        )
        native_compiler = xgr.GrammarCompiler(cls.tokenizer_info, **COMPILE_OPTIONS)
        cls.native_context = native_compiler.compile_json_schema(
            '{"type":"object"}',
            any_whitespace=False,
            separators=(",", ":"),
            strict_mode=True,
        )
        cls.adapter = MixedVllmTokenizer(deployment / "tokenizer")
        profile = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        ).by_alias("qwen36")
        factory = TrustedGrammarFactory(
            source_dir=source,
            artifact=deployment / "tokenizer/mixed_tokenizer.json",
            trusted_map=ROOT / "artifacts/presearch-nine-v2/qwen36-27b/bundle/trusted/byte_permutation.json",
            profile=deployment / "tokenizer/grammar_profile.json",
            output_dir=grammar_dir,
            model_profile=profile.model_profile,
        )
        built = factory.compile(response_format_spec({"type": "json_object"}))
        cls.mixed_context = MixedGrammarCompiler(cls.adapter, 248320).compile_handle(
            built["handle"]
        )

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.original_env)
        cls.temp.cleanup()

    def matchers(self):
        stops = list(self.adapter.mixed.control_ids["generation_eos"])
        return {
            "native": self.xgr.GrammarMatcher(
                self.native_context, override_stop_tokens=stops, max_rollback_tokens=0
            ),
            "mixed": self.xgr.GrammarMatcher(
                self.mixed_context, override_stop_tokens=stops, max_rollback_tokens=0
            ),
        }

    def masks(self):
        return {
            name: self.xgr.allocate_token_bitmask(1, 248320)
            for name in ("native", "mixed")
        }

    @staticmethod
    def allowed(mask, token_id):
        return bool(int(mask[0, token_id // 32]) & (1 << (token_id % 32)))

    def test_exact_96_token_failure_is_valid_incomplete_json_prefix(self):
        matchers = self.matchers()
        masks = self.masks()
        for index, token_id in enumerate(EXACT_FAILED_JSON_OBJECT_IDS):
            with self.subTest(index=index, token_id=token_id):
                for name, matcher in matchers.items():
                    matcher.fill_next_token_bitmask(masks[name])
                    self.assertTrue(self.allowed(masks[name], token_id), name)
                self.assertEqual(
                    masks["native"].numpy().tobytes(), masks["mixed"].numpy().tobytes()
                )
                for name, matcher in matchers.items():
                    self.assertTrue(matcher.accept_token(token_id), name)
                    self.assertFalse(matcher.is_completed(), name)
                    self.assertFalse(matcher.is_terminated(), name)
        native_bytes = b"".join(
            self.tokenizer_info.decoded_vocab[token_id]
            for token_id in EXACT_FAILED_JSON_OBJECT_IDS
        )
        prefix = native_bytes.decode()
        with self.assertRaises(json.JSONDecodeError):
            json.loads(prefix)
        suffix = '":0}'
        suffix_ids = self.original.encode(suffix, add_special_tokens=False)
        for token_id in suffix_ids:
            for name, matcher in matchers.items():
                matcher.fill_next_token_bitmask(masks[name])
                self.assertTrue(self.allowed(masks[name], token_id), name)
                self.assertTrue(matcher.accept_token(token_id), name)
            self.assertEqual(
                masks["native"].numpy().tobytes(), masks["mixed"].numpy().tobytes()
            )
        self.assertTrue(matchers["native"].is_completed())
        self.assertTrue(matchers["mixed"].is_completed())
        self.assertEqual(json.loads(prefix + suffix), {prefix[2:]: 0})

    def test_real_first_token_then_unescaped_newline_is_mask_rejected(self):
        matchers = self.matchers()
        masks = self.masks()
        first = EXACT_FAILED_JSON_OBJECT_IDS[0]
        for name, matcher in matchers.items():
            matcher.fill_next_token_bitmask(masks[name])
            self.assertTrue(self.allowed(masks[name], first), name)
            self.assertTrue(matcher.accept_token(first), name)
        newline = self.original.encode("\n", add_special_tokens=False)
        self.assertEqual(len(newline), 1)
        self.assertEqual(self.tokenizer_info.decoded_vocab[newline[0]], b"\n")
        for name, matcher in matchers.items():
            matcher.fill_next_token_bitmask(masks[name])
            self.assertFalse(self.allowed(masks[name], newline[0]), name)
            self.assertFalse(matcher.accept_token(newline[0]), name)
        self.assertEqual(
            masks["native"].numpy().tobytes(), masks["mixed"].numpy().tobytes()
        )


class Qwen36StructuralToolGrammarTests(unittest.TestCase):
    """Real native/mixed dual-backend languages for Qwen auto/required/named."""

    @classmethod
    def setUpClass(cls):
        import xgrammar as xgr
        from llguidance import LLMatcher
        from llguidance.hf import from_tokenizer
        from transformers import AutoTokenizer

        cls.xgr = xgr
        cls.LLMatcher = LLMatcher
        cls.original_env = dict(os.environ)
        cls.temp = tempfile.TemporaryDirectory(prefix="p5-qwen36-v10-tools-")
        cls.grammar_root = Path(cls.temp.name) / "handles"
        cls.grammar_root.mkdir()
        os.environ.update(
            MIXED_GRAMMAR_DIRECTORY=str(cls.grammar_root),
            MIXED_GRAMMAR_MAX_THREADS="1",
            MIXED_GRAMMAR_RULE_CACHE="0",
            MIXED_GRAMMAR_DEBUG_VALIDATION="0",
            MIXED_GRAMMAR_WORKER_MAX_PROCESSES="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
        )
        cls.profile = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        ).by_alias("qwen36")
        cls.source = Path("/home/administrator/Constrained-Decoding2/model-materials/Qwen3.6-27B")
        cls.deployment = ROOT / "artifacts/p5-text-inputs-v4/qwen36/base-service"
        cls.trusted = ROOT / "artifacts/presearch-nine-v2/qwen36-27b/bundle/trusted/byte_permutation.json"
        cls.original = AutoTokenizer.from_pretrained(cls.source, local_files_only=True)
        cls.native_info = xgr.TokenizerInfo.from_huggingface(
            cls.original, vocab_size=248320
        )
        cls.native_xgr_compiler = xgr.GrammarCompiler(
            cls.native_info, **COMPILE_OPTIONS
        )
        cls.ll_tokenizer = from_tokenizer(cls.original, 248320)
        cls.adapter = MixedVllmTokenizer(cls.deployment / "tokenizer")
        cls.mixed_xgr_compiler = MixedGrammarCompiler(cls.adapter, 248320)
        cls.mixed_ll_compiler = MixedLLGuidanceCompiler(cls.adapter, 248320)
        cls.native_contexts = {}
        cls.mixed_contexts = {}
        cls.native_ll_grammars = {}
        cls.mixed_results = {}

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.original_env)
        cls.temp.cleanup()

    def spec(self, choice):
        from run_features_e2e import WEATHER_TOOLS

        return tools_spec(
            WEATHER_TOOLS,
            choice,
            model=self.profile.structural_tag_model,
            parallel_tool_calls=False,
        )

    def native(self, backend, spec):
        key = json.dumps(spec.source, sort_keys=True, ensure_ascii=False)
        if backend == "xgrammar":
            if key not in self.native_contexts:
                grammar = source_grammar(
                    spec.kind, spec.source, tokenizer_info=self.native_info
                )
                self.native_contexts[key] = self.native_xgr_compiler.compile_grammar(
                    grammar
                )
            return self.xgr.GrammarMatcher(self.native_contexts[key])
        if key not in self.native_ll_grammars:
            token_ids = tuple(
                self.original.convert_tokens_to_ids(marker)
                for marker in ("<tool_call>", "</tool_call>")
            )
            self.native_ll_grammars[key] = serialize_llguidance_grammar(
                spec.kind, spec.source, {}, qwen_tool_token_ids=token_ids
            )
        matcher = self.LLMatcher(self.ll_tokenizer, self.native_ll_grammars[key])
        self.assertFalse(matcher.is_error(), matcher.get_error())
        return matcher

    def compile_mixed(self, backend, label, spec):
        key = (backend, json.dumps(spec.source, sort_keys=True, ensure_ascii=False))
        if key in self.mixed_results:
            return self.mixed_results[key]
        result = build_grammar(
            self.source,
            self.deployment / "tokenizer/mixed_tokenizer.json",
            self.trusted,
            self.deployment / "tokenizer/grammar_profile.json",
            spec.kind,
            spec.source,
            self.grammar_root,
            backend=backend,
            model_profile=self.profile.model_profile,
        )
        self.assertEqual(result["backend"], backend)
        if backend == "xgrammar":
            self.mixed_contexts[result["handle"]] = (
                self.mixed_xgr_compiler.compile_handle(result["handle"])
            )
        self.mixed_results[key] = result
        return result

    def fresh_mixed(self, backend, result):
        if backend == "xgrammar":
            return self.xgr.GrammarMatcher(self.mixed_contexts[result["handle"]])
        return self.mixed_ll_compiler.create_matcher(result["handle"])

    def accepts(self, backend, matcher, text):
        tokens = self.original.encode(text, add_special_tokens=False)
        if backend == "xgrammar":
            for token in tokens:
                if not matcher.accept_token(token):
                    return False
            return matcher.is_completed()
        for token in tokens:
            if matcher.validate_tokens([token]) != 1:
                return False
            if not matcher.consume_tokens([token]):
                return False
        return matcher.is_accepting()

    def assert_language(self, backend, label, spec, witnesses):
        result = self.compile_mixed(backend, label, spec)
        for text, expected in witnesses:
            token_ids = self.original.encode(text, add_special_tokens=False)
            native_accepted = self.accepts(backend, self.native(backend, spec), text)
            mixed_accepted = self.accepts(backend, self.fresh_mixed(backend, result), text)
            diagnostic_only = expected is None
            with self.subTest(
                backend=backend, label=label, text=text, token_ids=token_ids,
                semantic_diagnostic_only=diagnostic_only,
            ):
                self.assertIs(type(native_accepted), bool)
                self.assertIs(type(mixed_accepted), bool)
                if diagnostic_only:
                    # Backend-specific supported ASTs need not claim the raw
                    # Qwen whitespace language. Acceptance is diagnostic only;
                    # token-by-token allow/consume and final-state parity remain.
                    self.assertEqual(native_accepted, mixed_accepted)
                else:
                    self.assertEqual(expected, native_accepted, "native")
                    self.assertEqual(expected, mixed_accepted, "mixed")

    def test_auto_real_dual_backend_handles_allow_zero_or_one_valid_call(self):
        spec = self.spec("auto")
        self.assertEqual(spec.source["format"]["type"], "triggered_tags")
        witnesses = (
            ("ordinary response", True),
            (VALID_CALL, True),
            (WRONG_CITY_CALL, False),
            (PADDED_CITY_CALL, None),
            (VALID_CALL + VALID_CALL, False),
            ("ordinary <tool_call>\n<function=", False),
        )
        for backend in ("xgrammar", "guidance"):
            self.assert_language(backend, "auto", spec, witnesses)

    def test_required_named_real_dual_backend_handles_qwen_whitespace_parity_diagnostic(self):
        named = self.spec({"type": "function", "function": {"name": "get_weather"}})
        required = self.spec("required")
        self.assertEqual(required.source, named.source)
        witnesses = (
            (VALID_CALL, True),
            (WRONG_CITY_CALL, False),
            (PADDED_CITY_CALL, None),
            (EXACT_FAILED_NONE_TEXT, False),
            (VALID_CALL + VALID_CALL, False),
        )
        for label, spec in (("required", required), ("named", named)):
            for backend in ("xgrammar", "guidance"):
                self.assert_language(backend, label, spec, witnesses)
            content = spec.source["format"]["content"]
            self.assertEqual(content["max_whitespace_cnt"], 1)


if __name__ == "__main__":
    unittest.main()
