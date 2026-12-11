import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import xgrammar as xgr
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_features_e2e", ROOT / "scripts/run_features_e2e.py")
driver = importlib.util.module_from_spec(spec)
spec.loader.exec_module(driver)


class QwenStructuralParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.args = type("Args", (), {"profile": "qwen36-27b", "p5_manifest": ROOT / "verification/manifests/nine-model-p5-text-v1.json"})()
        cls.profile = driver._p5_profile(cls.args)
        cls.source = Path("/home/administrator/Constrained-Decoding2/model-materials/Qwen3.6-27B")
        cls.reference = driver.load_reference(cls.source, cls.profile.model_profile)
        cls.native_model = ROOT / "artifacts/p5-text-inputs-v10/qwen36/native-model"
        cls.deployment = ROOT / "artifacts/p5-text-inputs-v10/qwen36/base-service"
        cls.trusted = ROOT / "artifacts/presearch-nine-v2/qwen36-27b/bundle/trusted/byte_permutation.json"
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.native_model, local_files_only=True, trust_remote_code=True)
        cls.vocab_size = cls.profile.model_profile.model_vocab_size
        cls.cases = {c["name"]: c for c in driver.structured_cases("tools", "offline")}
        cls.native_byte_vocab = driver._native_byte_vocab(cls.reference)

    def enc(self, text):
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def allowed(self, native, mixed):
        import llguidance.torch as llguidance_torch
        arrays, sets = [], []
        for matcher in (native, mixed):
            mask = xgr.allocate_token_bitmask(1, self.vocab_size)
            if hasattr(matcher, "fill_next_token_bitmask"):
                matcher.fill_next_token_bitmask(mask, 0)
            else:
                llguidance_torch.fill_next_token_bitmask(matcher, mask, 0)
            array = mask[0].numpy().view(np.uint32).copy()
            arrays.append(array)
            sets.append({i for i in range(self.vocab_size) if (array[i // 32] >> np.uint32(i % 32)) & 1})
        self.assertTrue(np.array_equal(*arrays))
        return sets[0]

    def completed(self, matcher):
        if hasattr(matcher, "is_completed"):
            return matcher.is_completed()
        return matcher.is_accepting()

    def accept(self, matcher, token):
        if hasattr(matcher, "accept_token"):
            return matcher.accept_token(token)
        return matcher.validate_tokens([token]) == 1 and matcher.consume_tokens([token])

    def consume(self, native, mixed, ids):
        for token in ids:
            self.assertIn(token, self.allowed(native, mixed))
            self.assertTrue(self.accept(native, token))
            self.assertTrue(self.accept(mixed, token))
        self.allowed(native, mixed)

    def consume_until_rejected(self, native, mixed, ids):
        for index, token in enumerate(ids):
            if token not in self.allowed(native, mixed):
                self.assertFalse(self.accept(native, token))
                self.assertFalse(self.accept(mixed, token))
                return False, index
            self.assertTrue(self.accept(native, token))
            self.assertTrue(self.accept(mixed, token))
        self.allowed(native, mixed)
        self.assertEqual(self.completed(native), self.completed(mixed))
        return self.completed(native), len(ids)

    def pair_factory(self, backend, directory, name):
        from mixed_tokenizer.grammar_build import COMPILE_OPTIONS, reference_tokenizer_info
        from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
        from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
        case = self.cases[name]
        raw = driver.tools_spec(case["tools"], case["tool_choice"], model=self.profile.structural_tag_model, parallel_tool_calls=case["parallel_tool_calls"])
        grammar = driver._f3_effective_spec(raw, backend=backend, case_name=name, native_byte_vocab=self.native_byte_vocab)
        built = driver.TrustedGrammarFactory(source_dir=self.source, artifact=self.deployment / "tokenizer/mixed_tokenizer.json", trusted_map=self.trusted, profile=self.deployment / "tokenizer/grammar_profile.json", output_dir=directory, backend=backend, model_profile=self.profile.model_profile).compile(grammar)
        native_source = driver.canonical_json(grammar.source).decode()
        adapter = MixedVllmTokenizer(self.deployment / "tokenizer")
        if backend == "xgrammar":
            native_context = xgr.GrammarCompiler(reference_tokenizer_info(self.reference, xgr), **COMPILE_OPTIONS).compile_structural_tag(native_source)
            mixed_context = MixedGrammarCompiler(adapter, self.vocab_size).compile_handle(built["handle"])
            return lambda: (xgr.GrammarMatcher(native_context), xgr.GrammarMatcher(mixed_context)), raw, grammar, built
        import llguidance
        from llguidance.hf import from_tokenizer
        from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
        from vllm.v1.structured_output.backend_types import StructuredOutputOptions
        native_ll_tokenizer = from_tokenizer(self.tokenizer, max(self.vocab_size, len(self.tokenizer)))
        serialized = serialize_guidance_grammar(StructuredOutputOptions.STRUCTURAL_TAG, grammar.source, disable_any_whitespace=True)
        mixed_compiler = MixedLLGuidanceCompiler(adapter, self.vocab_size)
        return lambda: (llguidance.LLMatcher(native_ll_tokenizer, serialized), mixed_compiler.create_matcher(built["handle"])), raw, grammar, built

    def xg_pair(self, directory, name):
        factory, _, _, _ = self.pair_factory("xgrammar", directory, name)
        return factory()

    def test_required_literal_full_prefix_whitespace_and_negatives(self):
        with tempfile.TemporaryDirectory() as temporary:
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = temporary
            native, mixed = self.xg_pair(Path(temporary), "required")
            initial = self.allowed(native, mixed)
            self.assertTrue({27, 60638, 248058} <= initial)
            wrong = self.enc("X")[0]
            self.assertNotIn(wrong, initial)
            self.assertFalse(native.accept_token(wrong))
            self.assertFalse(mixed.accept_token(wrong))
            native, mixed = self.xg_pair(Path(temporary), "required")
            self.assertTrue(native.accept_token(27))
            self.assertTrue(mixed.accept_token(27))
            self.allowed(native, mixed)
            self.assertFalse(native.accept_token(wrong))
            self.assertFalse(mixed.accept_token(wrong))
            literal = [27] + self.enc("tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</") + self.enc("tool_call>")
            native, mixed = self.xg_pair(Path(temporary), "required")
            self.consume(native, mixed, literal)
            self.assertTrue(self.completed(native) and self.completed(mixed))
            spaced = self.enc("<tool_call>\n<function=get_weather>\n<parameter=city>") + [220] + self.enc("Paris") + [197] + self.enc("</parameter>\n</function>\n</tool_call>")
            native, mixed = self.xg_pair(Path(temporary), "required")
            self.consume(native, mixed, spaced)
            self.assertTrue(self.completed(native) and self.completed(mixed))

    def test_raw_auto_plain_call_tail_and_second_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = temporary
            call = "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
            native, mixed = self.xg_pair(Path(temporary), "auto")
            self.consume(native, mixed, self.enc("ordinary text with <tool_call> but no function trigger"))
            for text in (call, "prefix " + call):
                native, mixed = self.xg_pair(Path(temporary), "auto")
                self.consume(native, mixed, self.enc(text))
                self.assertEqual(self.completed(native), self.completed(mixed))
                for wrong in (self.enc("tail")[0], self.enc(call)[0]):
                    self.assertNotIn(wrong, self.allowed(native, mixed))
                    self.assertFalse(native.accept_token(wrong))
                    self.assertFalse(mixed.accept_token(wrong))

    def test_required_named_fourteen_parity_witnesses_both_backends(self):
        prefix = self.enc("<tool_call>\n<function=get_weather>\n<parameter=city>")
        suffix = self.enc("</parameter>\n</function>\n</tool_call>")
        paris = self.enc("Paris")
        canonical = prefix + paris + suffix
        variants = [("canonical", canonical, True)]
        for label, token in (("space", 220), ("lf", 198), ("tab", 197)):
            variants.append(("pre_" + label, prefix + [token] + paris + suffix, True))
        for label, token in (("space", 220), ("lf", 198), ("tab", 197)):
            variants.append(("post_" + label, prefix + paris + [token] + suffix, True))
        # CR (token 201, not token 13='.') remains a full parity witness.
        # Its semantic legality is diagnostic-only under the locked backend AST.
        variants.append(("pre_cr", prefix + [201] + paris + suffix, None))
        variants.append(("post_cr", prefix + paris + [201] + suffix, None))
        variants.extend([
            ("two_value_whitespace", prefix + [220, 198] + paris + suffix, False),
            ("wrong_enum", prefix + self.enc("London") + suffix, False),
            ("outer_blank", self.enc("<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n\n</tool_call>"), False),
            ("trailing_text", canonical + self.enc("tail"), False),
            ("two_calls", canonical + canonical, False),
        ])
        self.assertEqual(len(variants), 14)
        with tempfile.TemporaryDirectory() as temporary:
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = temporary
            for backend in ("xgrammar", "guidance"):
                for case_name in ("required", "named"):
                    new_pair, _, _, _ = self.pair_factory(backend, Path(temporary), case_name)
                    for label, ids, positive in variants:
                        with self.subTest(backend=backend, case=case_name, witness=label):
                            native, mixed = new_pair()
                            completed, consumed = self.consume_until_rejected(native, mixed, ids)
                            self.assertEqual(self.completed(native), self.completed(mixed))
                            if positive is True:
                                self.assertTrue(completed)
                                self.assertEqual(consumed, len(ids))
                            elif positive is False:
                                self.assertFalse(completed)
                                self.assertLess(consumed, len(ids))
                            else:
                                self.assertIsNone(positive)  # semantic_diagnostic_only

    def test_guidance_auto_backend_specific_fixture_only(self):
        call = "<tool_call>\n<function=get_weather>\n<parameter=city>Paris</parameter>\n</function>\n</tool_call>"
        with tempfile.TemporaryDirectory() as temporary:
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = temporary
            new_pair, raw, effective, built = self.pair_factory("guidance", Path(temporary), "auto")
            native, mixed = new_pair()
            self.consume(native, mixed, self.enc("prefix " + call + "tail"))
            self.assertEqual(self.completed(native), self.completed(mixed))
            native, mixed = new_pair()
            completed, consumed = self.consume_until_rejected(native, mixed, self.enc("ordinary text with <tool_call> but no function trigger"))
            self.assertFalse(completed)
            self.assertLess(consumed, 9)
            declarations = driver._f3_ast_declarations(raw, effective, backend="guidance", case_name="auto", native_request={"structured_outputs": {"structural_tag": json.dumps(effective.source)}})
            self.assertTrue(declarations["backend_specific_supported_ast"])
            self.assertIs(declarations["raw_qwen_auto_language_equivalence_claimed"], False)
            self.assertEqual(declarations["native_http_ast_sha256"], declarations["effective_ast_sha256"])
            self.assertEqual(declarations["mixed_factory_ast_sha256"], declarations["mask_replay_ast_sha256"])
            self.assertTrue(built["handle"].startswith("lgram_"))

    def test_f5_guidance_signed_marker_positive_and_legacy_negative(self):
        markers = driver.thinking_contract(self.profile, driver.build_profile_parser_bindings(self.profile))
        ids = self.enc(markers["think_end"] + '{"city":"Paris"}')
        with tempfile.TemporaryDirectory() as temporary:
            factory = driver.TrustedGrammarFactory(source_dir=self.source, artifact=self.deployment / "tokenizer/mixed_tokenizer.json", trusted_map=self.trusted, profile=self.deployment / "tokenizer/grammar_profile.json", output_dir=Path(temporary), backend="guidance", model_profile=self.profile.model_profile)
            kwargs = dict(prompt_state="open", thinking_max_chars=16, thinking_end=markers["think_end"], response_open=markers["response_open"], response_close=markers["response_close"])
            signed = driver.thinking_json_spec(driver.WEATHER_SCHEMA, **kwargs, thinking_end_token_id=markers["think_end_ids"][0], token_marker_ids=driver._s3b_guidance_token_markers(markers))
            built = factory.compile(signed)
            result = driver._production_native_mixed_mask_replay(profile=self.profile, reference=self.reference, native_model=self.native_model, deployment=self.deployment, grammar_directory=Path(temporary), spec=signed, handle=built["handle"], backend="guidance", output_ids=ids)
            self.assertEqual(result["scope"], "FULL_OUTPUT")
            legacy = driver.thinking_json_spec(driver.WEATHER_SCHEMA, **kwargs)
            legacy_built = factory.compile(legacy)
            with self.assertRaises(AssertionError):
                driver._production_native_mixed_mask_replay(profile=self.profile, reference=self.reference, native_model=self.native_model, deployment=self.deployment, grammar_directory=Path(temporary), spec=legacy, handle=legacy_built["handle"], backend="guidance", output_ids=ids)

    def test_f6_body_prefix_positive_and_wrong_prefix_negative(self):
        markers = driver.thinking_contract(self.profile, driver.build_profile_parser_bindings(self.profile))
        response = {"type": "json_schema", "json_schema": {"name": "s3b_weather", "strict": True, "schema": driver.WEATHER_SCHEMA}}
        grammar = driver.native_thinking_response_spec(response, prompt_state="open", enable_in_reasoning=False, thinking_max_chars=16, thinking_end=markers["think_end"], response_open=markers["response_open"], response_close=markers["response_close"])
        prefix = list(markers["think_end_ids"])
        ids = prefix + self.enc('{"city":"Paris"}')
        with tempfile.TemporaryDirectory() as temporary:
            built = driver.TrustedGrammarFactory(source_dir=self.source, artifact=self.deployment / "tokenizer/mixed_tokenizer.json", trusted_map=self.trusted, profile=self.deployment / "tokenizer/grammar_profile.json", output_dir=Path(temporary), backend="xgrammar", model_profile=self.profile.model_profile).compile(grammar)
            result = driver._production_native_mixed_mask_replay(profile=self.profile, reference=self.reference, native_model=self.native_model, deployment=self.deployment, grammar_directory=Path(temporary), spec=grammar, handle=built["handle"], backend="xgrammar", output_ids=ids, reasoning_prefix_ids=prefix)
            self.assertEqual(result["scope"], "REASONING_PREFIX_THEN_BODY")
            self.assertEqual(result["reasoning_prefix"]["token_ids"], prefix)
            with self.assertRaises(AssertionError):
                driver._production_native_mixed_mask_replay(profile=self.profile, reference=self.reference, native_model=self.native_model, deployment=self.deployment, grammar_directory=Path(temporary), spec=grammar, handle=built["handle"], backend="xgrammar", output_ids=ids, reasoning_prefix_ids=[self.enc("X")[0]])


if __name__ == "__main__":
    unittest.main()
