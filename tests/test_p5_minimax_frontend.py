"""Real MiniMax-M3 scoped per-native-ID TrustedFrontend regressions."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_p4_minimax_http as p4
from mixed_tokenizer.codec import decode_bytes
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.transport import encode_envelope


class MiniMaxPerIdFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, cls.runtime, cls.permutation = p4.prepare_bundle()
        cls.reference = p4.load_reference(p4.reference_source(), p4.PROFILE)
        cls.native = p4.trusted_native_tokenizer()
        cls.frontend = cls._build(cls.reference)

    @classmethod
    def _build(cls, reference, *, runtime_marker=True):
        def frontend(*_args, **_kwargs):
            return reference

        kwargs = {
            "profile_id": cls.runtime.profile_id,
            "artifact_digest": cls.runtime.artifact_digest,
            "permutation_commitment": cls.runtime.permutation_commitment,
            "model_profile": p4.PROFILE,
            "mixed_runtime": cls.runtime if runtime_marker else None,
        }
        with patch("mixed_tokenizer.frontend.load_reference", frontend):
            return TrustedFrontend(
                p4.reference_source(), cls.permutation, **kwargs
            )

    def _assert_native_equal(self, text: str) -> list[int]:
        native_encoding = self.native.backend_tokenizer.encode(
            text, add_special_tokens=False
        )
        adapter_encoding = self.frontend._minimax_native_tokenizer.encode(
            text, add_special_tokens=False
        )
        native_ids = self.native.encode(text, add_special_tokens=False)
        self.assertEqual(native_encoding.ids, native_ids)
        self.assertEqual(adapter_encoding.ids, native_ids)
        self.assertEqual(adapter_encoding.offsets, native_encoding.offsets)
        self.assertEqual(adapter_encoding.tokens, native_encoding.tokens)

        expected = p4.prepare_trusted_text(
            text, self.native, self.runtime, self.permutation, self.reference
        )
        envelope = self.frontend.prepare_text(text)
        self.assertEqual(envelope, expected)
        mixed_ids = encode_envelope(serialize_envelope(envelope), self.runtime)
        self.assertEqual(mixed_ids, native_ids)
        self.assertEqual(
            self.native.decode(mixed_ids, skip_special_tokens=False),
            self.native.decode(native_ids, skip_special_tokens=False),
        )
        self.assertEqual(len(envelope["segments"]), len(native_ids))
        for token_id, segment in zip(native_ids, envelope["segments"], strict=True):
            if segment["kind"] == "added":
                self.assertIn(token_id, self.runtime.added_ids)
                self.assertEqual(segment["id"], token_id)
            else:
                self.assertEqual(segment["kind"], "ordinary")
                mixed = decode_bytes(segment["bytes_b64"])
                self.assertEqual(self.runtime.encode_segment(mixed), [token_id])
        return mixed_ids

    def test_real_native_ids_offsets_decode_nfc_and_p4_envelopes(self):
        texts = (
            "ASCII only: Paris 123.",
            "中文与ASCII mixed: 巴黎 Paris 42",
            "Cafe\u0301",
            "Caf\u00e9",
            "A\u030A and \u212b and \u6c49\u5b57",
            "combining: g\u0301 a\u0308 n\u0303; emoji: \U0001f680",
            '{"city":"Paris","text":"\u00e9 \u5df4\u9ece"}',
        )
        for text in texts:
            with self.subTest(text=text):
                self._assert_native_equal(text)

    def test_all_sixty_real_timestamp_native_sequences(self):
        timestamps = p4.timestamp_bindings(self.native)
        self.assertEqual(len(timestamps), 60)
        for second, (text, expected_ids) in enumerate(timestamps.items()):
            with self.subTest(second=second):
                self.assertEqual(self._assert_native_equal(text), expected_ids)

    def test_added_tokens_and_rendered_chat_match_native_and_p4(self):
        texts = (
            "<mm:think>reason</mm:think>",
            "prefix ]<]image[>[ middle ]<]video[>[ suffix",
            "<mm:think>x</mm:think> ]<]image[>[]<]video[>[",
            p4.render_chat(self.native),
        )
        for text in texts:
            with self.subTest(length=len(text)):
                ids = self._assert_native_equal(text)
                self.assertTrue(ids)
        added = self.frontend.prepare_text(texts[1])["segments"]
        added_ids = [x["id"] for x in added if x["kind"] == "added"]
        self.assertIn(200025, added_ids)
        self.assertIn(200026, added_ids)

    def test_profile_drift_missing_runtime_and_bad_byte_binding_fail_closed(self):
        with self.subTest(case="other_profile_none_postprocessor"):
            wrong_profile = dataclasses.replace(
                self.reference, profile_name="qwen38-27b"
            )
            with self.assertRaisesRegex(ValueError, "postprocessor changes"):
                self._build(wrong_profile)
        with self.subTest(case="minimax_normalizer_drift"):
            tokenizer = copy.deepcopy(self.reference.tokenizer)
            tokenizer["normalizer"] = None
            drift = dataclasses.replace(self.reference, tokenizer=tokenizer)
            with self.assertRaisesRegex(ValueError, "unsupported trusted normalizer"):
                self._build(drift)
        with self.subTest(case="minimax_postprocessor_drift"):
            tokenizer = copy.deepcopy(self.reference.tokenizer)
            tokenizer["post_processor"] = {
                "type": "ByteLevel",
                "add_prefix_space": False,
                "trim_offsets": False,
                "use_regex": False,
            }
            drift = dataclasses.replace(self.reference, tokenizer=tokenizer)
            with self.assertRaisesRegex(ValueError, "postprocessor changes"):
                self._build(drift)
        with self.subTest(case="minimax_missing_runtime"):
            with self.assertRaisesRegex(ValueError, "requires the bound mixed runtime"):
                self._build(self.reference, runtime_marker=False)
        with self.subTest(case="ordinary_added_byte_collision"):
            vocab = dict(self.reference.vocab)
            vocab[200025] = b"wrong ordinary bytes"
            drift = dataclasses.replace(self.reference, vocab=vocab)
            with self.assertRaisesRegex(ValueError, "token bytes disagree"):
                self._build(drift)

    def test_real_required_and_named_guidance_masked_special_after_whitespace(self):
        import llguidance
        from llguidance.hf import from_tokenizer
        from mixed_tokenizer.llguidance_build import build_llguidance_grammar
        from mixed_tokenizer.p5_inputs import native_tokenizer
        from mixed_tokenizer.p5_text import load_p5_text_manifest
        from mixed_tokenizer.trusted_constraints import tools_spec
        from run_features_e2e import WEATHER_TOOLS
        from vllm.v1.structured_output.structural_tag import (
            serialize_modern_structural_tag,
        )

        # Actual failed v9-r3 required request through token 200058, followed
        # by the remaining invoke suffix, explicit namespace and tool_call end.
        real_ids = [
            200058, 200052, 10, 200058, 60, 88638, 1925, 1139,
            848, 95, 51872, 34, 62, 14870, 200058, 60, 44044, 62,
            44890, 200058, 1579, 44044, 6983, 200058,
            1579, 88638, 1100, 200058, 200053,
        ]
        print(
            "scheme3_binary_sha256",
            hashlib.sha256(Path(llguidance._lib.__file__).read_bytes()).hexdigest(),
        )
        profile = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        ).by_alias("minimax3")
        original = native_tokenizer(self.reference)
        ll_tokenizer = from_tokenizer(
            original,
            self.runtime.model_vocab_size,
            eos_token=list(self.reference.stop_token_ids),
        )
        failed_raw = (
            ROOT
            / "verification/evidence/p5-minimax-v9-required-real-f3-failed-prepared.json"
        ).read_bytes()
        self.assertEqual(
            hashlib.sha256(failed_raw).hexdigest(),
            "f1e75e6dc4aa246338df67c1d0950bfa37afe1db1b86e3cd83210a083dc23979",
        )
        named_choice = {"type": "function", "function": {"name": "get_weather"}}

        def allowed(mask, token_id):
            return bool(mask[token_id // 8] & (1 << (token_id % 8)))

        for mode, choice, preserved in (
            ("required", "required", failed_raw),
            ("named", named_choice, None),
        ):
            spec = tools_spec(
                WEATHER_TOOLS, choice, model="minimax_m3", parallel_tool_calls=False
            )
            serialized = serialize_modern_structural_tag(spec.source)
            with tempfile.TemporaryDirectory(prefix=f"p5-minimax-{mode}-replay-") as td:
                built = build_llguidance_grammar(
                    profile.source_dir,
                    profile.runtime_artifact,
                    profile.trusted_map,
                    spec.kind,
                    spec.source,
                    Path(td),
                    model_profile=profile.model_profile,
                )
                fresh_raw = (Path(td) / (built["handle"] + ".json")).read_bytes()
                variants = [("fresh", fresh_raw)]
                if preserved is not None:
                    variants.append(("preserved_real_failure", preserved))
                for label, prepared in variants:
                    with self.subTest(mode=mode, artifact=label):
                        native = llguidance.LLMatcher(ll_tokenizer, serialized)
                        mixed = llguidance.LLScheme3Env(
                            profile.runtime_artifact.read_bytes(), terminal_policy="canonical"
                        ).create_matcher(prepared)
                        for index, token_id in enumerate(real_ids):
                            native_mask = native.compute_bitmask()
                            mixed_mask = mixed.compute_bitmask()
                            self.assertEqual(
                                native_mask, mixed_mask, (mode, label, index, token_id)
                            )
                            self.assertTrue(
                                allowed(native_mask, token_id), (mode, label, index)
                            )
                            self.assertTrue(
                                native.consume_token(token_id),
                                (mode, label, index, "native"),
                            )
                            self.assertTrue(
                                mixed.consume_token(token_id),
                                (mode, label, index, "mixed"),
                            )
                        self.assertTrue(native.is_accepting())
                        self.assertTrue(mixed.is_accepting())
                        native_mask = native.compute_bitmask()
                        mixed_mask = mixed.compute_bitmask()
                        self.assertEqual(native_mask, mixed_mask)
                        self.assertTrue(allowed(native_mask, 200020))
                        self.assertTrue(native.deep_copy().consume_token(200020))
                        self.assertTrue(mixed.deep_copy().consume_token(200020))

    def test_minimax_auto_guidance_zero_or_one_call_semantics(self):
        import llguidance
        from llguidance.hf import from_tokenizer
        from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
        from mixed_tokenizer.p5_inputs import native_tokenizer
        from mixed_tokenizer.trusted_constraints import tools_spec
        from run_features_e2e import WEATHER_TOOLS
        from vllm.parser.minimax_m3 import NAMESPACE, TOOL_CALL_START

        original = native_tokenizer(self.reference)
        ll_tokenizer = from_tokenizer(original, self.runtime.model_vocab_size)
        spec = tools_spec(
            WEATHER_TOOLS, "auto", model="minimax_m3", parallel_tool_calls=False
        )
        before = copy.deepcopy(spec.source)
        serialized = serialize_llguidance_grammar("structural_tag", spec.source, {})
        self.assertEqual(spec.source, before)

        def call(city="Paris"):
            return (
                f"{NAMESPACE}<tool_call>\n"
                f'{NAMESPACE}<invoke name="get_weather">\n'
                f"{NAMESPACE}<city>{city}{NAMESPACE}</city>"
                f"{NAMESPACE}</invoke>\n{NAMESPACE}</tool_call>"
            )

        def accepts(text):
            matcher = llguidance.LLMatcher(ll_tokenizer, serialized)
            for token_id in original.encode(text, add_special_tokens=False):
                if matcher.validate_tokens([token_id]) != 1:
                    return False
                if not matcher.consume_tokens([token_id]):
                    return False
            return matcher.is_accepting()

        for text in ("", "ordinary text", call(), "before " + call(), call() + " after"):
            with self.subTest(accept=text):
                self.assertTrue(accepts(text))
        for text in (
            call("London"),
            call() + call(),
            "plain <mm:think> forbidden",
            "ordinary " + TOOL_CALL_START + " incomplete",
        ):
            with self.subTest(reject=text):
                self.assertFalse(accepts(text))

        non_minimax = copy.deepcopy(spec.source)
        non_minimax["format"]["tags"][0]["content"].pop("style")
        with self.assertRaisesRegex(ValueError, "unsupported modern structural tag"):
            serialize_llguidance_grammar("structural_tag", non_minimax, {})
        multi = copy.deepcopy(spec.source)
        multi["format"]["stop_after_first"] = False
        with self.assertRaisesRegex(ValueError, "stop_after_first=true"):
            serialize_llguidance_grammar("structural_tag", multi, {})

    def test_f3_native_tool_validator_required_named_auto_and_none(self):
        from vllm.parser.minimax_m3 import NAMESPACE
        from run_features_e2e import _native_tool_validation, structured_cases
        from mixed_tokenizer.p5_inputs import build_profile_parser_bindings
        from mixed_tokenizer.p5_text import load_p5_text_manifest

        profile = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        ).by_alias("minimax3")
        bound = build_profile_parser_bindings(profile)
        cases = {case["name"]: case for case in structured_cases("tools", "probe")}

        def weather(city="Paris"):
            return (
                f"{NAMESPACE}<tool_call>"
                f'{NAMESPACE}<invoke name="get_weather">'
                f"{NAMESPACE}<city>{city}{NAMESPACE}</city>"
                f"{NAMESPACE}</invoke>{NAMESPACE}</tool_call>"
            )

        for name, text, expected in (
            ("none", "ordinary text without tools", 0),
            ("auto", "ordinary text without tools", 0),
            ("auto", weather(), 1),
            ("required", weather(), 1),
            ("named", weather(), 1),
        ):
            with self.subTest(case=name, calls=expected):
                result = _native_tool_validation(profile, bound, cases[name], text)
                self.assertEqual(result["calls"], expected)
                self.assertEqual(result["native_parser"], "minimax_m3")
        for name, text in (
            ("required", "ordinary text without tools"),
            ("named", "ordinary text without tools"),
            ("required", weather("London")),
            ("named", weather("London")),
        ):
            with self.subTest(reject=name, text=text):
                with self.assertRaises(AssertionError):
                    _native_tool_validation(profile, bound, cases[name], text)

    def test_f3_token_format_end_requires_exact_terminal_output_id(self):
        from run_features_e2e import (
            WEATHER_TOOLS,
            _native_structural_end_token_ids,
            _native_tool_call_observation,
            _native_tool_parse,
            _native_tool_validation,
            structured_cases,
        )
        from mixed_tokenizer.p5_inputs import build_profile_parser_bindings
        from mixed_tokenizer.p5_text import load_p5_text_manifest
        from mixed_tokenizer.trusted_constraints import tools_spec

        profile = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        ).by_alias("minimax3")
        bound = build_profile_parser_bindings(profile)
        cases = {case["name"]: case for case in structured_cases("tools", "probe")}
        named_choice = {"type": "function", "function": {"name": "get_weather"}}
        real_ids = [
            200058, 200052, 10, 200058, 60, 88638, 1925, 1139,
            848, 95, 51872, 34, 62, 14870, 200058, 60, 44044, 62,
            44890, 200058, 1579, 44044, 6983, 200058,
            1579, 88638, 1100, 200058, 200053,
        ]
        original_ids = list(real_ids)
        text = self.native.decode(real_ids, skip_special_tokens=False)
        namespace = "]<]minimax[>["
        partial = text[: text.index(namespace + "<city>")]
        partial_ids = self.native.encode(partial, add_special_tokens=False)

        for name, choice in (("required", "required"), ("named", named_choice)):
            spec = tools_spec(
                WEATHER_TOOLS, choice, model="minimax_m3", parallel_tool_calls=False
            )
            end_formats = []

            def collect_ends(node):
                if isinstance(node, dict):
                    for key, value in node.items():
                        if key == "end":
                            end_formats.append(value)
                        collect_ends(value)
                elif isinstance(node, list):
                    for value in node:
                        collect_ends(value)

            collect_ends(spec.source)
            self.assertIn({"type": "token", "token": 200053}, end_formats)
            self.assertEqual(_native_structural_end_token_ids(spec.source), {200053})
            validation = _native_tool_validation(profile, bound, cases[name], text)
            self.assertEqual(validation["calls"], 1)
            self.assertEqual(validation["arguments"], {"city": "Paris"})
            observation = _native_tool_call_observation(
                profile, bound, cases[name], text, spec, output_ids=real_ids
            )
            self.assertEqual(real_ids, original_ids)
            self.assertTrue(observation["closure_markers_available"])
            self.assertTrue(observation["explicit_structural_closure"])
            self.assertFalse(observation["literal_structural_closure"])
            self.assertTrue(observation["token_structural_closure"])
            self.assertEqual(observation["terminal_output_id"], 200053)
            self.assertEqual(observation["complete_calls"], 1)

            for negative, output_ids in (
                ("middle", real_ids[:-1] + [200053, 200058]),
                ("missing", real_ids[:-1]),
                ("wrong", real_ids[:-1] + [200052]),
                ("empty", []),
                ("not_supplied", None),
            ):
                with self.subTest(case=name, negative=negative):
                    rejected = _native_tool_call_observation(
                        profile, bound, cases[name], text, spec, output_ids=output_ids
                    )
                    self.assertTrue(rejected["closure_markers_available"])
                    self.assertFalse(rejected["token_structural_closure"])
                    self.assertFalse(rejected["explicit_structural_closure"])

            partial_calls = _native_tool_parse(profile, bound, cases[name], partial)
            self.assertEqual(len(partial_calls), 1)
            self.assertEqual(partial_calls[0].function.arguments, "{}")
            incomplete = _native_tool_call_observation(
                profile, bound, cases[name], partial, spec, output_ids=partial_ids
            )
            self.assertFalse(incomplete["explicit_structural_closure"])
            self.assertEqual(incomplete["parser_exposed_calls"], 1)
            self.assertEqual(incomplete["complete_calls"], 0)
            self.assertEqual(incomplete["partial_calls"], 1)
            with self.assertRaises(AssertionError):
                _native_tool_validation(profile, bound, cases[name], partial)

        for invalid in (True, -1, "200053", None):
            with self.subTest(invalid_end_token=invalid):
                with self.assertRaisesRegex(ValueError, "nonnegative int"):
                    _native_structural_end_token_ids(
                        {"end": {"type": "token", "token": invalid}}
                    )
        self.assertEqual(
            _native_structural_end_token_ids({
                "begin": {"type": "token", "token": 200053},
                "content": {"type": "token", "token": 200053},
            }),
            set(),
        )

    def test_f3_none_spec_observes_zero_calls_but_never_closes_a_call(self):
        from run_features_e2e import (
            _native_tool_call_observation,
            _native_tool_validation,
            structured_cases,
        )
        from mixed_tokenizer.p5_inputs import build_profile_parser_bindings
        from mixed_tokenizer.p5_text import load_p5_text_manifest

        profile = load_p5_text_manifest(
            ROOT / "verification/manifests/nine-model-p5-text-v1.json"
        ).by_alias("minimax3")
        bound = build_profile_parser_bindings(profile)
        cases = {case["name"]: case for case in structured_cases("tools", "probe")}
        plain = "ordinary text without tools"
        plain_ids = self.native.encode(plain, add_special_tokens=False)
        original = list(plain_ids)
        for name in ("none", "auto"):
            validation = _native_tool_validation(profile, bound, cases[name], plain)
            self.assertTrue(validation["valid"])
            self.assertEqual(validation["calls"], 0)
            observation = _native_tool_call_observation(
                profile, bound, cases[name], plain, None, output_ids=plain_ids
            )
            self.assertEqual(observation["parser_exposed_calls"], 0)
            self.assertEqual(observation["complete_calls"], 0)
            self.assertEqual(observation["partial_calls"], 0)
            self.assertFalse(observation["closure_markers_available"])
            self.assertFalse(observation["explicit_structural_closure"])
            self.assertFalse(observation["literal_structural_closure"])
            self.assertFalse(observation["token_structural_closure"])
            self.assertEqual(observation["structural_end_token_ids"], [])
            self.assertEqual(observation["terminal_output_id"], plain_ids[-1])
            self.assertEqual(plain_ids, original)

        real_ids = [
            200058, 200052, 10, 200058, 60, 88638, 1925, 1139,
            848, 95, 51872, 34, 62, 14870, 200058, 60, 44044, 62,
            44890, 200058, 1579, 44044, 6983, 200058,
            1579, 88638, 1100, 200058, 200053,
        ]
        text = self.native.decode(real_ids, skip_special_tokens=False)
        for name in ("required", "named"):
            validation = _native_tool_validation(profile, bound, cases[name], text)
            self.assertEqual(validation["calls"], 1)
            self.assertEqual(validation["arguments"], {"city": "Paris"})
            observation = _native_tool_call_observation(
                profile, bound, cases[name], text, None, output_ids=real_ids
            )
            self.assertEqual(observation["parser_exposed_calls"], 1)
            self.assertFalse(observation["closure_markers_available"])
            self.assertFalse(observation["explicit_structural_closure"])
            self.assertTrue(validation["calls"] and not observation["explicit_structural_closure"])
            self.assertEqual(real_ids[-1], 200053)

    def test_response_format_validators_expose_strict_success_contract(self):
        from run_features_e2e import (
            _valid_any,
            _valid_json_object,
            _valid_structural,
            _valid_weather,
        )

        text = _valid_any("abc")
        self.assertEqual(text, {"accepted": True, "characters": 3, "valid": True})
        json_object = _valid_json_object('{"b": 2, "a": 1}')
        self.assertEqual(
            json_object,
            {"json_type": "object", "keys": ["a", "b"], "valid": True},
        )
        weather = _valid_weather('{"city":"Paris"}')
        structural = _valid_structural('<result>{"value":5}</result>')
        self.assertTrue(weather["valid"])
        self.assertTrue(structural["valid"])
        self.assertTrue(all(
            validation.get("valid") is True
            for validation in (text, json_object, weather, structural)
        ))

        for invalid in ("{", "[1]", "null", '"string"', "1"):
            with self.subTest(invalid_json_object=invalid):
                with self.assertRaises((ValueError, AssertionError)):
                    _valid_json_object(invalid)
        for invalid in ('{"city":"London"}', '{}', '{"city":"Paris","x":1}'):
            with self.subTest(invalid_weather=invalid):
                with self.assertRaises(AssertionError):
                    _valid_weather(invalid)
        for invalid in (
            '<result>{"value":10}</result>',
            '<result>{"value":"5"}</result>',
            '<result>{"other":5}</result>',
            '<result>{"value":5}</result>trailing',
        ):
            with self.subTest(invalid_structural=invalid):
                with self.assertRaises((ValueError, AssertionError)):
                    _valid_structural(invalid)

    def test_bad_one_token_span_and_empty_input_fail_closed(self):
        self.assertEqual(self._assert_native_equal(""), [])
        with patch.object(self.runtime, "encode_segment", return_value=[]):
            with self.assertRaisesRegex(ValueError, "exact mixed one-token span"):
                self.frontend.prepare_text("Paris")
        with patch(
            "mixed_tokenizer.frontend.load_reference",
            side_effect=ValueError("source checksum mismatch: tokenizer.json"),
        ):
            with self.assertRaisesRegex(ValueError, "source checksum mismatch"):
                TrustedFrontend(
                    p4.reference_source(),
                    self.permutation,
                    profile_id=self.runtime.profile_id,
                    artifact_digest=self.runtime.artifact_digest,
                    permutation_commitment=self.runtime.permutation_commitment,
                    model_profile=p4.PROFILE,
                    mixed_runtime=self.runtime,
                )


if __name__ == "__main__":
    unittest.main()