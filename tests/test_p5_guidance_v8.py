"""Regression tests for the v8 native/mixed Guidance boundary fixes."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import llguidance
from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer
from vllm.v1.structured_output.backend_guidance import serialize_guidance_grammar
from vllm.v1.structured_output.backend_types import StructuredOutputOptions

from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.llguidance_build import build_llguidance_grammar
from mixed_tokenizer.p5_inputs import build_profile_parser_bindings, thinking_contract
from mixed_tokenizer.p5_text import load_p5_text_manifest
from mixed_tokenizer.trusted_thinking import (
    native_thinking_response_spec,
    thinking_json_spec,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = load_p5_text_manifest(
    ROOT / "verification/manifests/nine-model-p5-text-v1.json"
)
JSON_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "s3b_weather",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"city": {"type": "string", "enum": ["Paris"]}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
STRUCTURAL_FORMAT = {
    "type": "structural_tag",
    "format": {
        "type": "tag",
        "begin": "<result>",
        "content": {
            "type": "json_schema",
            "max_whitespace_cnt": 2,
            "json_schema": {
                "type": "object",
                "properties": {"value": {"type": "integer", "enum": [7]}},
                "required": ["value"],
                "additionalProperties": False,
            },
        },
        "end": "</result>",
    },
}


def allowed(mask: bytes, token: int) -> bool:
    return bool(mask[token // 8] & (1 << (token % 8)))


class P5GuidanceV8Tests(unittest.TestCase):
    def test_marker_ast_is_explicit_and_default_is_unchanged(self):
        kwargs = {
            "prompt_state": "open",
            "thinking_end": "</think>",
            "response_open": "<response>",
            "response_close": "</response>",
        }
        schema = JSON_FORMAT["json_schema"]["schema"]
        baseline = thinking_json_spec(schema, **kwargs)
        self.assertEqual(
            baseline.source,
            thinking_json_spec(schema, token_marker_ids=None, **kwargs).source,
        )
        bound = thinking_json_spec(
            schema,
            token_marker_ids={
                "</think>": (11, 12, 13),
                "<response>": (14, 15, 16),
                "</response>": (17, 18, 19),
            },
            **kwargs,
        )
        token_nodes = []

        def visit(value):
            if isinstance(value, dict):
                if value.get("type") == "token":
                    token_nodes.append(value["token"])
                for child in value.values():
                    visit(child)
            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(bound.source)
        self.assertEqual(token_nodes, list(range(11, 20)))
        # The literal remains an any_text exclusion, not a grammar relaxation.
        self.assertIn("</think>", json.dumps(bound.source))
        for malformed in ((), (True,), (1, None)):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                thinking_json_spec(
                    schema,
                    token_marker_ids={"</think>": malformed},
                    **kwargs,
                )

    def _build_pair(
        self,
        alias: str,
        response_format: dict,
        enabled: bool,
        prompt_state: str = "open",
    ):
        profile = MANIFEST.by_alias(alias)
        bindings = build_profile_parser_bindings(profile)
        markers = thinking_contract(profile, bindings)
        token_map = {
            markers[role]: tuple(markers[role + "_ids"])
            for role in ("think_end", "response_open", "response_close")
            if markers[role]
        }
        spec = native_thinking_response_spec(
            response_format,
            prompt_state=prompt_state,
            enable_in_reasoning=enabled,
            thinking_max_chars=16,
            thinking_end_token_id=(
                markers["think_end_ids"][0]
                if len(markers["think_end_ids"]) == 1
                else None
            ),
            thinking_end=markers["think_end"],
            response_open=markers["response_open"],
            response_close=markers["response_close"],
            token_marker_ids=token_map,
        )
        native_tokenizer = KimiTikTokenTokenizer.from_pretrained(
            ROOT
            / "artifacts/p5-text-inputs-v4"
            / alias
            / "native-model/tokenizer",
            local_files_only=True,
            trust_remote_code=False,
        )
        request_type = (
            StructuredOutputOptions.STRUCTURAL_TAG
            if spec.kind == "structural_tag"
            else StructuredOutputOptions.JSON
        )
        serialized = serialize_guidance_grammar(request_type, spec.source, True, False)
        native = llguidance.LLMatcher(native_tokenizer.llg_tokenizer, serialized)
        with tempfile.TemporaryDirectory(prefix=f"p5-v8-{alias}-") as temporary:
            built = build_llguidance_grammar(
                profile.source_dir,
                profile.runtime_artifact,
                profile.trusted_map,
                spec.kind,
                spec.source,
                Path(temporary),
                model_profile=profile.model_profile,
            )
            adapter = MixedVllmTokenizer(
                ROOT
                / "artifacts/p5-text-inputs-v4"
                / alias
                / "base-service/tokenizer"
            )
            with patch.dict(
                os.environ,
                {
                    "MIXED_GRAMMAR_DIRECTORY": temporary,
                    "MIXED_GRAMMAR_PROCESS_ISOLATION": "0",
                },
                clear=False,
            ):
                compiler = MixedLLGuidanceCompiler(adapter, adapter.vocab_size)
                mixed = compiler.create_matcher(built["handle"])
            self.last_build_handle = built["handle"]
            self.last_prepared = (Path(temporary) / (built["handle"] + ".json")).read_bytes()
        self.assertEqual(compiler.terminal_policy, "canonical")
        self.assertEqual(
            compiler.eos_token_ids, frozenset(native_tokenizer._grammar_stop_token_ids)
        )
        return native_tokenizer, native, mixed, markers

    def _assert_pair_prefix(self, tokenizer, native, mixed, ids):
        for index, token in enumerate(ids):
            native_mask = native.compute_bitmask()
            mixed_mask = mixed.compute_bitmask()
            self.assertEqual(native_mask, mixed_mask, (index, token))
            self.assertTrue(allowed(native_mask, token), (index, token))
            self.assertTrue(native.consume_token(token), (index, native.get_error()))
            self.assertTrue(mixed.consume_token(token), (index, mixed.get_error()))
        self.assertTrue(native.is_accepting(), native.get_error())
        self.assertTrue(mixed.is_accepting(), mixed.get_error())
        native_mask = native.compute_bitmask()
        mixed_mask = mixed.compute_bitmask()
        self.assertEqual(native_mask, mixed_mask)
        for eos in tokenizer._grammar_stop_token_ids:
            self.assertTrue(allowed(native_mask, eos))
            for matcher in (native, mixed):
                clone = matcher.deep_copy()
                self.assertTrue(clone.consume_token(eos))
                self.assertFalse(clone.is_error())

    def _assert_native_mixed_path(
        self, alias: str, response_format: dict, body: str, enabled: bool
    ):
        tokenizer, native, mixed, markers = self._build_pair(
            alias, response_format, enabled
        )
        ids = []
        if enabled:
            ids.extend(markers["think_end_ids"])
        ids.extend(markers["response_open_ids"])
        body_ids = tokenizer.encode(body, add_special_tokens=False)
        self.assertEqual(tokenizer.decode(body_ids), body)
        ids.extend(body_ids)
        ids.extend(markers["response_close_ids"])
        self._assert_pair_prefix(tokenizer, native, mixed, ids)
        return tokenizer, native, mixed, markers

    def test_k26_structural_native_mixed_terminal_union(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self._assert_native_mixed_path(
                    "kimi26",
                    STRUCTURAL_FORMAT,
                    '<result>{"value":7}</result>',
                    enabled,
                )

    def test_k26_real_f6_forced_suffix_prefix(self):
        # Exact enabled/open_structural_tag native output and prepared handle
        # from the fresh v8 HTTP attempt, preserved without prompt text.
        real_ids = [
            163607, 27, 3489, 29, 1028, 134876, 869, 13263,
            777, 198, 22, 382, 18727, 3489, 29, 163586,
        ]
        old_handle = "lgram_b14e4ce1c3e3e6426dc39a4149a5e0684d0de8d3cfde1ce0f6f0dc30d1d1b80e"
        old_raw = (
            ROOT / "verification/evidence/p5-guidance-v8-k26-real-f6-failed-prepared.json"
        ).read_bytes()
        profile = MANIFEST.by_alias("kimi26")
        old = llguidance.LLScheme3Env(
            profile.runtime_artifact.read_bytes(), terminal_policy="canonical"
        ).create_matcher(old_raw)
        for token in real_ids[:12]:
            self.assertTrue(allowed(old.compute_bitmask(), token))
            self.assertTrue(old.consume_token(token))
        self.assertFalse(allowed(old.compute_bitmask(), real_ids[12]))
        self.assertIn("missing compiled forced suffix tokenization", old.get_error())

        tokenizer, native, mixed, _ = self._build_pair(
            "kimi26", STRUCTURAL_FORMAT, True
        )
        self.assertNotEqual(self.last_build_handle, old_handle)
        self._assert_pair_prefix(tokenizer, native, mixed, real_ids[:-1])

    def test_k3_closed_structural_prepare_and_direct_tail(self):
        # These two specs previously failed before HTTP with conflicting prefix
        # forced tokenization. No K3 real native HTTP output is claimed here.
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                tokenizer, native, mixed, markers = self._build_pair(
                    "kimi3", STRUCTURAL_FORMAT, enabled, prompt_state="closed"
                )
                self.assertEqual(
                    markers["response_close_ids"], (163588, 12092, 163589)
                )
                body_ids = tokenizer.encode(
                    '<result>{"value":7}</result>', add_special_tokens=False
                )
                ids = body_ids + list(markers["response_close_ids"])
                self._assert_pair_prefix(tokenizer, native, mixed, ids)

    def test_k3_real_f6_open_json_forced_enum_suffix(self):
        # Exact default native HTTP IDs from r2. The first three reasoning-end
        # tokens are consumed outside the response grammar; final EOS is tested
        # separately by _assert_pair_prefix.
        real_ids = [
            163588, 39964, 163589, 163587, 12092, 163589, 1028, 85424,
            589, 1289, 162639, 45696, 4559, 92, 163588, 12092, 163589, 163585,
        ]
        grammar_ids = real_ids[3:-1]
        old_handle = "lgram_c0cefdcf40eb126c5737241f8136722dcfec9b3eed4bd5886d467a6fe5647b7f"
        old_raw = (
            ROOT / "verification/evidence/p5-guidance-v8-k3-real-f6-r2-failed-prepared.json"
        ).read_bytes()
        profile = MANIFEST.by_alias("kimi3")
        old = llguidance.LLScheme3Env(
            profile.runtime_artifact.read_bytes(), terminal_policy="canonical"
        ).create_matcher(old_raw)
        for token in grammar_ids[:8]:
            self.assertTrue(allowed(old.compute_bitmask(), token))
            self.assertTrue(old.consume_token(token))
        self.assertFalse(allowed(old.compute_bitmask(), grammar_ids[8]))
        self.assertIn("missing compiled forced suffix tokenization", old.get_error())

        tokenizer, native, mixed, _ = self._build_pair(
            "kimi3", JSON_FORMAT, False, prompt_state="open"
        )
        self.assertNotEqual(self.last_build_handle, old_handle)
        self._assert_pair_prefix(tokenizer, native, mixed, grammar_ids)

    def test_k3_json_native_mixed_markers_do_not_fast_forward(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                tokenizer, native, mixed, markers = self._assert_native_mixed_path(
                    "kimi3", JSON_FORMAT, '{"city":"Paris"}', enabled
                )
                # Reproduce the old invalid path: after only 163587, v4 sampled
                # whitespace while LLGuidance internally fast-forwarded the rest.
                _, old_native, old_mixed, _ = self._build_pair(
                    "kimi3", JSON_FORMAT, enabled
                )
                prefix = (
                    list(markers["think_end_ids"]) if enabled else []
                ) + [markers["response_open_ids"][0]]
                for token in prefix:
                    self.assertTrue(old_native.consume_token(token))
                    self.assertTrue(old_mixed.consume_token(token))
                native_mask = old_native.compute_bitmask()
                mixed_mask = old_mixed.compute_bitmask()
                self.assertFalse(allowed(native_mask, 197))
                self.assertFalse(allowed(mixed_mask, 197))
                self.assertTrue(
                    allowed(native_mask, markers["response_open_ids"][1])
                )
                self.assertEqual(tokenizer.decode([197]), "\t")


if __name__ == "__main__":
    unittest.main(verbosity=2)
