"""P2 real-runtime tests for the legacy mixed MiniMax-M3 reasoner."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer
from transformers import TokenizersBackend

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.legacy_bindings import (
    LegacyLiteralBinder,
    build_legacy_parser_bindings,
)
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.vllm_minimax_m3 import MixedMiniMaxM3ReasoningParser
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.reasoning.minimax_m3_reasoning_parser import MiniMaxM3ReasoningParser

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/presearch-nine-v2/minimax-m3/bundle"
MATERIALS = ROOT.parent / "model-materials"
LITERALS = {
    "think_start": "<mm:think>",
    "think_end": "</mm:think>",
}


class MixedMiniMaxM3ReasoningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p2-minimax-m3-")
        cls.addClassCleanup(cls.temporary.cleanup)
        profile = PROFILES["minimax-m3"]
        reference = load_reference(MATERIALS / profile.material_dir, profile)
        cls.runtime = MixedTokenizer.from_file(
            BUNDLE / "runtime/mixed_tokenizer.json"
        )
        cls.permutation = load_trusted_mapping(
            BUNDLE / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.native = TokenizersBackend(
            tokenizer_object=Tokenizer.from_str(
                reference.effective_tokenizer_json.decode("utf-8")
            )
        )

        def encode(text):
            return cls.native.encode(text, add_special_tokens=False)

        def decode(ids):
            return cls.native.decode(list(ids), skip_special_tokens=False)

        cls.bindings = build_legacy_parser_bindings(
            cls.runtime,
            cls.permutation,
            "minimax_m3",
            LITERALS,
            encode,
            decode,
        )
        deployment = build_tokenizer_deployment(
            BUNDLE / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "deployment",
            legacy_parser_bindings=cls.bindings,
        )
        cls.tokenizer = MixedVllmTokenizer(deployment)
        cls.binder = LegacyLiteralBinder(cls.tokenizer, "minimax_m3")

    def make_parser(self, thinking_mode=None):
        kwargs = {}
        if thinking_mode is not None:
            kwargs["chat_template_kwargs"] = {"thinking_mode": thinking_mode}
        return MixedMiniMaxM3ReasoningParser(self.tokenizer, **kwargs)

    def encode_native(self, text):
        return self.native.encode(text, add_special_tokens=False)

    def carrier(self, text):
        return bytes_to_carrier(self.permutation.apply(text.encode("utf-8")))

    def restore(self, text):
        if text is None:
            return None
        return self.permutation.restore(carrier_to_bytes(text)).decode("utf-8")

    def run_streaming(self, parser, chunks):
        previous_text = ""
        previous_ids = []
        reasoning = []
        content = []
        end_states = []
        for chunk in chunks:
            delta_ids = self.encode_native(chunk)
            delta_text = self.tokenizer.decode(
                delta_ids, skip_special_tokens=False
            )
            current_text = previous_text + delta_text
            current_ids = previous_ids + delta_ids
            delta = parser.extract_reasoning_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_ids,
                current_ids,
                delta_ids,
            )
            end_states.append(
                parser.is_reasoning_end_streaming(current_ids, delta_ids)
            )
            if delta is not None:
                if delta.reasoning is not None:
                    reasoning.append(self.restore(delta.reasoning))
                if delta.content is not None:
                    content.append(self.restore(delta.content))
            previous_text = current_text
            previous_ids = current_ids
        return "".join(reasoning) or None, "".join(content) or None, end_states

    def test_atomic_ids_and_carrier_text_encoding(self):
        parser = self.make_parser()
        self.assertIsInstance(parser, MiniMaxM3ReasoningParser)
        self.assertEqual(parser.start_token_id, 200059)
        self.assertEqual(parser.end_token_id, 200060)
        self.assertEqual(parser.start_token_id, self.binder.atomic_id("think_start"))
        self.assertEqual(parser.end_token_id, self.binder.atomic_id("think_end"))
        self.assertEqual(parser._start_token_ids, (200059,))
        self.assertEqual(parser._end_token_ids, (200060,))
        self.assertEqual(self.restore(parser.start_token), LITERALS["think_start"])
        self.assertEqual(self.restore(parser.end_token), LITERALS["think_end"])

        ordinary = self.carrier("ordinary fallback")
        encoded = parser._encode_text(ordinary)
        self.assertEqual(encoded, list(self.binder.encode_carrier(ordinary)))
        self.assertEqual(
            self.tokenizer.decode(encoded, skip_special_tokens=False), ordinary
        )

    def test_same_delta_emits_reasoning_and_content_with_content_ids(self):
        parser = self.make_parser()
        ids = self.encode_native("<mm:think>plan</mm:think>answer")
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        delta = parser.extract_reasoning_streaming(
            "", text, text, [], ids, ids
        )
        self.assertIsNotNone(delta)
        self.assertEqual(self.restore(delta.reasoning), "plan")
        self.assertEqual(self.restore(delta.content), "answer")
        self.assertTrue(parser.is_reasoning_end_streaming(ids, ids))
        self.assertEqual(parser.extract_content_ids(ids), self.encode_native("answer"))

    def test_split_marker_text_and_tokens_preserve_split_delta_logic(self):
        parser = self.make_parser()
        result = self.run_streaming(
            parser,
            ["<mm:", "think>reason", "</mm:", "think>answer"],
        )
        self.assertEqual(result, ("reason", "answer", [False, False, False, True]))

    def test_enabled_disabled_adaptive_and_no_open_behavior(self):
        enabled = self.run_streaming(
            self.make_parser("enabled"), ["plan</mm:think>answer"]
        )
        self.assertEqual(enabled, ("plan", "answer", [True]))
        self.assertEqual(
            self.run_streaming(self.make_parser("enabled"), ["still thinking"]),
            ("still thinking", None, [False]),
        )
        for mode in ("disabled", "adaptive"):
            with self.subTest(mode=mode, shape="no-open"):
                self.assertEqual(
                    self.run_streaming(self.make_parser(mode), ["plain answer"]),
                    (None, "plain answer", [True]),
                )
        adaptive = self.run_streaming(
            self.make_parser("adaptive"),
            ["<mm:think>plan</mm:think>answer"],
        )
        self.assertEqual(adaptive, ("plan", "answer", [True]))
        leading_close = self.run_streaming(
            self.make_parser("adaptive"), ["</mm:think>answer"]
        )
        self.assertEqual(leading_close, (None, "answer", [True]))

    def test_repeated_and_stale_markers_use_the_newest_open_block(self):
        parser = self.make_parser()
        reopened = self.encode_native(
            "<mm:think>old</mm:think>done<mm:think>new"
        )
        delta_ids = self.encode_native("new")
        self.assertFalse(parser.is_reasoning_end(reopened))
        self.assertFalse(parser.is_reasoning_end_streaming(reopened, delta_ids))
        self.assertEqual(parser.extract_content_ids(reopened), [])

        closed = reopened + self.encode_native("</mm:think>fresh")
        delta_ids = self.encode_native("</mm:think>fresh")
        self.assertTrue(parser.is_reasoning_end_streaming(closed, delta_ids))
        self.assertEqual(parser.extract_content_ids(closed), self.encode_native("fresh"))

    def test_direct_structured_gate_needs_no_preceding_extraction(self):
        enabled = self.make_parser("enabled")
        ids = self.encode_native("plan</mm:think>answer")
        delta_ids = self.encode_native("</mm:think>answer")
        self.assertTrue(enabled.is_reasoning_end_streaming(ids, delta_ids))
        self.assertEqual(
            enabled.extract_content_ids(ids), self.encode_native("answer")
        )

        open_parser = self.make_parser("enabled")
        open_ids = self.encode_native("plan")
        self.assertFalse(
            open_parser.is_reasoning_end_streaming(open_ids, open_ids)
        )
        self.assertEqual(open_parser.extract_content_ids(open_ids), [])

        plain = self.make_parser("adaptive")
        plain_ids = self.encode_native("answer")
        self.assertTrue(plain.is_reasoning_end_streaming(plain_ids, plain_ids))
        self.assertEqual(plain.extract_content_ids(plain_ids), plain_ids)

    def test_carrier_tampering_is_rejected(self):
        malformed = copy.deepcopy(self.bindings)
        malformed["configs"]["minimax_m3"]["carriers"]["think_start"] += "x"
        with self.assertRaisesRegex(ValueError, "carrier/ID mismatch"):
            MixedMiniMaxM3ReasoningParser(
                SimpleNamespace(
                    mixed=self.runtime,
                    legacy_parser_bindings=malformed,
                )
            )

    def test_native_request_skip_settings_are_unchanged(self):
        request = SimpleNamespace(
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
        )
        adjusted = self.make_parser().adjust_request(request)
        self.assertIs(adjusted, request)
        self.assertTrue(request.skip_special_tokens)
        self.assertTrue(request.spaces_between_special_tokens)

    def test_missing_and_bad_bindings_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "requires legacy"):
            MixedMiniMaxM3ReasoningParser(SimpleNamespace())
        with self.assertRaisesRegex(ValueError, "requires legacy"):
            MixedMiniMaxM3ReasoningParser(
                SimpleNamespace(
                    mixed=self.runtime,
                    legacy_parser_bindings={"configs": {}},
                )
            )

        missing_role = copy.deepcopy(self.bindings)
        missing_role["configs"]["minimax_m3"]["roles"].pop("think_end")
        with self.assertRaisesRegex(ValueError, "role set mismatch"):
            MixedMiniMaxM3ReasoningParser(
                SimpleNamespace(
                    mixed=self.runtime,
                    legacy_parser_bindings=missing_role,
                )
            )

        non_atomic = copy.deepcopy(self.bindings)
        non_atomic["configs"]["minimax_m3"]["roles"]["think_start"] = [
            200059,
            200059,
        ]
        non_atomic["configs"]["minimax_m3"]["carriers"]["think_start"] = (
            bytes_to_carrier(self.runtime.token_bytes(200059)) * 2
        )
        with self.assertRaisesRegex(ValueError, "not an atomic token"):
            MixedMiniMaxM3ReasoningParser(
                SimpleNamespace(
                    mixed=self.runtime,
                    legacy_parser_bindings=non_atomic,
                )
            )


if __name__ == "__main__":
    unittest.main()
