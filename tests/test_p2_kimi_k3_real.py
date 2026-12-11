"""Pinned full-vocabulary Kimi-K3 legacy native/mixed parity."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.legacy_bindings import build_legacy_parser_bindings
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.tiktoken_native import native_tiktoken_encoding
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_kimi_k3 import MixedKimiK3ReasoningParser
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from vllm.v1.structured_output import StructuredOutputManager

ROOT = Path(__file__).resolve().parents[1]
LITERALS = {
    "think_open": "<|open|>think<|sep|>",
    "think_close": "<|close|>think<|sep|>",
    "response_open": "<|open|>response<|sep|>",
    "response_close": "<|close|>response<|sep|>",
    "message_close": "<|close|>message<|sep|>",
}


class NativeKimiTiktoken:
    def __init__(self, reference):
        self.encoding = native_tiktoken_encoding(reference)

    def encode(self, text, **kwargs):
        return self.encoding.encode(text, allowed_special="all")

    def decode(self, ids, skip_special_tokens=False):
        return self.encoding.decode(list(ids))


class RealKimiK3BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p2-real-kimi-k3-")
        cls.addClassCleanup(cls.temporary.cleanup)
        profile = PROFILES["kimi-k3"]
        bundle = ROOT / "artifacts/presearch-nine-v2/kimi-k3/bundle"
        reference = load_reference(
            ROOT.parent / "model-materials" / profile.material_dir, profile
        )
        cls.runtime = MixedTokenizer.from_file(bundle / "runtime/mixed_tokenizer.json")
        cls.permutation = load_trusted_mapping(
            bundle / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.native_tokenizer = NativeKimiTiktoken(reference)
        cls.bindings = build_legacy_parser_bindings(
            cls.runtime,
            cls.permutation,
            "kimi_k3",
            LITERALS,
            cls.native_tokenizer.encode,
            cls.native_tokenizer.decode,
        )
        cls.deployment = build_tokenizer_deployment(
            bundle / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "deployment",
            legacy_parser_bindings=cls.bindings,
        )
        cls.mixed_tokenizer = MixedVllmTokenizer(cls.deployment)
        cls.ids = {
            role: tuple(value)
            for role, value in cls.bindings["configs"]["kimi_k3"]["roles"].items()
        }
        cls.transcript = (
            LITERALS["think_open"]
            + "plan"
            + LITERALS["think_close"]
            + LITERALS["response_open"]
            + "answer"
            + LITERALS["response_close"]
            + LITERALS["message_close"]
        )
        cls.transcript_ids = cls.native_tokenizer.encode(cls.transcript)
        assert cls.native_tokenizer.decode(cls.transcript_ids) == cls.transcript

    def restore(self, value):
        if value is None:
            return None
        return self.permutation.restore(carrier_to_bytes(value)).decode("utf-8")

    def test_exact_native_sequences_and_nonstream_parity(self):
        native = KimiK3ReasoningParser(self.native_tokenizer)
        mixed = MixedKimiK3ReasoningParser(self.mixed_tokenizer)
        for role, ids in self.ids.items():
            with self.subTest(role=role):
                self.assertEqual(len(ids), 3)
                self.assertEqual(
                    self.native_tokenizer.decode(list(ids)), LITERALS[role]
                )
                self.assertEqual(self.restore(mixed._marker_literal(role)), LITERALS[role])
        native_text = self.native_tokenizer.decode(self.transcript_ids)
        carrier = self.mixed_tokenizer.decode(
            self.transcript_ids, skip_special_tokens=False
        )
        native_result = native.extract_reasoning(native_text, None)
        mixed_result = mixed.extract_reasoning(carrier, None)
        self.assertEqual(
            native_result, tuple(self.restore(value) for value in mixed_result)
        )
        self.assertEqual(native_result, ("plan", "answer"))
        expected_reasoning_tokens = len(self.native_tokenizer.encode("plan"))
        self.assertEqual(
            native.count_reasoning_tokens(self.transcript_ids),
            expected_reasoning_tokens,
        )
        self.assertEqual(
            mixed.count_reasoning_tokens(self.transcript_ids),
            expected_reasoning_tokens,
        )

    def test_every_single_token_delta_matches_native(self):
        native = KimiK3ReasoningParser(self.native_tokenizer)
        mixed = MixedKimiK3ReasoningParser(self.mixed_tokenizer)
        native_previous = mixed_previous = ""
        previous_ids = []
        native_parts = []
        mixed_parts = []
        for token_id in self.transcript_ids:
            delta_ids = [token_id]
            current_ids = [*previous_ids, token_id]
            native_current = self.native_tokenizer.decode(current_ids)
            mixed_current = self.mixed_tokenizer.decode(
                current_ids, skip_special_tokens=False
            )
            native_delta = native.extract_reasoning_streaming(
                native_previous,
                native_current,
                native_current[len(native_previous) :],
                previous_ids,
                current_ids,
                delta_ids,
            )
            mixed_delta = mixed.extract_reasoning_streaming(
                mixed_previous,
                mixed_current,
                mixed_current[len(mixed_previous) :],
                previous_ids,
                current_ids,
                delta_ids,
            )
            for field in ("reasoning", "content"):
                native_value = getattr(native_delta, field, None)
                mixed_value = self.restore(getattr(mixed_delta, field, None))
                self.assertEqual(native_value, mixed_value, field)
                if native_value:
                    native_parts.append((field, native_value))
                if mixed_value:
                    mixed_parts.append((field, mixed_value))
            native_previous = native_current
            mixed_previous = mixed_current
            previous_ids = current_ids
        self.assertEqual(native_parts, mixed_parts)
        self.assertEqual("".join(v for k, v in native_parts if k == "reasoning"), "plan")

    def test_three_id_close_structured_gate(self):
        close = self.ids["think_close"]
        for split in (1, 2):
            with self.subTest(split=split):
                manager = StructuredOutputManager.__new__(StructuredOutputManager)
                manager.tokenizer = self.mixed_tokenizer
                manager.reasoner_cls = MixedKimiK3ReasoningParser
                manager.enable_in_reasoning = False
                manager._mixed_backend = "guidance"
                structured = SimpleNamespace(
                    reasoner=None,
                    reasoning_parser_kwargs={},
                    reasoning_ended=None,
                    grammar=None,
                )
                history = [*self.ids["think_open"], *close[:split]]
                new_ids = [*close[split:], *self.native_tokenizer.encode("body")]
                request = SimpleNamespace(
                    request_id="real-kimi-k3",
                    prompt_token_ids=list(self.ids["think_open"]),
                    all_token_ids=list(history),
                    structured_output_request=structured,
                    use_structured_output=True,
                )
                bounds = manager._get_constraint_bounds(request, new_ids)
                self.assertEqual(
                    (bounds.grammar_start, bounds.constraint_start),
                    (len(close[split:]), len(close[split:])),
                )

    def test_deployment_has_no_plaintext_or_mapping(self):
        raw = (self.deployment / "tokenizer_config.json").read_text()
        for literal in LITERALS.values():
            self.assertNotIn(literal, raw)
        self.assertNotIn("byte_permutation", raw)
        self.assertNotIn("inverse", raw)
        loaded = json.loads(raw)["legacy_parser_bindings"]
        self.assertEqual(loaded, self.bindings)


if __name__ == "__main__":
    unittest.main()
