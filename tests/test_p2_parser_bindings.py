"""P2 real pinned-profile parser terminal binding and native/mixed parity."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer
from transformers import TokenizersBackend

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import parse_json
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.parser_bindings import (
    build_parser_terminal_bindings,
    native_parser_engine_config,
    validate_parser_terminal_bindings,
)
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_reasoning import (
    MixedDeepSeekV4ReasoningAdapter,
    MixedDeepSeekV41ReasoningAdapter,
    MixedGlm47MoeReasoningAdapter,
    MixedKimiK2ReasoningAdapter,
    MixedQwen3ReasoningAdapter,
)
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
from vllm.parser.engine.registered_adapters import (
    DeepSeekV4ParserReasoningAdapter,
    DeepSeekV41ParserReasoningAdapter,
    Glm47MoeParserReasoningAdapter,
    KimiK2ParserReasoningAdapter,
    Qwen3ParserReasoningAdapter,
)
from vllm.v1.structured_output import StructuredOutputManager

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/presearch-nine-v2"
MATERIALS = ROOT.parent / "model-materials"
CASES = {
    "qwen36-27b": (
        "qwen3",
        Qwen3ParserReasoningAdapter,
        MixedQwen3ReasoningAdapter,
    ),
    "qwen38-27b-current": (
        "qwen3",
        Qwen3ParserReasoningAdapter,
        MixedQwen3ReasoningAdapter,
    ),
    "glm52": (
        "glm47_moe",
        Glm47MoeParserReasoningAdapter,
        MixedGlm47MoeReasoningAdapter,
    ),
    "glm53": (
        "glm47_moe",
        Glm47MoeParserReasoningAdapter,
        MixedGlm47MoeReasoningAdapter,
    ),
    "deepseek-v4-flash": (
        "deepseek_v4",
        DeepSeekV4ParserReasoningAdapter,
        MixedDeepSeekV4ReasoningAdapter,
    ),
    "deepseek-v41-flash": (
        "deepseek_v41",
        DeepSeekV41ParserReasoningAdapter,
        MixedDeepSeekV41ReasoningAdapter,
    ),
    "kimi-k26": (
        "kimi_k2",
        KimiK2ParserReasoningAdapter,
        MixedKimiK2ReasoningAdapter,
    ),
}
KWARGS = {"chat_template_kwargs": {"thinking": True, "enable_thinking": True}}


class NativeTiktokenTokenizer:
    def __init__(self, reference):
        from mixed_tokenizer.tiktoken_native import native_tiktoken_encoding

        self.encoding = native_tiktoken_encoding(reference)
        self._vocab = dict(parse_json(reference.effective_tokenizer_json)["special_tokens"])

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text, **kwargs):
        return self.encoding.encode(text, allowed_special="all")

    def decode(self, ids, skip_special_tokens=False):
        return self.encoding.decode(list(ids))

    @property
    def all_special_tokens(self):
        return list(self._vocab)

    @property
    def all_special_ids(self):
        return list(self._vocab.values())


class GrammarProbe:
    def __init__(self):
        self.accepted = []

    def accept_tokens(self, request_id, token_ids):
        self.accepted.append((request_id, list(token_ids)))
        return True


class RealParserBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="p2-parser-bindings-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.fixtures = {}
        for profile_name, (parser_name, native_cls, mixed_cls) in CASES.items():
            profile = PROFILES[profile_name]
            root = BASE / profile_name
            artifact = root / "bundle/runtime/mixed_tokenizer.json"
            reference = load_reference(MATERIALS / profile.material_dir, profile)
            source_tokenizer_config = json.loads(
                (MATERIALS / profile.material_dir / "tokenizer_config.json").read_text()
            )
            chat_template = source_tokenizer_config.get("chat_template")
            template_file = MATERIALS / profile.material_dir / "chat_template.jinja"
            if template_file.is_file():
                chat_template = template_file.read_text()
            if not isinstance(chat_template, str):
                chat_template = None
            runtime = MixedTokenizer.from_file(artifact)
            permutation = load_trusted_mapping(
                root / "bundle/trusted/byte_permutation.json",
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
            bindings = build_parser_terminal_bindings(
                reference, runtime, permutation, parser_name, chat_template=chat_template
            )
            deployment = build_tokenizer_deployment(
                artifact,
                Path(cls.temporary.name) / profile_name,
                parser_terminal_bindings=bindings,
            )
            if reference.native_tiktoken_model is not None:
                native_tokenizer = NativeTiktokenTokenizer(reference)
            else:
                native_tokenizer = TokenizersBackend(
                    tokenizer_object=Tokenizer.from_str(
                        reference.effective_tokenizer_json.decode("utf-8")
                    ),
                    chat_template=chat_template,
                )
            cls.fixtures[profile_name] = {
                "parser_name": parser_name,
                "native_cls": native_cls,
                "mixed_cls": mixed_cls,
                "reference": reference,
                "runtime": runtime,
                "permutation": permutation,
                "bindings": bindings,
                "deployment": deployment,
                "native_tokenizer": native_tokenizer,
                "mixed_tokenizer": MixedVllmTokenizer(deployment),
            }

    def test_every_reasoning_exit_alias_has_native_mixed_id_parity(self):
        for profile_name, fixture in self.fixtures.items():
            parser_name = fixture["parser_name"]
            native_config = native_parser_engine_config(parser_name)
            binding = fixture["bindings"]["configs"][parser_name]
            singleton = binding["token_id_terminals"]["THINK_START"]
            for role, sequence_aliases in binding[
                "token_id_terminal_sequences"
            ].items():
                native_value = native_config.terminals[role]
                native_literals = (
                    (native_value,) if isinstance(native_value, str) else native_value
                )
                self.assertEqual(len(native_literals), len(sequence_aliases))
                for alias_index, sequence in enumerate(sequence_aliases):
                    with self.subTest(
                        profile=profile_name, role=role, alias=alias_index
                    ):
                        native = fixture["native_cls"](
                            fixture["native_tokenizer"], **KWARGS
                        )
                        mixed = fixture["mixed_cls"](
                            fixture["mixed_tokenizer"], **KWARGS
                        )
                        marker = list(sequence)
                        self.assertEqual(
                            native.find_reasoning_end(marker),
                            mixed.find_reasoning_end(marker),
                        )
                        self.assertTrue(mixed.is_reasoning_end([singleton, 7, *marker]))
                        self.assertEqual(
                            native.extract_content_ids([singleton, 7, *marker, 99]),
                            mixed.extract_content_ids([singleton, 7, *marker, 99]),
                        )
                        if len(marker) > 1:
                            for split in range(1, len(marker)):
                                self.assertFalse(
                                    mixed.is_reasoning_end(
                                        [singleton, 7, *marker[:split]]
                                    )
                                )

    def test_streaming_reasoning_exit_restores_to_native_text(self):
        for profile_name, fixture in self.fixtures.items():
            parser_name = fixture["parser_name"]
            binding = fixture["bindings"]["configs"][parser_name]
            for role, sequence_aliases in binding[
                "token_id_terminal_sequences"
            ].items():
                sequence = sequence_aliases[0]
                prefix = "analysis"
                prefix_ids = fixture["native_tokenizer"].encode(
                    prefix, add_special_tokens=False
                )
                ids = [*prefix_ids, *sequence]
                native_text = fixture["native_tokenizer"].decode(
                    ids, skip_special_tokens=False
                )
                carrier = fixture["mixed_tokenizer"].decode(
                    ids, skip_special_tokens=False
                )
                native = fixture["native_cls"](
                    fixture["native_tokenizer"], **KWARGS
                )
                mixed = fixture["mixed_cls"](fixture["mixed_tokenizer"], **KWARGS)
                native_delta = native.extract_reasoning_streaming(
                    "", native_text, native_text, [], ids, ids
                )
                mixed_delta = mixed.extract_reasoning_streaming(
                    "", carrier, carrier, [], ids, ids
                )
                for field in ("reasoning", "content"):
                    native_value = getattr(native_delta, field, None)
                    mixed_value = getattr(mixed_delta, field, None)
                    if mixed_value is not None:
                        mixed_value = fixture["permutation"].restore(
                            carrier_to_bytes(mixed_value)
                        ).decode("utf-8")
                    self.assertEqual(
                        native_value,
                        mixed_value,
                        (profile_name, role, field),
                    )

    def test_deployment_contains_no_plaintext_terminals_or_permutation(self):
        for profile_name, fixture in self.fixtures.items():
            raw = (fixture["deployment"] / "tokenizer_config.json").read_text()
            config = native_parser_engine_config(fixture["parser_name"])
            for literal in config.terminal_literals | config.turn_boundary_tokens:
                self.assertNotIn(literal, raw, (profile_name, literal))
            self.assertNotIn("byte_permutation", raw)
            self.assertNotIn("inverse", raw)
            loaded = json.loads(raw)["parser_terminal_bindings"]
            self.assertEqual(loaded, fixture["bindings"])

    def test_mixed_structured_gate_covers_every_alias_and_enable_switch(self):
        for profile_name, fixture in self.fixtures.items():
            binding = fixture["bindings"]["configs"][fixture["parser_name"]]
            for role, aliases in binding["token_id_terminal_sequences"].items():
                for sequence in aliases:
                    for backend in ("xgrammar", "guidance"):
                        with self.subTest(
                            profile=profile_name, role=role, backend=backend
                        ):
                            manager = StructuredOutputManager.__new__(
                                StructuredOutputManager
                            )
                            manager.tokenizer = fixture["mixed_tokenizer"]
                            manager.reasoner_cls = fixture["mixed_cls"]
                            manager.enable_in_reasoning = False
                            manager._mixed_backend = backend
                            structured = SimpleNamespace(
                                reasoner=None,
                                reasoning_parser_kwargs=KWARGS,
                                reasoning_ended=None,
                                grammar=GrammarProbe(),
                            )
                            start = binding["token_id_terminals"]["THINK_START"]
                            request = SimpleNamespace(
                                request_id="p2-gate",
                                prompt_token_ids=[start],
                                all_token_ids=[start],
                                structured_output_request=structured,
                                use_structured_output=True,
                            )
                            bounds = manager._get_constraint_bounds(
                                request, [*sequence, 99]
                            )
                            self.assertEqual(bounds.constraint_start, len(sequence))
                            self.assertEqual(
                                bounds.grammar_start,
                                0 if role != "THINK_END" else len(sequence),
                            )
                            self.assertFalse(structured.reasoning_ended)
                            manager.enable_in_reasoning = True
                            enabled = StructuredOutputManager.__new__(
                                StructuredOutputManager
                            )
                            enabled.enable_in_reasoning = True
                            enabled_bounds = enabled._get_constraint_bounds(
                                request, [*sequence, 99]
                            )
                            self.assertEqual(
                                (enabled_bounds.grammar_start, enabled_bounds.constraint_start),
                                (0, 0),
                            )

    def test_thinking_disabled_matches_native_including_glm53(self):
        disabled = {"chat_template_kwargs": {"thinking": False, "enable_thinking": False}}
        for profile_name, fixture in self.fixtures.items():
            with self.subTest(profile=profile_name):
                native = fixture["native_cls"](fixture["native_tokenizer"], **disabled)
                mixed = fixture["mixed_cls"](fixture["mixed_tokenizer"], **disabled)
                native_engine = native._parser_engine
                mixed_engine = mixed._parser_engine
                self.assertEqual(
                    native_engine.parser_engine_config.wait_for_reasoning,
                    mixed_engine.parser_engine_config.wait_for_reasoning,
                )
                self.assertEqual(
                    native_engine.parser_engine_config.initial_state,
                    mixed_engine.parser_engine_config.initial_state,
                )
                if profile_name == "glm53":
                    self.assertTrue(native_engine.thinking_enabled)
                    self.assertTrue(mixed_engine.thinking_enabled)
                    self.assertTrue(
                        fixture["bindings"]["configs"]["glm47_moe"]["always_thinks"]
                    )
                sequence = fixture["bindings"]["configs"][fixture["parser_name"]][
                    "token_id_terminal_sequences"
                ]["THINK_END"][0]
                ids = [
                    *fixture["native_tokenizer"].encode(
                        "reason", add_special_tokens=False
                    ),
                    *sequence,
                    *fixture["native_tokenizer"].encode(
                        "body", add_special_tokens=False
                    ),
                ]
                native_text = fixture["native_tokenizer"].decode(
                    ids, skip_special_tokens=False
                )
                carrier = fixture["mixed_tokenizer"].decode(
                    ids, skip_special_tokens=False
                )
                native_result = native.extract_reasoning(native_text, None)
                mixed_result = mixed.extract_reasoning(carrier, None)
                restored = tuple(
                    None
                    if value is None
                    else fixture["permutation"].restore(carrier_to_bytes(value)).decode(
                        "utf-8"
                    )
                    for value in mixed_result
                )
                self.assertEqual(native_result, restored)

    def test_sequence_tampering_and_bad_aliases_are_rejected(self):
        fixture = self.fixtures["deepseek-v4-flash"]
        runtime = fixture["runtime"]
        value = copy.deepcopy(fixture["bindings"])
        config = value["configs"]["deepseek_v4"]
        original = config["token_id_terminal_sequences"]["TOOL_START"][0]
        self.assertGreater(len(original), 1)
        replacement = 0 if original[0] != 0 else 1
        config["token_id_terminal_sequences"]["TOOL_START"][0][0] = replacement
        with self.assertRaisesRegex(ValueError, "sequence/carrier mismatch"):
            validate_parser_terminal_bindings(runtime, value)

        value = copy.deepcopy(fixture["bindings"])
        config = value["configs"]["deepseek_v4"]
        config["token_id_terminal_sequences"]["TOOL_START"].pop()
        with self.assertRaisesRegex(ValueError, "alias count mismatch"):
            validate_parser_terminal_bindings(runtime, value)


if __name__ == "__main__":
    unittest.main()
