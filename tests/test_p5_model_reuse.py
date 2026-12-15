"""P5 model-level native metadata reuse tests."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.grammar_build import TrustedBuildContext
from mixed_tokenizer.llguidance_build import (
    LGRAM_FORMAT,
    LGRAM_RELAXED_FORMAT,
    _llguidance_native_metadata,
    build_llguidance_grammar,
)


def reference():
    return SimpleNamespace(
        tokenizer={
            "added_tokens": [
                {"id": 3, "content": "<special>"},
                {"id": "ignored", "content": "ignored"},
            ]
        },
        vocab={0: b"a", 1: b"b"},
        vocab_size=4,
        stop_token_ids=[2, 3],
    )


class NativeMetadataReuseTests(unittest.TestCase):
    def test_context_constructs_immutable_metadata_once(self):
        context = TrustedBuildContext.__new__(TrustedBuildContext)
        context.reference = reference()
        context._llguidance_native_metadata = None
        with patch(
            "mixed_tokenizer.llguidance_build._llguidance_native_metadata",
            wraps=_llguidance_native_metadata,
        ) as construct:
            first = context.llguidance_native_metadata()
            second = context.llguidance_native_metadata()
        self.assertIs(first, second)
        self.assertEqual(construct.call_count, 1)
        self.assertEqual(first, ((b"a", b"b", b"", b"<special>"), (3,), (2, 3)))
        for value in first:
            self.assertIsInstance(value, tuple)

    def test_non_structural_exact_and_relaxed_skip_vocab_construction(self):
        for semantics in (LGRAM_FORMAT, LGRAM_RELAXED_FORMAT):
            with self.subTest(semantics=semantics), tempfile.TemporaryDirectory() as tmp:
                raw = json.dumps(
                    {"format": semantics, "payload_sha256": "0" * 64},
                    separators=(",", ":"),
                ).encode()

                class Env:
                    def prepare_grammar(self, grammar, *, limits):
                        self.assert_grammar(grammar, limits)
                        return raw

                    def prepare_relaxed_grammar(self, grammar, *, limits):
                        self.assert_grammar(grammar, limits)
                        return raw

                    @staticmethod
                    def assert_grammar(grammar, limits):
                        if grammar != "serialized" or limits is not None:
                            raise AssertionError((grammar, limits))

                context = SimpleNamespace(
                    mixed=SimpleNamespace(),
                    reference=reference(),
                    permutation=SimpleNamespace(),
                    llguidance=lambda: Env(),
                )
                with patch.object(
                    context,
                    "llguidance_native_metadata",
                    side_effect=AssertionError("JSON build unexpectedly constructed vocab"),
                    create=True,
                ) as metadata, patch(
                    "mixed_tokenizer.llguidance_build.serialize_llguidance_grammar",
                    return_value="serialized",
                ) as serialize, patch(
                    "mixed_tokenizer.llguidance_build.direct_tail_prepare_limits",
                    return_value=(None, {}),
                ), patch(
                    "mixed_tokenizer.llguidance_build._publish_lgram"
                ):
                    result = build_llguidance_grammar(
                        Path("source"),
                        Path("artifact"),
                        Path("map"),
                        "json_schema",
                        {"type": "object"},
                        Path(tmp),
                        _context=context,
                        _semantics=semantics,
                    )
                metadata.assert_not_called()
                self.assertEqual(
                    serialize.call_args.kwargs["native_decoded_vocab"], None
                )
                self.assertEqual(
                    serialize.call_args.kwargs["native_special_token_ids"], None
                )
                self.assertEqual(
                    serialize.call_args.kwargs["native_terminal_token_ids"], None
                )
                self.assertTrue(result["handle"].startswith("lgram_"))
                self.assertEqual(
                    result["semantics"],
                    "relaxed-mixed-token-v1"
                    if semantics == LGRAM_RELAXED_FORMAT
                    else "exact-native-token-v1",
                )
                self.assertFalse(result["diagnostic_only"])
                self.assertFalse(result["experimental_unproven"])

    def test_structural_exact_and_relaxed_share_one_metadata_snapshot(self):
        context = TrustedBuildContext.__new__(TrustedBuildContext)
        context.reference = reference()
        context._llguidance_native_metadata = None
        context.mixed = SimpleNamespace()
        context.permutation = SimpleNamespace()
        prepared_calls = []

        def raw(semantics):
            return json.dumps(
                {"format": semantics, "payload_sha256": "0" * 64},
                separators=(",", ":"),
            ).encode()

        class Env:
            def prepare_grammar(self, grammar, *, limits):
                prepared_calls.append(("exact", grammar, limits))
                return raw(LGRAM_FORMAT)

            def prepare_relaxed_grammar(self, grammar, *, limits):
                prepared_calls.append(("relaxed", grammar, limits))
                return raw(LGRAM_RELAXED_FORMAT)

        context.llguidance = lambda: Env()
        with tempfile.TemporaryDirectory() as tmp, patch(
            "mixed_tokenizer.llguidance_build._llguidance_native_metadata",
            wraps=_llguidance_native_metadata,
        ) as construct, patch(
            "mixed_tokenizer.llguidance_build.serialize_llguidance_grammar",
            return_value="serialized",
        ) as serialize, patch(
            "mixed_tokenizer.llguidance_build.direct_tail_prepare_limits",
            return_value=(None, {}),
        ), patch("mixed_tokenizer.llguidance_build._publish_lgram"):
            for semantics, marker in ((LGRAM_FORMAT, "A"), (LGRAM_RELAXED_FORMAT, "B")):
                build_llguidance_grammar(
                    Path("source"),
                    Path("artifact"),
                    Path("map"),
                    "structural_tag",
                    {"triggers": [], "structures": [], "marker": marker},
                    Path(tmp),
                    _context=context,
                    _semantics=semantics,
                )
        self.assertEqual(construct.call_count, 1)
        self.assertEqual([call[0] for call in prepared_calls], ["exact", "relaxed"])
        first = serialize.call_args_list[0].kwargs
        second = serialize.call_args_list[1].kwargs
        for name in (
            "native_decoded_vocab",
            "native_special_token_ids",
            "native_terminal_token_ids",
        ):
            self.assertIs(first[name], second[name])
            self.assertIsInstance(first[name], tuple)


if __name__ == "__main__":
    unittest.main(verbosity=2)
