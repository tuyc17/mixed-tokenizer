"""Full native-tokenizer comparisons for the trusted T02 frontend.

The reference calls native Tokenizer.encode on the original complete text;
the candidate sends mixed *segments* to the service's real envelope decoder
and BPE runtime.  No model weights or vLLM inference are involved here.
"""

from __future__ import annotations

import copy
import os
import random
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import tokenizers
from tokenizers import Tokenizer

from mixed_tokenizer.build import construct_payload
from mixed_tokenizer.codec import decode_bytes, digest_json
from mixed_tokenizer.frontend import (
    INPUT_PREFIX,
    TrustedFrontend,
    TrustedOutputDecoder,
    _literal_added_pattern,
    serialize_envelope,
)
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import (
    bytes_to_carrier,
    carrier_to_bytes,
    encode_envelope,
)

try:
    from .fixtures import permutations
except ImportError:
    from fixtures import permutations

METRICS: dict = {}


class FrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if tokenizers.__version__ != "0.23.2":
            raise RuntimeError("full frontend oracle requires tokenizers==0.23.2")
        configured = os.environ.get("MIXED_TOKENIZER_SOURCE_DIR")
        if not configured:
            raise RuntimeError("set MIXED_TOKENIZER_SOURCE_DIR to the pinned assets")
        cls.source_dir = Path(configured)
        cls.reference = load_reference(cls.source_dir)
        cls.native = Tokenizer.from_file(str(cls.source_dir / "tokenizer.json"))
        cls.profiles = permutations()
        cls.permutation = cls.profiles["P4"]
        cls.frontend, cls.runtime = cls.make_pair(cls.permutation)

    @classmethod
    def make_pair(
        cls, permutation: BytePermutation
    ) -> tuple[TrustedFrontend, MixedTokenizer]:
        payload = construct_payload(cls.source_dir, permutation, str(uuid4()))
        runtime = MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})
        frontend = TrustedFrontend(
            cls.source_dir,
            permutation,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        return frontend, runtime

    @staticmethod
    def corpus(entries: list[dict]) -> list[str]:
        cases = [
            "",
            "Hello world",
            " a  b\t\r\n\r\r\n",
            "a" * 257,
            " " * 129,
            "Café Cafe\u0301",
            "\u212b Å A\u030a",
            "가 가",
            "中文测试",
            "مرحبا بالعالم שלום",
            "👩🏽‍💻 🇨🇳 😀 ❤️",
            "'s 'T 'RE I'm we'll they've",
            "123٤٥٦０１²Ⅲ",
            "a\x00b\x01\x7f",
            "\u00a0\u2000\u200b\u2028\u2029",
            "e\u0301<|im_start|>e\u0301",
            "e<|im_start|>\u0301",
            '<think>秘密</think><tool_call>{"name":"edit"}</tool_call>',
            "<|im_start|><|im_end|><|endoftext|>",
            "<thi<think>nk></think>",
            "x<tool_call>y</tool_call>z",
            "<|not_registered|>",
        ]
        for entry in entries:
            marker = entry["content"]
            cases.extend([marker, "left" + marker + "right", " \t" + marker + "\n  "])
        rng = random.Random(0x54463032)
        atoms = [
            "a",
            "b",
            "中",
            "é",
            "e\u0301",
            "😀",
            "\r\n",
            " ",
            "\t",
            "'s",
            "9",
            "\0",
        ]
        atoms += [entry["content"] for entry in entries]
        for _ in range(100):
            cases.append(
                "".join(rng.choice(atoms) for _ in range(rng.randrange(1, 31)))
            )
        return cases

    def test_complete_text_pipeline_matches_native_under_11_profiles(self) -> None:
        cases = self.corpus(self.reference.tokenizer["added_tokens"])
        expected = [
            self.native.encode(text, add_special_tokens=False).ids for text in cases
        ]
        checks = ordinary = added = 0
        for name, permutation in self.profiles.items():
            frontend, runtime = self.make_pair(permutation)
            for index, (text, ids) in enumerate(zip(cases, expected, strict=True)):
                with self.subTest(profile=name, fixture=index):
                    request = frontend.prepare_text(text)
                    serialized = serialize_envelope(request)
                    self.assertTrue(serialized.startswith(INPUT_PREFIX))
                    self.assertTrue(serialized.isascii())
                    self.assertEqual(encode_envelope(serialized, runtime), ids)
                    for segment in request["segments"]:
                        if segment["kind"] == "ordinary":
                            self.assertEqual(set(segment), {"kind", "bytes_b64"})
                            self.assertTrue(decode_bytes(segment["bytes_b64"]))
                            ordinary += 1
                        else:
                            self.assertEqual(set(segment), {"kind", "id"})
                            self.assertIn(segment["id"], runtime.added_ids)
                            added += 1
                    checks += 1
        METRICS.update(
            full_text_native_comparisons=checks,
            text_fixtures=len(cases),
            profiles=list(self.profiles),
            ordinary_segments_sent=ordinary,
            added_events_sent=added,
        )

    def test_frontend_calls_no_native_BPE_or_full_encode(self) -> None:
        text = "Cafe\u0301 中文 <think>hello</think> 123"
        with (
            patch.object(
                Tokenizer,
                "encode",
                side_effect=AssertionError("edge full encode forbidden"),
            ),
            patch.object(
                Tokenizer,
                "encode_batch",
                side_effect=AssertionError("edge batch encode forbidden"),
            ),
            patch.object(
                tokenizers.models.BPE,
                "tokenize",
                side_effect=AssertionError("edge BPE forbidden"),
            ),
        ):
            request = self.frontend.prepare_text(text)
        ordinary_count = sum(
            segment["kind"] == "ordinary" for segment in request["segments"]
        )
        with patch.object(
            self.runtime, "encode_segment", wraps=self.runtime.encode_segment
        ) as service_bpe:
            ids = encode_envelope(serialize_envelope(request), self.runtime)
        self.assertGreater(ordinary_count, 0)
        self.assertEqual(service_bpe.call_count, ordinary_count)
        self.assertEqual(ids, self.native.encode(text, add_special_tokens=False).ids)

    def test_NFC_and_canonical_boundaries_are_preserved(self) -> None:
        request = self.frontend.prepare_text("e\u0301 123中文\n")
        actual = [
            self.permutation.restore(decode_bytes(segment["bytes_b64"]))
            for segment in request["segments"]
        ]
        normalized = self.native.normalizer.normalize_str("e\u0301 123中文\n")
        expected_carriers = self.native.pre_tokenizer.pre_tokenize_str(normalized)
        # Independent ByteLevel alphabet inversion for this observer, not the
        # frontend helper used to build the actual envelope.
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        missing = [value for value in range(256) if value not in visible]
        reverse = {chr(value): value for value in visible}
        reverse.update({chr(256 + index): value for index, value in enumerate(missing)})
        expected = [
            bytes(reverse[char] for char in spelling)
            for spelling, _ in expected_carriers
        ]
        self.assertEqual(actual, expected)
        self.assertEqual(b"".join(actual), normalized.encode())
        self.assertNotEqual(b"".join(actual), "e\u0301 123中文\n".encode())
        # An added event separates NFC spans; the combining mark cannot be
        # composed across a marker which the original pipeline already removed.
        request = self.frontend.prepare_text("e<|im_start|>\u0301")
        self.assertEqual(
            [segment["kind"] for segment in request["segments"]],
            ["ordinary", "added", "ordinary"],
        )
        self.assertEqual(
            self.permutation.restore(decode_bytes(request["segments"][0]["bytes_b64"])),
            b"e",
        )
        self.assertEqual(
            self.permutation.restore(decode_bytes(request["segments"][2]["bytes_b64"])),
            "\u0301".encode(),
        )

    def test_all_33_added_events_include_non_special_and_keep_whitespace(self) -> None:
        entries = self.reference.tokenizer["added_tokens"]
        self.assertEqual(sum(entry["special"] is False for entry in entries), 12)
        for entry in entries:
            request = self.frontend.prepare_text(" \t" + entry["content"] + "\n ")
            added = [
                segment for segment in request["segments"] if segment["kind"] == "added"
            ]
            self.assertEqual(added, [{"kind": "added", "id": entry["id"]}])
            raw = b"".join(
                self.permutation.restore(decode_bytes(segment["bytes_b64"]))
                for segment in request["segments"]
                if segment["kind"] == "ordinary"
            )
            self.assertEqual(raw, b" \t\n ")

    def test_literal_leftmost_longest_and_unsupported_flags_rejected(self) -> None:
        flags = {
            "normalized": False,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "special": False,
        }
        entries = [
            dict(content=content, id=index, **flags)
            for index, content in enumerate(["<x>", "<x>long", "long"])
        ]
        pattern, ids = _literal_added_pattern(entries)
        self.assertEqual(
            [ids[match.group()] for match in pattern.finditer("a<x>longlong<x>")],
            [1, 2, 0],
        )
        for flag in ("normalized", "single_word", "lstrip", "rstrip"):
            changed = copy.deepcopy(entries)
            changed[0][flag] = True
            with (
                self.subTest(flag=flag),
                self.assertRaisesRegex(ValueError, "matching flags"),
            ):
                _literal_added_pattern(changed)
        with self.assertRaises(ValueError):
            _literal_added_pattern(entries + [entries[0]])

    def test_input_types_binding_and_envelope_rejections(self) -> None:
        for value in (None, b"text", ["text"], {"text": "x"}):
            with self.assertRaises(TypeError):
                self.frontend.prepare_text(value)
        with self.assertRaisesRegex(ValueError, "Unicode scalars"):
            self.frontend.prepare_text("\ud800")
        kwargs = {
            "profile_id": self.runtime.profile_id,
            "artifact_digest": self.runtime.artifact_digest,
            "permutation_commitment": self.runtime.permutation_commitment,
        }
        with self.assertRaisesRegex(ValueError, "binding"):
            TrustedFrontend(self.source_dir, self.profiles["P0"], **kwargs)
        request = self.frontend.prepare_text("text")
        bad = copy.deepcopy(request)
        bad["segments"][0] = {"kind": "ordinary", "id": 64}
        with self.assertRaises(ValueError):
            serialize_envelope(bad)
        for segment in (
            {"kind": "ordinary", "bytes_b64": ""},
            {"kind": "ordinary", "bytes_b64": "AA==\n"},
            {"kind": "added", "id": True},
            {"kind": "unknown"},
        ):
            bad = copy.deepcopy(request)
            bad["segments"] = [segment]
            with self.subTest(segment=segment), self.assertRaises(ValueError):
                serialize_envelope(bad)

    def test_chat_template_and_complete_IDs_match_independent_transformers_oracle(
        self,
    ) -> None:
        import jinja2
        import transformers

        self.assertEqual(transformers.__version__, "5.19.0")
        self.assertEqual(jinja2.__version__, "3.1.6")
        # AutoTokenizer independently loads the pinned original Qwen tokenizer;
        # the candidate uses a verified in-memory template with tokenize=False.
        original = transformers.AutoTokenizer.from_pretrained(
            self.source_dir, local_files_only=True
        )
        histories = [
            [{"role": "user", "content": "你好 e\u0301 😀"}],
            [
                {"role": "system", "content": "请简洁回答。"},
                {"role": "user", "content": "编辑文件"},
                {"role": "assistant", "content": "已打开文件。"},
                {"role": "user", "content": "替换 Café 为 Cafe\u0301"},
            ],
            [
                {"role": "system", "content": "  "},
                {"role": "user", "content": "  <think>literal</think>  "},
            ],
        ]
        checks = 0
        for history in histories:
            rendered = original.apply_chat_template(
                history,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            expected = original.apply_chat_template(
                history,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
            )["input_ids"]
            self.assertEqual(self.frontend.render_chat(history), rendered)
            self.assertTrue(rendered.endswith("<think>\n\n</think>\n\n"))
            # A template render is not allowed to call the original tokenizer
            # for ordinary IDs.  The service must execute BPE afterwards.
            template = self.frontend._get_template_tokenizer()
            with (
                patch.object(
                    type(template),
                    "__call__",
                    side_effect=AssertionError("template BPE forbidden"),
                ),
                patch.object(
                    Tokenizer,
                    "encode",
                    side_effect=AssertionError("edge encode forbidden"),
                ),
                patch.object(
                    Tokenizer,
                    "encode_batch",
                    side_effect=AssertionError("edge batch forbidden"),
                ),
            ):
                request = self.frontend.prepare_chat(history)
            self.assertEqual(
                encode_envelope(serialize_envelope(request), self.runtime), expected
            )
            checks += 1
        METRICS["full_chat_template_and_ID_comparisons"] = checks

    def test_chat_rejects_media_tools_and_unreviewed_options(self) -> None:
        invalid = [
            [],
            [{"role": "assistant", "content": "no user"}],
            [{"role": "user", "content": [{"type": "image", "image": "x"}]}],
            [{"role": "tool", "content": "x"}],
            [{"role": "user", "content": "x", "tool_calls": []}],
            [{"role": "user", "content": "x"}, {"role": "system", "content": "late"}],
            [{"role": "user", "content": "\ud800"}],
        ]
        for messages in invalid:
            with self.subTest(messages=repr(messages)), self.assertRaises(ValueError):
                self.frontend.prepare_chat(messages)
        with self.assertRaises(TypeError):
            self.frontend.prepare_chat(
                [{"role": "user", "content": "x"}], enable_thinking=True
            )

    def test_incremental_output_matches_native_decode_all_profiles(self) -> None:
        base_ids = {
            raw[0]: token_id
            for token_id, raw in self.reference.vocab.items()
            if len(raw) == 1
        }
        raw_cases = [
            b"",
            "é中😀".encode(),
            bytes(range(256)),
            b"\xc3",
            b"\xc3(",
            b"\xed\xa0\x80",
            b"\xf0\x9f",
            b"\0\xff",
            b"<think>text</think>",
        ]
        checks = 0
        for name, permutation in self.profiles.items():
            for raw in raw_cases:
                expected = self.native.decode(
                    [base_ids[byte] for byte in raw], skip_special_tokens=False
                )
                # Exhaustive single split positions include a split in each
                # multi-byte character and every malformed UTF-8 sequence.
                for split in range(len(raw) + 1):
                    decoder = TrustedOutputDecoder(permutation)
                    left = bytes_to_carrier(permutation.apply(raw[:split]))
                    right = bytes_to_carrier(permutation.apply(raw[split:]))
                    actual = decoder.feed_bytes(carrier_to_bytes(left))
                    actual += decoder.feed_bytes(carrier_to_bytes(right), final=True)
                    self.assertEqual(actual, expected, msg=f"{name} split={split}")
                    checks += 1
                decoder = TrustedOutputDecoder(permutation)
                actual = "".join(
                    decoder.feed_bytes(permutation.apply(bytes([byte]))) for byte in raw
                )
                actual += decoder.finish()
                self.assertEqual(actual, expected)
        METRICS["native_output_decode_split_comparisons"] = checks

    def test_output_finalization_reset_and_errors(self) -> None:
        decoder = TrustedOutputDecoder(self.permutation)
        self.assertEqual(decoder.feed_bytes(self.permutation.apply(b"\xc3")), "")
        self.assertEqual(decoder.feed_bytes(self.permutation.apply(b"\xa9")), "é")
        self.assertEqual(decoder.finish(), "")
        with self.assertRaises(ValueError):
            decoder.feed_bytes(b"")
        decoder.reset()
        self.assertEqual(decoder.feed_bytes(self.permutation.apply(b"\xc3")), "")
        self.assertEqual(decoder.finish(), "\ufffd")
        strict = TrustedOutputDecoder(self.permutation, errors="strict")
        strict.feed_bytes(self.permutation.apply(b"\xc3"))
        with self.assertRaises(UnicodeDecodeError):
            strict.finish()
        with self.assertRaises(ValueError):
            strict.feed_bytes(self.permutation.apply(b"\xa9"))
        strict.reset()
        self.assertEqual(
            strict.feed_bytes(self.permutation.apply(b"ok"), final=True), "ok"
        )
        with self.assertRaises(ValueError):
            TrustedOutputDecoder(self.permutation, errors="ignore")
        decoder.reset()
        with self.assertRaises(TypeError):
            decoder.feed_bytes("text")
        with self.assertRaises(TypeError):
            decoder.feed_bytes(b"", final=1)


if __name__ == "__main__":
    unittest.main()
