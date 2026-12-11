"""A-layer tests of the real HF adapter and native tokenizers DecodeStream.

This file does not import vLLM or claim to execute its C++ engine/fast
detokenizer. DecodeStream has no spaces_between_special_tokens option: that
matrix is tested on the HF decode API; the additional vLLM branch belongs to
the subsequent integration checks.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import tokenizers
import transformers
from tokenizers import Tokenizer, decoders

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

METRICS: dict = {}


class VllmTokenizerAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if tokenizers.__version__ != "0.23.2" or transformers.__version__ != "5.19.0":
            raise RuntimeError(
                "adapter tests require tokenizers==0.23.2 / transformers==5.19.0"
            )
        source = os.environ.get("MIXED_TOKENIZER_SOURCE_DIR")
        if not source:
            raise RuntimeError("set MIXED_TOKENIZER_SOURCE_DIR to the pinned assets")
        cls.source_dir = Path(source)
        cls.reference = load_reference(cls.source_dir)
        cls.native = Tokenizer.from_file(str(cls.source_dir / "tokenizer.json"))
        prototype = Path(__file__).resolve().parents[1]
        cls.bundle = Path(
            os.environ.get(
                "MIXED_TOKENIZER_TEST_BUNDLE",
                prototype / "artifacts/t03/e2e/P6/trusted-bundle",
            )
        )
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.deployment = build_tokenizer_deployment(
            cls.bundle / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "deployment",
        )
        cls.adapter = MixedVllmTokenizer(cls.deployment)
        mixed = cls.adapter.mixed
        cls.permutation = load_trusted_mapping(
            cls.bundle / "trusted/byte_permutation.json",
            profile_id=mixed.profile_id,
            artifact_digest=mixed.artifact_digest,
            permutation_commitment=mixed.permutation_commitment,
        )
        cls.frontend = TrustedFrontend(
            cls.source_dir,
            cls.permutation,
            profile_id=mixed.profile_id,
            artifact_digest=mixed.artifact_digest,
            permutation_commitment=mixed.permutation_commitment,
        )

    def test_superclass_preserves_all_IDs_added_flags_and_aliases(self) -> None:
        adapter, mixed = self.adapter, self.adapter.mixed
        self.assertTrue(adapter.is_fast)
        self.assertEqual(len(adapter), mixed.model_vocab_size)
        self.assertEqual(adapter.max_token_id, mixed.model_vocab_size - 1)
        self.assertEqual(set(adapter.all_special_ids), mixed.special_ids)
        self.assertEqual(adapter.bos_token_id, 248044)
        self.assertEqual(adapter.pad_token_id, 248044)
        self.assertEqual(adapter.eos_token_id, 248046)
        for token_id, mixed_bytes in mixed.vocab_bytes.items():
            spelling = adapter.convert_ids_to_tokens(token_id)
            self.assertEqual(spelling, bytes_to_carrier(mixed_bytes))
            self.assertEqual(adapter.convert_tokens_to_ids(spelling), token_id)
        added = adapter.backend_tokenizer.get_added_tokens_decoder()
        self.assertEqual(set(added), mixed.added_ids)
        for token_id, token in added.items():
            self.assertEqual(
                token.content, bytes_to_carrier(mixed.token_bytes(token_id))
            )
            self.assertEqual(token.special, token_id in mixed.special_ids)
            for flag in ("normalized", "single_word", "lstrip", "rstrip"):
                self.assertFalse(getattr(token, flag))
        METRICS["post_superclass_real_ID_lookup_checks"] = len(mixed.vocab_bytes)

    def test_real_encode_and_batch_call_match_full_native_pipeline(self) -> None:
        texts = [
            "hello",
            "中文 e\u0301 😀",
            "<think>x</think>",
            " \n<|im_end|>\t",
            "ab 123",
            "a\0b",
            "<tool_call>{}</tool_call>",
        ]
        envelopes = [
            serialize_envelope(self.frontend.prepare_text(text)) for text in texts
        ]
        expected = [
            self.native.encode(text, add_special_tokens=False).ids for text in texts
        ]
        for envelope, ids in zip(envelopes, expected, strict=True):
            for special in (False, True):
                self.assertEqual(
                    self.adapter.encode(envelope, add_special_tokens=special), ids
                )
                single = self.adapter(envelope, add_special_tokens=special)
                self.assertEqual(single["input_ids"], ids)
                self.assertEqual(single["attention_mask"], [1] * len(ids))
        batch = self.adapter(envelopes)
        self.assertEqual(batch["input_ids"], expected)
        self.assertEqual(batch["attention_mask"], [[1] * len(ids) for ids in expected])
        METRICS["adapter_complete_text_fixtures"] = len(texts)

    def test_explicit_truncation_preserves_native_ID_order(self) -> None:
        text = "hello world 中文测试 123456789"
        envelope = serialize_envelope(self.frontend.prepare_text(text))
        expected = self.native.encode(text, add_special_tokens=False).ids
        self.assertGreater(len(expected), 4)
        self.assertEqual(
            self.adapter.encode(envelope, truncation=True, max_length=4), expected[-4:]
        )
        self.assertEqual(
            self.adapter.encode(envelope, truncation=True, max_length=0), []
        )
        right = MixedVllmTokenizer.from_pretrained(
            self.deployment, truncation_side="right"
        )
        self.assertEqual(
            right.encode(envelope, truncation=True, max_length=4), expected[:4]
        )
        for value in ("do_not_truncate", "longest_first", 1, [], {}):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                self.adapter.encode(envelope, truncation=value, max_length=4)
        for value in (True, -1, 1.5, "4"):
            with self.subTest(max_length=value), self.assertRaises(ValueError):
                self.adapter.encode(envelope, truncation=True, max_length=value)

    def _output_cases(self) -> list[list[int]]:
        base = {
            raw[0]: token_id
            for token_id, raw in self.reference.vocab.items()
            if len(raw) == 1
        }
        added = sorted(self.adapter.mixed.added_ids)
        return [
            [base[value] for value in "é中😀".encode()],
            [token for token_id in added for token in (token_id, token_id)],
            [base[0x61], 248045, 248046, base[0x62], 248068, 248069, base[0x63]],
            [248044, 248044, 248058, 248059, base[0x61]],
        ]

    def test_HF_decode_skip_and_space_matrix_has_no_inserted_carrier_bytes(
        self,
    ) -> None:
        checks = 0
        for skip in (False, True):
            for spaces in (False, True):
                for sequence in self._output_cases():
                    with self.subTest(skip=skip, spaces=spaces, sequence=sequence[:3]):
                        expected_text = self.native.decode(
                            sequence, skip_special_tokens=skip
                        )
                        visible_ids = [
                            token
                            for token in sequence
                            if not skip or token not in self.adapter.mixed.special_ids
                        ]
                        expected_mixed = b"".join(
                            self.adapter.mixed.token_bytes(token)
                            for token in visible_ids
                        )
                        carrier = self.adapter.decode(
                            sequence,
                            skip_special_tokens=skip,
                            spaces_between_special_tokens=spaces,
                        )
                        self.assertEqual(carrier_to_bytes(carrier), expected_mixed)
                        restored = TrustedOutputDecoder(self.permutation)
                        self.assertEqual(
                            restored.feed_bytes(carrier_to_bytes(carrier), final=True),
                            expected_text,
                        )
                        checks += 1
        METRICS["HF_decode_skip_space_matrix_cases"] = checks
        METRICS["vllm_FastIncrementalDetokenizer_executed_here"] = False

    def test_native_DecodeStream_prompt_priming_added_adjacency_and_UTF8(self) -> None:
        nonempty = self.native.encode(
            "<|im_start|>user\n你好<|im_end|>\n", add_special_tokens=False
        ).ids
        checks = 0
        for prompt_ids in ([], nonempty):
            for skip in (False, True):
                for sequence in self._output_cases():
                    original = decoders.DecodeStream(
                        ids=prompt_ids, skip_special_tokens=skip
                    )
                    mixed = decoders.DecodeStream(
                        ids=prompt_ids, skip_special_tokens=skip
                    )
                    restoration = TrustedOutputDecoder(self.permutation)
                    original_text = restored_text = ""
                    observed_bytes = b""
                    for token_id in sequence:
                        original_text += original.step(self.native, token_id) or ""
                        carrier = (
                            mixed.step(self.adapter.backend_tokenizer, token_id) or ""
                        )
                        raw_mixed = carrier_to_bytes(carrier)
                        observed_bytes += raw_mixed
                        restored_text += restoration.feed_bytes(raw_mixed)
                        self.assertEqual(
                            restored_text,
                            original_text,
                            msg=f"prompt={bool(prompt_ids)} skip={skip} token={token_id}",
                        )
                    restored_text += restoration.finish()
                    self.assertEqual(restored_text, original_text)
                    expected_ids = [
                        token
                        for token in sequence
                        if not skip or token not in self.adapter.mixed.special_ids
                    ]
                    self.assertEqual(
                        observed_bytes,
                        b"".join(
                            self.adapter.mixed.token_bytes(token)
                            for token in expected_ids
                        ),
                    )
                    checks += 1
        METRICS["native_DecodeStream_sequences"] = checks

    def test_padding_is_explicit_invalid_carrier_instead_of_empty_text(self) -> None:
        rejected = 0
        for token_id in range(248077, self.adapter.mixed.model_vocab_size):
            for skip in (False, True):
                stream = decoders.DecodeStream(skip_special_tokens=skip)
                carrier = stream.step(self.adapter.backend_tokenizer, token_id)
                self.assertIsInstance(carrier, str)
                self.assertTrue(carrier)
                with self.assertRaises(ValueError):
                    carrier_to_bytes(carrier)
                rejected += 1
        METRICS["padding_carrier_rejections"] = rejected

    def test_incomplete_final_UTF8_is_preserved_even_if_original_stream_waits(
        self,
    ) -> None:
        byte_ids = {
            raw[0]: token
            for token, raw in self.reference.vocab.items()
            if len(raw) == 1
        }
        prompt = self.native.encode("user\n你好\n", add_special_tokens=False).ids
        checks = 0
        # Native streaming has no final flush here, whereas complete native
        # decode has the documented replacement policy. Do not discard a mixed
        # byte merely to imitate an unflushed presentation-layer prefix.
        for prompt_ids in ([], prompt):
            for skip in (False, True):
                for raw in (b"\xc3", b"\xe4\xb8", b"\xf0\x9f"):
                    with self.subTest(prompt=bool(prompt_ids), skip=skip, raw=raw):
                        original = decoders.DecodeStream(
                            ids=prompt_ids, skip_special_tokens=skip
                        )
                        mixed = decoders.DecodeStream(
                            ids=prompt_ids, skip_special_tokens=skip
                        )
                        decoder = TrustedOutputDecoder(self.permutation)
                        mixed_bytes = b""
                        ids = [byte_ids[value] for value in raw]
                        for token_id in ids:
                            self.assertIsNone(original.step(self.native, token_id))
                            carrier = mixed.step(
                                self.adapter.backend_tokenizer, token_id
                            )
                            chunk = carrier_to_bytes(carrier)
                            mixed_bytes += chunk
                            self.assertEqual(decoder.feed_bytes(chunk), "")
                        self.assertEqual(mixed_bytes, self.permutation.apply(raw))
                        self.assertEqual(self.permutation.restore(mixed_bytes), raw)
                        complete = self.native.decode(ids, skip_special_tokens=skip)
                        self.assertEqual(complete, "\ufffd")
                        self.assertEqual(decoder.finish(), complete)
                        checks += 1
        METRICS["incomplete_final_UTF8_display_boundary_cases"] = checks

    def test_plain_text_unbound_requests_and_extra_configuration_rejected(self) -> None:
        for prompt in ("plaintext", '{"hello":"world"}', [64, 65], None):
            with self.subTest(prompt=prompt), self.assertRaises(ValueError):
                self.adapter.encode(prompt)
        request = self.frontend.prepare_text("hello")
        for key, value in (
            ("profile_id", "00000000-0000-4000-8000-000000000000"),
            ("artifact_sha256", "0" * 64),
        ):
            bad = copy.deepcopy(request)
            bad[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.adapter.encode(serialize_envelope(bad))
        for options in (
            {"extra_special_tokens": ["<extra>"]},
            {"add_bos_token": True},
            {"trust_remote_code": True},
            {"revision": "unreviewed"},
            {"normalizer": None},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                MixedVllmTokenizer.from_pretrained(self.deployment, **options)
        envelope = serialize_envelope(request)
        with self.assertRaises(ValueError):
            self.adapter(envelope, text_pair=envelope)
        with self.assertRaises(ValueError):
            self.adapter(envelope, return_offsets_mapping=True)
        with self.assertRaises(ValueError):
            self.adapter.encode(envelope, add_special_tokens=1)
        with self.assertRaises(ValueError):
            self.adapter.apply_chat_template([{"role": "user", "content": "x"}])

    def test_invalid_deployment_fails_closed_even_when_file_hashes_are_recomputed(
        self,
    ) -> None:
        # Corrupt only disposable copies of the class's generated deployment.
        # Recomputed checksums in the semantic cases deliberately bypass the
        # corruption check: the bound BPE profile remains the semantic authority.
        before = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.deployment.iterdir()
            if path.is_file()
        }
        wrong_profile = "00000000-0000-4000-8000-000000000000"

        def rewrite_json(directory, filename, change, *, rehash=False):
            path = directory / filename
            document = json.loads(path.read_bytes())
            change(document)
            data = json.dumps(
                document, ensure_ascii=True, separators=(",", ":")
            ).encode("ascii")
            path.write_bytes(data)
            if rehash:
                manifest_path = directory / "deployment.json"
                manifest = json.loads(manifest_path.read_bytes())
                manifest["files_sha256"][filename] = hashlib.sha256(data).hexdigest()
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        def swap_ordinary_ids(document):
            vocab = document["model"]["vocab"]
            left = bytes_to_carrier(self.adapter.mixed.token_bytes(64))
            right = bytes_to_carrier(self.adapter.mixed.token_bytes(65))
            self.assertEqual((vocab[left], vocab[right]), (64, 65))
            self.assertNotIn(64, self.adapter.mixed.added_ids)
            self.assertNotIn(65, self.adapter.mixed.added_ids)
            vocab[left], vocab[right] = vocab[right], vocab[left]

        def flip_added_special(document):
            entry = next(
                token for token in document["added_tokens"] if not token["special"]
            )
            entry["special"] = True

        cases = [
            (
                "missing_decoder_file",
                lambda d: (d / "tokenizer.json").unlink(),
                FileNotFoundError,
                "tokenizer.json",
            ),
            (
                "unchanged_manifest_file_hash",
                lambda d: rewrite_json(
                    d,
                    "tokenizer_config.json",
                    lambda value: value.update(model_max_length=511),
                ),
                ValueError,
                "checksum mismatch",
            ),
            (
                "manifest_profile_mismatch",
                lambda d: rewrite_json(
                    d,
                    "deployment.json",
                    lambda value: value.update(profile_id=wrong_profile),
                ),
                ValueError,
                "deployment profile mismatch",
            ),
            (
                "rehashed_config_EOS_mismatch",
                lambda d: rewrite_json(
                    d,
                    "tokenizer_config.json",
                    lambda value: value.update(eos_token_id=248044),
                    rehash=True,
                ),
                ValueError,
                "configuration differs",
            ),
            (
                "rehashed_config_profile_mismatch",
                lambda d: rewrite_json(
                    d,
                    "tokenizer_config.json",
                    lambda value: value.update(profile_id=wrong_profile),
                    rehash=True,
                ),
                ValueError,
                "configuration differs",
            ),
            (
                "rehashed_ordinary_ID_swap",
                lambda d: rewrite_json(
                    d, "tokenizer.json", swap_ordinary_ids, rehash=True
                ),
                ValueError,
                "ID/bytes mapping differs",
            ),
            (
                "rehashed_wrong_decoder",
                lambda d: rewrite_json(
                    d,
                    "tokenizer.json",
                    lambda value: value.update(decoder={"type": "ByteLevel"}),
                    rehash=True,
                ),
                ValueError,
                "decoder processing configuration",
            ),
            (
                "rehashed_added_special_mismatch",
                lambda d: rewrite_json(
                    d, "tokenizer.json", flip_added_special, rehash=True
                ),
                ValueError,
                "special-token identity changed|added-token identity changed",
            ),
        ]
        checked = []
        for name, mutate, error, message in cases:
            with self.subTest(case=name), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary) / "broken-deployment"
                shutil.copytree(self.deployment, directory)
                mutate(directory)
                # These spies forbid a fallback to HF's generic loading paths;
                # a fallback attempt fails the test rather than fixing the input.
                with (
                    patch.object(
                        transformers.AutoTokenizer,
                        "from_pretrained",
                        side_effect=AssertionError("AutoTokenizer fallback forbidden"),
                    ) as auto,
                    patch.object(
                        transformers.TokenizersBackend,
                        "from_pretrained",
                        side_effect=AssertionError(
                            "generic tokenizer fallback forbidden"
                        ),
                    ) as generic,
                ):
                    with self.assertRaisesRegex(error, message):
                        MixedVllmTokenizer.from_pretrained(directory)
                    auto.assert_not_called()
                    generic.assert_not_called()
                checked.append(name)
        self.assertEqual(
            before,
            {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in self.deployment.iterdir()
                if path.is_file()
            },
        )
        METRICS["deployment_invalid_cases"] = len(checked)
        METRICS["deployment_invalid_case_names"] = checked


if __name__ == "__main__":
    unittest.main()
