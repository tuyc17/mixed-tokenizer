"""Full target-vocabulary differential checks against the pinned native Rust BPE.

This suite tests already prepared byte segments, not the full text frontend or
model inference. The distinction is part of the result, not an implicit skip.
"""

import copy
import json
import os
import random
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import tokenizers
from tokenizers import Tokenizer

from mixed_tokenizer.build import build_bundle, construct_payload, load_trusted_mapping
from mixed_tokenizer.bytelevel import BYTE_TO_CARRIER
from mixed_tokenizer.codec import canonical_json, decode_bytes, digest_json, encode_bytes
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from fixtures import permutations

METRICS: dict = {}


def envelope(payload):
    return {"payload": payload, "sha256": digest_json(payload)}


class PinnedReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if tokenizers.__version__ != "0.23.2":
            raise RuntimeError("native oracle requires tokenizers==0.23.2")
        configured = os.environ.get("MIXED_TOKENIZER_SOURCE_DIR")
        if not configured:
            raise RuntimeError("set MIXED_TOKENIZER_SOURCE_DIR to the pinned source assets")
        cls.source_dir = Path(configured)
        cls.reference = load_reference(cls.source_dir)
        cls.native = Tokenizer.from_file(str(cls.source_dir / "tokenizer.json"))
        cls.original_bytes = dict(cls.reference.vocab)
        for entry in cls.reference.tokenizer["added_tokens"]:
            cls.original_bytes[entry["id"]] = entry["content"].encode("utf-8")
        cls.profiles = permutations()
        cls.payload = construct_payload(cls.source_dir, cls.profiles["P4"], str(uuid4()))
        cls.runtime = MixedTokenizer(envelope(cls.payload))
        # Use the native model API, not the candidate's BPE algorithm or its
        # merge table traversal, as the differential oracle for every entry.
        cls.native_ids = {token_id: cls.native_segment(data)
                          for token_id, data in cls.reference.vocab.items()}

    @classmethod
    def native_segment(cls, data):
        carrier = "".join(BYTE_TO_CARRIER[value] for value in data)
        return [token.id for token in cls.native.model.tokenize(carrier)]

    def test_all_real_ids_merges_and_native_bpe_under_11_profiles(self):
        input_checks = output_checks = merge_checks = 0
        for name, permutation in self.profiles.items():
            with self.subTest(profile=name):
                payload = construct_payload(self.source_dir, permutation, str(uuid4()))
                runtime = MixedTokenizer(envelope(payload))
                self.assertEqual(runtime.real_token_count, 248077)
                self.assertEqual(runtime.model_vocab_size, 248320)
                # This includes 201 ordinary entries not reachable from current
                # BPE merges and all 33 added entries. None may be discarded.
                for token_id, raw in self.original_bytes.items():
                    self.assertEqual(runtime.token_bytes(token_id), permutation.apply(raw))
                    self.assertEqual(permutation.restore(runtime.token_bytes(token_id)), raw)
                    output_checks += 1
                for token_id, raw in self.reference.vocab.items():
                    self.assertEqual(runtime.encode_segment(permutation.apply(raw)), self.native_ids[token_id],
                                     msg=f"native BPE mismatch: {name}, vocabulary ID {token_id}")
                    input_checks += 1
                ordinary_rows = {row[0]: decode_bytes(row[1]) for row in payload["ordinary_vocab"]}
                for row, expected in zip(payload["merges"], self.reference.merges, strict=True):
                    self.assertEqual(tuple(row), expected)
                    left, right, result, _ = row
                    self.assertEqual(ordinary_rows[left] + ordinary_rows[right], ordinary_rows[result])
                    merge_checks += 1
                for token_id in range(248077, 248320):
                    with self.assertRaises(ValueError):
                        runtime.token_bytes(token_id)
        METRICS.update(profiles=list(self.profiles), full_vocabulary_native_bpe_comparisons=input_checks,
                       raw_output_and_inverse_comparisons=output_checks, merge_record_comparisons=merge_checks,
                       padding_rejections=243 * len(self.profiles))

    def test_raw_random_and_unicode_byte_segments(self):
        rng = random.Random(20261111)
        corpus = [b"", b"\0\xff", b"\r\r\n", b"a" * 513, b" " * 257,
                  "中文👩🏽‍💻é e\u0301".encode(), bytes(range(256)), b'<|im_end|>', b'<think>']
        corpus += [rng.randbytes(rng.randrange(1, 257)) for _ in range(400)]
        expected = [self.native_segment(raw) for raw in corpus]
        checks = 0
        for name, permutation in self.profiles.items():
            runtime = MixedTokenizer(envelope(construct_payload(self.source_dir, permutation, str(uuid4()))))
            for raw, ids in zip(corpus, expected):
                self.assertEqual(runtime.encode_segment(permutation.apply(raw)), ids, msg=f"profile {name}")
                checks += 1
        METRICS["additional_native_segment_comparisons"] = checks

    def test_added_identity_and_raw_lookup_are_distinct_from_bpe(self):
        permutation = self.profiles["P4"]
        entries = self.reference.tokenizer["added_tokens"]
        self.assertEqual(sum(not entry["special"] for entry in entries), 12)
        for entry in entries:
            token_id = entry["id"]
            self.assertEqual(self.runtime.accept_added_id(token_id), token_id)
            raw = entry["content"].encode()
            ordinary_ids = self.runtime.encode_segment(permutation.apply(raw))
            self.assertEqual(ordinary_ids, self.native_segment(raw))
            self.assertNotEqual(ordinary_ids, [token_id])
            self.assertEqual(permutation.restore(self.runtime.token_bytes(token_id)), raw)
        with self.assertRaises(ValueError):
            self.runtime.accept_added_id(0)
        # This deliberate difference is why task 2 needs the full trusted
        # added-token frontend; ordinary model.tokenize cannot replace it.
        self.assertEqual(self.native.encode('<|im_end|>', add_special_tokens=False).ids, [248046])
        self.assertNotEqual(self.native_segment(b'<|im_end|>'), [248046])

    def test_segment_boundaries_are_preserved(self):
        permutation = self.profiles["P4"]
        self.assertEqual(self.runtime.encode_segments([permutation.apply(b"a"), permutation.apply(b"b")]),
                         self.native_segment(b"a") + self.native_segment(b"b"))
        self.assertNotEqual(self.runtime.encode_segments([permutation.apply(b"a"), permutation.apply(b"b")]),
                            self.runtime.encode_segment(permutation.apply(b"ab")))

    def test_reentrant_encoding_and_input_rejection(self):
        data = [self.profiles["P4"].apply(("hello 中文 " + str(i)).encode()) for i in range(200)]
        expected = [self.runtime.encode_segment(value) for value in data]
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.assertEqual(list(pool.map(self.runtime.encode_segment, data)), expected)
        for value in ["text", bytearray(b"a"), memoryview(b"a"), None]:
            with self.assertRaises(TypeError):
                self.runtime.encode_segment(value)
        for token_id in [-1, True, 1.5, 248320, 248077]:
            with self.assertRaises(ValueError):
                self.runtime.token_bytes(token_id)

    def test_control_configuration_roles_not_hf_special_guesses(self):
        self.assertEqual(self.runtime.control_ids["tokenizer_eos"], (248046,))
        self.assertEqual(self.runtime.control_ids["model_eos"], (248044,))
        self.assertEqual(self.runtime.control_ids["generation_eos"], (248046, 248044))
        with self.assertRaises(TypeError):
            self.runtime.control_ids["model_eos"] = (1,)

    def test_serialized_roundtrip_private_binding_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            export = Path(directory) / "export"
            result = build_bundle(self.source_dir, export)
            runtime = MixedTokenizer.from_file(result.runtime_path, expected_digest=result.artifact_digest)
            kwargs = dict(profile_id=runtime.profile_id, artifact_digest=runtime.artifact_digest,
                          permutation_commitment=runtime.permutation_commitment)
            permutation = load_trusted_mapping(result.trusted_mapping_path, **kwargs)
            for raw in [b"hello", b"\0\xff", "中文".encode()]:
                ids = runtime.encode_segment(permutation.apply(raw))
                self.assertEqual(ids, self.native_segment(raw))
                self.assertEqual(permutation.restore(b"".join(runtime.token_bytes(i) for i in ids)), raw)
            self.assertEqual(result.trusted_mapping_path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(result.trusted_mapping_path.parent.stat().st_mode & 0o777, 0o700)
            private = json.loads(result.trusted_mapping_path.read_text())
            table = bytearray(decode_bytes(private["table_base64"]))
            table[0], table[1] = table[1], table[0]
            private["table_base64"] = encode_bytes(bytes(table))
            result.trusted_mapping_path.write_bytes(canonical_json(private))
            with self.assertRaisesRegex(ValueError, "commitment"):
                load_trusted_mapping(result.trusted_mapping_path, **kwargs)
            with self.assertRaisesRegex(ValueError, "binding"):
                load_trusted_mapping(result.trusted_mapping_path, **(kwargs | {"profile_id": str(uuid4())}))
            with self.assertRaises(FileExistsError):
                build_bundle(self.source_dir, export)
            public = json.loads(result.runtime_path.read_text())["payload"]
            self.assertNotIn("table_base64", public)
            self.assertNotIn("chat_template", public)
            self.assertNotIn("normalizer", public)

    def test_corrupted_checksum_and_expected_digest(self):
        bad = envelope(copy.deepcopy(self.payload))
        bad["payload"]["model_vocab_size"] += 1
        with self.assertRaisesRegex(ValueError, "checksum"):
            MixedTokenizer(bad)
        with self.assertRaisesRegex(ValueError, "expected digest"):
            MixedTokenizer(envelope(self.payload), expected_digest="0" * 64)
        for value in ["坏", None, 0, "F" * 64]:
            malformed = {"payload": self.payload, "sha256": value}
            with self.assertRaises(ValueError):
                MixedTokenizer(malformed)

    def test_malformed_artifacts_are_rejected_even_with_recomputed_digest(self):
        mutations = {
            "wrong_format": lambda p: p.update(format="unknown"),
            "wrong_input_contract": lambda p: p.update(input_contract="unicode"),
            "unknown_field": lambda p: p.update(other=0),
            "boolean_width": lambda p: p.update(model_vocab_size=True),
            "missing_initial_byte": lambda p: p["ordinary_vocab"].pop(0),
            "duplicate_vocab": lambda p: p["ordinary_vocab"].append(p["ordinary_vocab"][0]),
            "wrong_operand": lambda p: p["merges"][0].__setitem__(0, 248077),
            "wrong_result": lambda p: p["merges"][0].__setitem__(2, 1),
            "wrong_rank": lambda p: p["merges"][0].__setitem__(3, 1),
            "boolean_id": lambda p: p["ordinary_vocab"][0].__setitem__(0, False),
            "added_flags": lambda p: p["added_tokens"][0]["flags"].update(special=1),
            "duplicate_added_id": lambda p: p["added_tokens"][0].update(id=0),
            "padding_control": lambda p: p["control_ids"].update(generation_eos=[248077]),
        }
        for name, mutation in mutations.items():
            with self.subTest(mutation=name):
                payload = copy.deepcopy(self.payload)
                mutation(payload)
                with self.assertRaises((ValueError, TypeError)):
                    MixedTokenizer(envelope(payload))
        METRICS["malformed_artifact_mutations_rejected"] = len(mutations)

    def test_changed_source_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            # The first file is deliberately modified; verification must fail
            # before trying to parse it or reading any missing secondary file.
            (Path(directory) / "tokenizer.json").write_text('{"modified":true}')
            with self.assertRaisesRegex(ValueError, "source checksum"):
                load_reference(Path(directory))


if __name__ == "__main__":
    unittest.main()
