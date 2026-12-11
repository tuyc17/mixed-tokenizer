"""V2: explicit canonical TokenizerInfo retention without weaker admission."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mixed_tokenizer.grammar_runtime as gr
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.grammar_ir import layout_digest


def tokenizer_info() -> dict:
    decoded = [bytes([index]).decode("latin-1") for index in range(256)]
    return {
        "vocab_size": 256,
        "vocab_type": 0,
        "add_prefix_space": False,
        "stop_token_ids": [255],
        "special_token_ids": [],
        "decoded_vocab": decoded,
        "sorted_decoded_vocab": [[index, value] for index, value in enumerate(decoded)],
        "trie_subtree_nodes_range": list(range(1, 257)),
        "__VERSION__": gr.SERIALIZER_VERSION,
    }


def profile_payload(ti: dict) -> dict:
    return {
        "format": gr.PROFILE_FORMAT,
        "backend_commit": gr.XGRAMMAR_COMMIT,
        "serializer_version": gr.SERIALIZER_VERSION,
        "profile_id": "00000000-0000-0000-0000-000000000001",
        "tokenizer_artifact_sha256": "1" * 64,
        "model_vocab_size": 256,
        "compile_options": dict(gr.COMPILE_OPTIONS),
        "tokenizer_info": ti,
        "tokenizer_layout_digest": layout_digest(ti),
    }


class ProfileRetentionTests(unittest.TestCase):
    def test_default_retains_only_compiler_inputs(self):
        payload = {
            "grammar_json": {"z": "中文😀", "a": [1, -0.0]},
            "plan_json": [1, 2, 3],
            "tokenizer_info": tokenizer_info(),
            "other": True,
        }
        retained = {}
        self.assertEqual(gr._digest_and_retain_fields(payload, retained), digest_json(payload))
        self.assertEqual(set(retained), {"grammar_json", "plan_json"})
        for name, value in retained.items():
            self.assertEqual(value, canonical_json(payload[name]).decode("ascii"))

    def test_explicit_ti_retention_is_exact_and_single_encoding(self):
        payload = {"tokenizer_info": tokenizer_info(), "other": [1, 2]}
        retained = {}
        calls = []
        native = gr.canonical_json

        def observed(value):
            calls.append(id(value))
            return native(value)

        with mock.patch.object(gr, "canonical_json", side_effect=observed):
            checksum = gr._digest_and_retain_fields(
                payload, retained, frozenset({"tokenizer_info"})
            )
        self.assertEqual(checksum, digest_json(payload))
        self.assertEqual(set(retained), {"tokenizer_info"})
        self.assertEqual(calls.count(id(payload["tokenizer_info"])), 1)
        self.assertEqual(retained["tokenizer_info"], canonical_json(payload["tokenizer_info"]).decode("ascii"))

    def test_load_profile_reuses_checksum_encoding(self):
        ti = tokenizer_info()
        payload = profile_payload(ti)
        raw = json.dumps({"sha256": digest_json(payload), "payload": payload}, indent=2)
        mixed = SimpleNamespace(
            profile_id=payload["profile_id"],
            artifact_digest=payload["tokenizer_artifact_sha256"],
            model_vocab_size=256,
            control_ids={"tokenizer_eos": [255]},
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(raw)
            with (
                mock.patch.object(gr, "_profile_path", return_value=path),
                mock.patch.object(gr, "_mixed_tokenizer", return_value=mixed),
                mock.patch.object(gr, "_validate_tokenizer_info", side_effect=lambda value, _mixed, **_kwargs: value),
            ):
                loaded = gr._load_profile(object(), debug_validation=False)
        self.assertEqual(loaded.checksum, digest_json(payload))
        self.assertEqual(loaded.tokenizer_info_json, canonical_json(ti).decode("ascii"))
        self.assertEqual(parse_text(loaded.tokenizer_info_json), ti)

    def test_noncanonical_envelope_and_admission_failures(self):
        ti = tokenizer_info()
        payload = profile_payload(ti)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "profile.json"
            path.write_text(json.dumps({"payload": payload, "sha256": digest_json(payload)}, ensure_ascii=False, indent=3))
            retained = {}
            actual, checksum = gr._read_envelope(
                path, retained_fields=retained, retained_names=frozenset({"tokenizer_info"})
            )
            self.assertEqual(actual, payload)
            self.assertEqual(checksum, digest_json(payload))
            self.assertEqual(retained["tokenizer_info"], canonical_json(ti).decode("ascii"))

            path.write_text(json.dumps({"payload": payload, "sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                gr._read_envelope(path, retained_fields={}, retained_names=frozenset({"tokenizer_info"}))

            path.write_text('{"payload":{},"payload":{},"sha256":"' + "0" * 64 + '"}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                gr._read_envelope(path, retained_fields={}, retained_names=frozenset({"tokenizer_info"}))

    def test_retained_names_are_not_artifact_controlled(self):
        payload = {"tokenizer_info": {"secret": [1]}, "retained_names": "tokenizer_info"}
        retained = {}
        gr._digest_and_retain_fields(payload, retained)
        self.assertEqual(retained, {})
        with self.assertRaises(TypeError):
            gr._digest_and_retain_fields(payload, {}, {"tokenizer_info"})


def parse_text(value: str):
    return json.loads(value)


if __name__ == "__main__":
    unittest.main()
