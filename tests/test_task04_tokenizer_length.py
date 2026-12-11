"""T04-A length-neutral tokenizer and real native renderer contract tests.

Uses complete pinned assets and P4/P6 mappings from the T03 fixture manifest.
The real vLLM CompletionRequest, TokenizeParams and Renderer methods execute;
this module does not load model weights, sample tokens or run an HTTP server.
The separate T04-A E2E runner covers those layers. No model context is passed
to the offline tokenizer builder, and no vLLM source is patched by this test.
"""

from __future__ import annotations

import copy
import json
import multiprocessing
import os
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from tokenizers import Tokenizer
from transformers.tokenization_utils_base import VERY_LARGE_INTEGER

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.deployment import (
    DEPLOYMENT_FILES,
    DEPLOYMENT_FORMAT,
    LEGACY_DEPLOYMENT_FORMAT,
    build_tokenizer_deployment,
    file_digest,
    load_deployment,
)
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.transport import MAX_INPUT_BYTES
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def _spawn_roundtrip(tokenizer, envelope, connection):
    """Exercise the actual tokenizer pickle hook in a fresh spawned process."""
    try:
        connection.send(
            {
                "ids": tokenizer.encode(envelope),
                "model_max_length": tokenizer.model_max_length,
                "truncation_side": tokenizer.truncation_side,
                "profile_id": tokenizer.mixed.profile_id,
            }
        )
    finally:
        connection.close()


class TokenizerContextLengthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest
        from vllm.exceptions import VLLMValidationError
        from vllm.renderers.params import TokenizeParams

        from mixed_tokenizer.vllm_renderer import MixedRenderer

        cls.CompletionRequest = CompletionRequest
        cls.TokenizeParams = TokenizeParams
        cls.VLLMValidationError = VLLMValidationError
        cls.MixedRenderer = MixedRenderer
        root = Path(__file__).resolve().parents[1]
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", root / "artifacts/t03/e2e-inputs"
            )
        )
        manifest = load_json(inputs / "e2e-manifest.json")
        cls.source = Path(manifest["source_dir"])
        cls.native = Tokenizer.from_file(str(cls.source / "tokenizer.json"))
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        cls.profiles = {}
        for name in ("P4", "P6"):
            entry = manifest["profiles"][name]
            current_dir = Path(entry["deployment"]) / "tokenizer"
            # Build an isolated, genuine v1 fixture. The pinned shared deployment
            # is now v2 and must never be rewritten or treated as legacy metadata.
            legacy_dir = cls.work / f"{name}-legacy"
            shutil.copytree(current_dir, legacy_dir)
            legacy_manifest = load_json(legacy_dir / "deployment.json")
            legacy_config = load_json(legacy_dir / "tokenizer_config.json")
            legacy_config["model_max_length"] = 512
            (legacy_dir / "tokenizer_config.json").write_bytes(
                canonical_json(legacy_config)
            )
            legacy_manifest["format"] = LEGACY_DEPLOYMENT_FORMAT
            legacy_manifest["files_sha256"]["tokenizer_config.json"] = file_digest(
                legacy_dir / "tokenizer_config.json"
            )
            (legacy_dir / "deployment.json").write_bytes(
                canonical_json(legacy_manifest)
            )
            old = MixedVllmTokenizer(legacy_dir)
            new_dir = build_tokenizer_deployment(
                legacy_dir / "mixed_tokenizer.json", cls.work / f"{name}-v2"
            )
            new = MixedVllmTokenizer(new_dir)
            mapping = load_trusted_mapping(
                Path(entry["trusted_map"]),
                profile_id=new.mixed.profile_id,
                artifact_digest=new.mixed.artifact_digest,
                permutation_commitment=new.mixed.permutation_commitment,
            )
            frontend = TrustedFrontend(
                cls.source,
                mapping,
                profile_id=new.mixed.profile_id,
                artifact_digest=new.mixed.artifact_digest,
                permutation_commitment=new.mixed.permutation_commitment,
            )
            cls.profiles[name] = {
                "legacy": old,
                "legacy_dir": legacy_dir,
                "legacy_hashes": cls._hash_files(legacy_dir),
                "adapter": new,
                "directory": new_dir,
                "frontend": frontend,
            }

    @staticmethod
    def _hash_files(directory):
        return {
            name: file_digest(directory / name)
            for name in (*DEPLOYMENT_FILES, "deployment.json")
        }

    @staticmethod
    def _length_text(count):
        # In the pinned original tokenizer, each 'a' and LF is a separate ID.
        # Check this with the original tokenizer rather than manufacturing IDs.
        return "a\n" * (count // 2) + ("a" if count % 2 else "")

    def _input(self, entry, count):
        text = self._length_text(count)
        expected = self.native.encode(text, add_special_tokens=False).ids
        self.assertEqual(len(expected), count)
        return serialize_envelope(entry["frontend"].prepare_text(text)), expected

    def _renderer(self, adapter, length):
        # These are configuration data, not renderer/tokenizer replacements.
        # All pre-tokenization, encode and post-tokenization methods are real.
        config = SimpleNamespace(
            model_config=SimpleNamespace(
                max_model_len=length,
                renderer_num_workers=1,
                supports_multimodal_inputs=False,
            ),
            parallel_config=SimpleNamespace(_api_process_rank=0),
        )
        renderer = self.MixedRenderer(config, adapter)
        self.addCleanup(renderer.shutdown)
        return renderer

    def _request_params(self, renderer, envelope, max_tokens=16):
        request = self.CompletionRequest(
            model="mixed-tiny", prompt=envelope, max_tokens=max_tokens
        )
        return request.build_tok_params(renderer.model_config)

    def test_LT01_build_has_no_context_and_preserves_original_asset_bytes(self):
        for profile, entry in self.profiles.items():
            with self.subTest(profile=profile):
                manifest, blobs = load_deployment(entry["directory"])
                config = json.loads(blobs["tokenizer_config.json"])
                self.assertEqual(manifest["format"], DEPLOYMENT_FORMAT)
                self.assertNotIn("model_max_length", config)
                self.assertEqual(
                    blobs["mixed_tokenizer.json"],
                    (entry["legacy_dir"] / "mixed_tokenizer.json").read_bytes(),
                )
                self.assertEqual(entry["adapter"].model_max_length, VERY_LARGE_INTEGER)
                self.assertEqual(len(entry["adapter"]), 248320)
                # A builder input accepting service length would re-couple the
                # artifact. Its API intentionally rejects such an argument.
                with self.assertRaises(TypeError):
                    build_tokenizer_deployment(
                        entry["legacy_dir"] / "mixed_tokenizer.json",
                        self.work / "invalid-context-argument",
                        max_model_len=512,
                    )

    def test_LT01_rebuilding_same_asset_is_deterministic(self):
        entry = self.profiles["P4"]
        repeat = build_tokenizer_deployment(
            entry["legacy_dir"] / "mixed_tokenizer.json", self.work / "repeat"
        )
        self.assertEqual(self._hash_files(repeat), self._hash_files(entry["directory"]))

    def test_LT02_one_artifact_loads_and_renders_at_three_service_lengths(self):
        for profile, entry in self.profiles.items():
            before = self._hash_files(entry["directory"])
            envelope, expected = self._input(entry, 128)
            for length in (512, 2048, 8192):
                with self.subTest(profile=profile, length=length):
                    renderer = self._renderer(entry["adapter"], length)
                    params = self._request_params(renderer, envelope)
                    result = renderer._tokenize_singleton_prompt(
                        {"prompt": envelope}, params
                    )
                    self.assertEqual(result["prompt_token_ids"], expected)
                    self.assertIs(renderer.get_tokenizer(), entry["adapter"])
            self.assertEqual(self._hash_files(entry["directory"]), before)
            self.assertEqual(entry["adapter"].model_max_length, VERY_LARGE_INTEGER)

    def test_LT03_direct_encode_exceeds_all_test_service_lengths(self):
        for profile, entry in self.profiles.items():
            for count in (513, 2049, 8193):
                with self.subTest(profile=profile, count=count):
                    envelope, expected = self._input(entry, count)
                    for version in ("adapter", "legacy"):
                        self.assertEqual(entry[version].encode(envelope), expected)
                        self.assertEqual(
                            entry[version](envelope)["input_ids"], expected
                        )

    def test_LT04_native_L_plus_one_branch_remains_rejecting(self):
        for profile, entry in self.profiles.items():
            for length in (512, 2048, 8192):
                renderer = self._renderer(entry["adapter"], length)
                for count in (length - 1, length, length + 1):
                    with self.subTest(profile=profile, length=length, count=count):
                        envelope, expected = self._input(entry, count)
                        params = self._request_params(renderer, envelope, max_tokens=1)
                        self.assertEqual(
                            params.get_encode_kwargs(),
                            {
                                "truncation": True,
                                "max_length": length + 1,
                                "add_special_tokens": True,
                            },
                        )
                        if count > length:
                            with self.assertRaisesRegex(
                                self.VLLMValidationError, "input tokens"
                            ):
                                renderer._tokenize_singleton_prompt(
                                    {"prompt": envelope}, params
                                )
                        else:
                            result = renderer._tokenize_singleton_prompt(
                                {"prompt": envelope}, params
                            )
                            self.assertEqual(result["prompt_token_ids"], expected)
            # Far beyond L still returns exactly L+1 to the native checker.
            envelope, expected = self._input(entry, 1000)
            params = self.TokenizeParams(max_total_tokens=512, max_output_tokens=1)
            self.assertEqual(
                entry["adapter"].encode(envelope, **params.get_encode_kwargs()),
                expected[-513:],
            )

    def test_LT05_output_budget_uses_native_clamping_not_tokenizer_metadata(self):
        from vllm.entrypoints.serve.utils.api_utils import get_max_tokens

        entry = self.profiles["P4"]
        renderer = self._renderer(entry["adapter"], 512)
        for count, output_budget, expected_budget in ((500, 32, 12), (512, 1, 0)):
            envelope, expected = self._input(entry, count)
            params = self._request_params(renderer, envelope, output_budget)
            result = renderer._tokenize_singleton_prompt({"prompt": envelope}, params)
            self.assertEqual(result["prompt_token_ids"], expected)
            self.assertEqual(
                get_max_tokens(512, output_budget, len(expected), {}), expected_budget
            )
        # Zero-generation-room API behavior is tested in E2E; this unit only
        # asserts the native budget function's actual result, not HTTP success.

    def test_LT06_shared_renderer_tokenizer_does_not_cross_contaminate_limits(self):
        for profile, entry in self.profiles.items():
            envelope, expected = self._input(entry, 1000)
            short = self._renderer(entry["adapter"], 512)
            long = self._renderer(entry["adapter"], 8192)
            for renderer in (short, long, short, long):
                with self.subTest(
                    profile=profile, length=renderer.model_config.max_model_len
                ):
                    params = self._request_params(renderer, envelope)
                    if renderer is short:
                        with self.assertRaises(self.VLLMValidationError):
                            renderer._tokenize_singleton_prompt(
                                {"prompt": envelope}, params
                            )
                    else:
                        result = renderer._tokenize_singleton_prompt(
                            {"prompt": envelope}, params
                        )
                        self.assertEqual(result["prompt_token_ids"], expected)
            self.assertEqual(entry["adapter"].encode(envelope), expected)
            self.assertEqual(entry["adapter"].model_max_length, VERY_LARGE_INTEGER)

    def test_LT07_explicit_ID_slicing_and_invalid_parameter_contract(self):
        for profile, entry in self.profiles.items():
            text = "中文 e\u0301 😀\n123456789 abc\0def"
            expected = self.native.encode(text, add_special_tokens=False).ids
            envelope = serialize_envelope(entry["frontend"].prepare_text(text))
            for side in ("left", "right"):
                adapter = MixedVllmTokenizer(entry["directory"], truncation_side=side)
                for count in (0, 1, 4, len(expected), len(expected) + 3):
                    wanted = (
                        expected[-count:]
                        if side == "left" and count
                        else expected[:count]
                    )
                    self.assertEqual(
                        adapter.encode(envelope, truncation=True, max_length=count),
                        wanted,
                    )
                self.assertEqual(
                    adapter.encode(envelope, truncation=False, max_length=1), expected
                )
                with self.assertRaisesRegex(ValueError, "requires max_length"):
                    adapter.encode(envelope, truncation=True)
                for value in (True, False, -1, 1.5, "4"):
                    for truncate in (False, True, None):
                        with (
                            self.subTest(
                                profile=profile,
                                side=side,
                                value=value,
                                truncation=truncate,
                            ),
                            self.assertRaises(ValueError),
                        ):
                            adapter.encode(
                                envelope, truncation=truncate, max_length=value
                            )
            # Native requests without a context length explicitly disable
            # truncation. They never call the rejected True/None combination.
            params = self.TokenizeParams(max_total_tokens=None)
            self.assertFalse(params.get_encode_kwargs()["truncation"])
            self.assertEqual(
                entry["adapter"].encode(envelope, **params.get_encode_kwargs()),
                expected,
            )

    def test_LT08_envelope_resource_limit_is_not_bypassed_by_ID_truncation(self):
        entry = self.profiles["P4"]
        envelope, expected = self._input(entry, 1)
        # JSON permits trailing whitespace. Use it to exercise the real 4MiB
        # parser boundary without allocating millions of BPE nodes or IDs.
        for size in (MAX_INPUT_BYTES - 1, MAX_INPUT_BYTES):
            padded = envelope + " " * (size - len(envelope))
            self.assertEqual(len(padded.encode("ascii")), size)
            self.assertEqual(entry["adapter"].encode(padded), expected)
            self.assertEqual(
                entry["adapter"].encode(padded, truncation=True, max_length=0), []
            )
        oversized = envelope + " " * (MAX_INPUT_BYTES + 1 - len(envelope))
        with self.assertRaisesRegex(ValueError, "size limit"):
            entry["adapter"].encode(oversized, truncation=True, max_length=0)

    def test_LT09_legacy_metadata_is_preserved_but_does_not_control_renderer(self):
        for entry in self.profiles.values():
            manifest, _ = load_deployment(entry["legacy_dir"])
            self.assertEqual(manifest["format"], LEGACY_DEPLOYMENT_FORMAT)
            self.assertEqual(entry["legacy"].model_max_length, 512)
            envelope, expected = self._input(entry, 1000)
            renderer = self._renderer(entry["legacy"], 8192)
            result = renderer._tokenize_singleton_prompt(
                {"prompt": envelope}, self._request_params(renderer, envelope)
            )
            self.assertEqual(result["prompt_token_ids"], expected)
            self.assertEqual(entry["legacy"].model_max_length, 512)
            self.assertEqual(
                self._hash_files(entry["legacy_dir"]), entry["legacy_hashes"]
            )

    def test_LT09_versioned_config_validation_remains_strict(self):
        entry = self.profiles["P4"]
        for name, source_key, change in (
            (
                "v2-add-length",
                "directory",
                lambda obj: obj.update(model_max_length=8192),
            ),
            (
                "v1-change-length",
                "legacy_dir",
                lambda obj: obj.update(model_max_length=8192),
            ),
            ("v1-drop-length", "legacy_dir", lambda obj: obj.pop("model_max_length")),
        ):
            directory = self.work / name
            shutil.copytree(entry[source_key], directory)
            path = directory / "tokenizer_config.json"
            config = load_json(path)
            change(config)
            path.write_bytes(canonical_json(config))
            manifest = load_json(directory / "deployment.json")
            manifest["files_sha256"][path.name] = file_digest(path)
            (directory / "deployment.json").write_bytes(canonical_json(manifest))
            with self.subTest(case=name), self.assertRaises(ValueError):
                MixedVllmTokenizer(directory)
        for bad in ("mixed-vllm-deployment-v3", [], None):
            directory = self.work / ("bad-format-" + str(type(bad).__name__))
            shutil.copytree(entry["directory"], directory)
            manifest = load_json(directory / "deployment.json")
            manifest["format"] = bad
            (directory / "deployment.json").write_bytes(canonical_json(manifest))
            with self.subTest(format=bad), self.assertRaisesRegex(ValueError, "format"):
                load_deployment(directory)

    def _assert_copy_pickle_and_spawn(
        self, adapter, envelope, expected, length_metadata
    ):
        """Exercise both local reconstruction and the real worker spawn boundary."""
        for restored in (copy.deepcopy(adapter), pickle.loads(pickle.dumps(adapter))):
            self.assertEqual(restored.encode(envelope), expected)
            self.assertEqual(restored.model_max_length, length_metadata)
            self.assertEqual(restored.truncation_side, "right")
            self.assertEqual(
                restored.mixed.artifact_digest, adapter.mixed.artifact_digest
            )
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=False)
        process = context.Process(
            target=_spawn_roundtrip, args=(adapter, envelope, child)
        )
        process.start()
        child.close()
        try:
            self.assertTrue(parent.poll(60), "spawn did not return tokenizer result")
            result = parent.recv()
            process.join(60)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(result["ids"], expected)
            self.assertEqual(result["model_max_length"], length_metadata)
            self.assertEqual(result["truncation_side"], "right")
            self.assertEqual(result["profile_id"], adapter.mixed.profile_id)
        finally:
            if process.is_alive():
                process.terminate()
                process.join(10)
            parent.close()

    def test_LT10_copy_pickle_and_spawn_preserve_length_neutral_identity(self):
        entry = self.profiles["P4"]
        envelope, expected = self._input(entry, 8193)
        adapter = MixedVllmTokenizer(entry["directory"], truncation_side="right")
        self._assert_copy_pickle_and_spawn(
            adapter, envelope, expected, VERY_LARGE_INTEGER
        )

    def test_LT10_legacy_copy_pickle_and_spawn_preserve_metadata_and_asset_hashes(self):
        # Historical metadata must survive worker reconstruction without
        # silently becoming an encode limit or rewriting the v1 deployment.
        for profile, entry in self.profiles.items():
            with self.subTest(profile=profile):
                before = self._hash_files(entry["legacy_dir"])
                envelope, expected = self._input(entry, 8193)
                adapter = MixedVllmTokenizer(
                    entry["legacy_dir"], truncation_side="right"
                )
                self._assert_copy_pickle_and_spawn(adapter, envelope, expected, 512)
                self.assertEqual(self._hash_files(entry["legacy_dir"]), before)
                self.assertEqual(before, entry["legacy_hashes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
