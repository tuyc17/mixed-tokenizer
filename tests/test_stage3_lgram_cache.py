"""Prepared-byte registry cache and deployment-boundary tests."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.lgram_runtime import (
    LGRAM_FORMAT,
    MixedLLGuidanceCompiler,
    _registry,
    validate_lgram_handle,
)
from mixed_tokenizer.runtime import MixedTokenizer

ARTIFACT = Path(
    "/home/administrator/Constrained-Decoding2/mixed-tokenizer/artifacts/t03/"
    "e2e/P6/service/tokenizer/mixed_tokenizer.json"
)
EMPTY_GUIDANCE = {
    "special_ids": [],
    "forced_state_map": [],
    "direct_state_map": [],
    "collector_visited_states": 0,
    "collector_clone_pairs": 0,
}


class LGramRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not ARTIFACT.is_file():
            raise unittest.SkipTest("real P6 mixed artifact is unavailable")
        cls.mixed = MixedTokenizer.from_file(ARTIFACT)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lgram-registry-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.tokenizer = SimpleNamespace(mixed=self.mixed)
        self.environment = {
            "MIXED_GRAMMAR_DIRECTORY": str(self.root),
            "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
        }

    def publish(self, marker=0, *, binding_change=None):
        binding = {
            "profile_id": self.mixed.profile_id,
            "artifact_sha256": self.mixed.artifact_digest,
            "permutation_commitment": self.mixed.permutation_commitment,
        }
        if binding_change:
            binding[binding_change] = "0" * 64
        document = {
            "format": LGRAM_FORMAT,
            "compiler_abi": "registry-test-abi",
            "binding": binding,
            "grammar": {"marker": marker},
            "guidance": EMPTY_GUIDANCE,
            "payload_sha256": "0" * 64,
        }
        raw = canonical_json(document)
        handle = "lgram_" + hashlib.sha256(raw).hexdigest()
        path = self.root / (handle + ".json")
        path.write_bytes(raw)
        return handle, path, raw

    def test_hot_snapshot_does_not_read_and_debug_revalidates(self):
        handle, _, _ = self.publish()
        with patch.dict(os.environ, self.environment, clear=False):
            validate_lgram_handle(self.tokenizer, handle)
            with patch(
                "mixed_tokenizer.lgram_runtime._read_prepared",
                side_effect=AssertionError("hot snapshot unexpectedly read disk"),
            ):
                validate_lgram_handle(self.tokenizer, handle)
        debug_tokenizer = SimpleNamespace(mixed=self.mixed)
        with (
            patch.dict(
                os.environ,
                self.environment | {"MIXED_GRAMMAR_DEBUG_VALIDATION": "1"},
                clear=False,
            ),
            patch(
                "mixed_tokenizer.lgram_runtime._read_prepared",
                wraps=__import__(
                    "mixed_tokenizer.lgram_runtime", fromlist=["_read_prepared"]
                )._read_prepared,
            ) as read,
        ):
            validate_lgram_handle(debug_tokenizer, handle)
            validate_lgram_handle(debug_tokenizer, handle)
        self.assertEqual(read.call_count, 2)

    def test_lru_is_bounded_and_failed_import_is_not_negative_cached(self):
        handles = [self.publish(index)[0] for index in range(9)]
        with patch.dict(os.environ, self.environment, clear=False):
            for handle in handles:
                validate_lgram_handle(self.tokenizer, handle)
            snapshots = _registry(self.tokenizer)._snapshots
            self.assertEqual(len(snapshots), 8)
            self.assertNotIn(handles[0][6:], snapshots)
            handle, path, raw = self.publish("retry")
            path.write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                validate_lgram_handle(self.tokenizer, handle)
            path.write_bytes(raw)
            validate_lgram_handle(self.tokenizer, handle)

    def test_binding_symlink_directory_process_and_tokenizer_fail_closed(self):
        for field in ("artifact_sha256", "permutation_commitment"):
            handle, _, _ = self.publish(field, binding_change=field)
            with (
                self.subTest(binding=field),
                patch.dict(os.environ, self.environment, clear=False),
                self.assertRaises(ValueError),
            ):
                validate_lgram_handle(SimpleNamespace(mixed=self.mixed), handle)
        handle, path, raw = self.publish("symlink")
        outside = self.root.parent / (path.name + ".outside")
        outside.write_bytes(raw)
        self.addCleanup(outside.unlink)
        path.unlink()
        path.symlink_to(outside)
        with (
            patch.dict(os.environ, self.environment, clear=False),
            self.assertRaises(ValueError),
        ):
            validate_lgram_handle(self.tokenizer, handle)
        valid_handle, _, _ = self.publish("valid")
        with patch.dict(os.environ, self.environment, clear=False):
            validate_lgram_handle(self.tokenizer, valid_handle)
            other = self.root / "other"
            other.mkdir()
            with (
                patch.dict(
                    os.environ,
                    self.environment | {"MIXED_GRAMMAR_DIRECTORY": str(other)},
                    clear=False,
                ),
                self.assertRaises(ValueError),
            ):
                validate_lgram_handle(self.tokenizer, valid_handle)
            registry = _registry(self.tokenizer)
            registry._pid += 1
            with self.assertRaises(RuntimeError):
                validate_lgram_handle(self.tokenizer, valid_handle)
            registry._pid -= 1
            replacement = SimpleNamespace(mixed=object())
            with self.assertRaises(ValueError):
                validate_lgram_handle(replacement, valid_handle)

    def test_noncanonical_json_bytes_are_forwarded_exactly_to_native_env(self):
        _, path, compact = self.publish("whitespace")
        document = json.loads(compact)
        raw = json.dumps(document, indent=2).encode()
        self.assertNotEqual(raw, compact)
        handle = "lgram_" + hashlib.sha256(raw).hexdigest()
        path = self.root / (handle + ".json")
        path.write_bytes(raw)
        environments = []

        class FakeTemplate:
            def __init__(self):
                self.matchers = []

            def create_matcher(self):
                matcher = SimpleNamespace(is_error=lambda: False)
                self.matchers.append(matcher)
                return matcher

        class FakeEnv:
            def __init__(self, artifact, *, terminal_policy):
                self.artifact = artifact
                self.terminal_policy = terminal_policy
                self.prepared = []
                self.templates = []
                environments.append(self)

            def create_runtime_template(self, prepared):
                self.prepared.append(prepared)
                template = FakeTemplate()
                self.templates.append(template)
                return template

            def create_matcher(self, prepared):
                raise AssertionError("normal mode unexpectedly bypassed the template")

        tokenizer = SimpleNamespace(
            mixed=self.mixed, deployment_directory=ARTIFACT.parent
        )
        with (
            patch.dict(os.environ, self.environment, clear=False),
            patch("llguidance.LLScheme3Env", FakeEnv),
        ):
            compiler = MixedLLGuidanceCompiler(tokenizer, 248320)
            compiler.create_matcher(handle)
            compiler.create_matcher(handle)
        self.assertEqual(len(environments), 1)
        self.assertEqual(environments[0].artifact, ARTIFACT.read_bytes())
        self.assertEqual(environments[0].terminal_policy, "stock-hf")
        self.assertEqual(environments[0].prepared, [raw])
        self.assertEqual(len(environments[0].templates), 1)
        self.assertEqual(len(environments[0].templates[0].matchers), 2)
        self.assertIsNot(
            environments[0].templates[0].matchers[0],
            environments[0].templates[0].matchers[1],
        )
        self.assertEqual(compiler.template_cache_info["hits"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
