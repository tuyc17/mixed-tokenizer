"""Independent minimal/debug validation-cache acceptance regressions.

These tests import the full target profile and execute the actual patched native
compiler. Mocks only forbid expensive operations on an already-built hot path;
they never manufacture compiled grammars, token masks or model results.
"""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from contextlib import ExitStack
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mixed_tokenizer.grammar_runtime as runtime
from mixed_tokenizer.codec import canonical_json, digest_json, load_json
from mixed_tokenizer.runtime import MixedTokenizer


class ValidationCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", root / "artifacts/t03/e2e-inputs"
            )
        )
        cls.manifest = load_json(inputs / "e2e-manifest.json")
        config = cls.manifest["profiles"]["P4"]
        tokenizer = Path(config["deployment"]) / "tokenizer"
        cls.mixed = MixedTokenizer.from_file(tokenizer / "mixed_tokenizer.json")
        cls.profile_bytes = (tokenizer / "grammar_profile.json").read_bytes()
        cls.envelopes = {}
        cls.handles = {}
        for fixture in ("F05", "F07", "F11"):
            case = next(
                value for value in cls.manifest["cases"] if value["fixture"] == fixture
            )
            cls.handles[fixture] = case["handles"]["P4"]
            cls.envelopes[fixture] = load_json(
                Path(config["grammar_directory"]) / (cls.handles[fixture] + ".json")
            )

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        (self.directory / "grammar_profile.json").write_bytes(self.profile_bytes)
        for document in self.envelopes.values():
            self.publish(document)
        self.environment = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": str(self.directory),
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
            },
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.adapter = self.new_adapter()

    def new_adapter(self):
        return SimpleNamespace(mixed=self.mixed, deployment_directory=self.directory)

    def publish(self, document):
        handle = "mgram_" + document["sha256"]
        (self.directory / (handle + ".json")).write_bytes(canonical_json(document))
        return handle

    def mutation(self, change):
        document = copy.deepcopy(self.envelopes["F05"])
        change(document["payload"])
        document["sha256"] = digest_json(document["payload"])
        return self.publish(document)

    def compiler(self, adapter=None):
        return runtime.MixedGrammarCompiler(
            adapter or self.adapter, self.mixed.model_vocab_size
        )

    def test_default_is_minimal_and_snapshot_is_immutable(self):
        os.environ.pop("MIXED_GRAMMAR_DEBUG_VALIDATION")
        runtime.validate_mixed_handle(self.adapter, self.handles["F05"])
        registry = runtime._artifact_registry(self.adapter)
        self.assertFalse(registry.debug_validation)
        snapshot = registry.snapshot(self.adapter, self.handles["F05"])
        self.assertIsInstance(snapshot.grammar_json, str)
        self.assertIsInstance(snapshot.plan_json, str)
        with self.assertRaises(FrozenInstanceError):
            snapshot.grammar_json = "changed"

    def test_entry_and_compiler_share_one_prepared_snapshot(self):
        handle = self.handles["F05"]
        runtime.validate_mixed_handle(self.adapter, handle)
        registry = runtime._artifact_registry(self.adapter)
        snapshot = registry._snapshots[handle]
        # The constructor still creates a real native TokenizerInfo. It must
        # reuse the already verified Python profile and first Grammar import.
        with patch.object(
            runtime,
            "_load_profile",
            side_effect=AssertionError("duplicate profile import"),
        ):
            compiler = self.compiler()
        with patch.object(
            runtime,
            "_load_grammar",
            side_effect=AssertionError("duplicate Grammar import"),
        ):
            compiled = compiler.compile_handle(handle)
        self.assertIs(compiler._registry, registry)
        self.assertIs(registry._snapshots[handle], snapshot)
        self.assertIs(compiler.compile_handle(handle), compiled)

    def test_warm_default_path_has_no_disk_json_hash_or_native_build(self):
        handle = self.handles["F05"]
        compiler = self.compiler()
        compiled = compiler.compile_handle(handle)
        with ExitStack() as stack:
            for name in (
                "_read_envelope",
                "_load_profile",
                "_load_grammar",
                "parse_json",
                "digest_json",
                "canonical_json",
                "_validate_tokenizer_info",
                "_validate_plan",
            ):
                stack.enter_context(
                    patch.object(
                        runtime,
                        name,
                        side_effect=AssertionError(f"hot path called {name}"),
                    )
                )
            for name in ("open", "stat", "resolve", "read_bytes"):
                stack.enter_context(
                    patch.object(
                        Path,
                        name,
                        side_effect=AssertionError(f"hot path called Path.{name}"),
                    )
                )
            stack.enter_context(
                patch.object(
                    compiler._compiler,
                    "compile_optimized_byte_grammar",
                    side_effect=AssertionError("recompiled hot Grammar"),
                )
            )
            for _ in range(10):
                runtime.validate_mixed_handle(self.adapter, handle)
                self.assertIs(compiler.compile_handle(handle), compiled)

    def test_default_snapshot_survives_disk_edit_delete_and_new_instance_rechecks(self):
        handle = self.handles["F05"]
        compiler = self.compiler()
        compiled = compiler.compile_handle(handle)
        (self.directory / (handle + ".json")).write_text("invalid replacement")
        (self.directory / "grammar_profile.json").unlink()
        runtime.validate_mixed_handle(self.adapter, handle)
        self.assertIs(compiler.compile_handle(handle), compiled)
        with self.assertRaises((FileNotFoundError, ValueError)):
            self.compiler(self.new_adapter())

    def test_first_import_binding_failures_are_never_disabled(self):
        changes = (
            lambda p: p.update(profile_id="00000000-0000-4000-8000-000000000000"),
            lambda p: p.update(serializer_version="future"),
            lambda p: p.update(backend_commit="0" * 40),
            lambda p: p.update(profile_sha256="0" * 64),
            lambda p: p.update(tokenizer_layout_digest="0" * 64),
            lambda p: p.update(compile_options_digest="0" * 64),
            lambda p: p["capability_manifest"].update(semantic_gate="failed"),
        )
        for debug in ("0", "1"):
            os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = debug
            adapter = self.new_adapter()
            for change in changes:
                handle = self.mutation(change)
                with (
                    self.subTest(debug=debug, handle=handle),
                    self.assertRaises(ValueError),
                ):
                    runtime.validate_mixed_handle(adapter, handle)
                self.assertNotIn(handle, runtime._artifact_registry(adapter)._snapshots)
            with self.assertRaises(ValueError):
                runtime.validate_mixed_handle(adapter, "../grammar.json")

    def test_bad_checksum_is_rejected_and_not_negative_cached(self):
        handle = self.handles["F05"]
        path = self.directory / (handle + ".json")
        bad = copy.deepcopy(self.envelopes["F05"])
        bad["payload"]["plan_json"]["ascii_bytes"][0] ^= 1
        path.write_bytes(canonical_json(bad))
        with self.assertRaises(ValueError):
            runtime.validate_mixed_handle(self.adapter, handle)
        self.assertNotIn(handle, runtime._artifact_registry(self.adapter)._snapshots)
        self.publish(self.envelopes["F05"])
        runtime.validate_mixed_handle(self.adapter, handle)
        self.assertIn(handle, runtime._artifact_registry(self.adapter)._snapshots)

    def test_native_plan_failure_evicts_prepared_input_and_does_not_poison_compiler(
        self,
    ):
        bad_handle = self.mutation(lambda p: p["plan_json"]["intervals"].pop())
        runtime.validate_mixed_handle(self.adapter, bad_handle)
        compiler = self.compiler()
        self.assertIn(bad_handle, compiler._registry._snapshots)
        with self.assertRaises(RuntimeError):
            compiler.compile_handle(bad_handle)
        self.assertNotIn(bad_handle, compiler._registry._snapshots)
        self.assertNotIn(bad_handle, compiler._contexts)
        self.assertIsNotNone(compiler.compile_handle(self.handles["F05"]))

    def test_debug_rechecks_files_even_for_compiled_cache_hit(self):
        os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = "1"
        compiler = self.compiler()
        handle = self.handles["F05"]
        compiled = compiler.compile_handle(handle)
        self.assertIs(compiler.compile_handle(handle), compiled)
        path = self.directory / (handle + ".json")
        path.write_text("invalid replacement")
        with self.assertRaises(ValueError):
            compiler.compile_handle(handle)
        self.publish(self.envelopes["F05"])
        self.assertIs(compiler.compile_handle(handle), compiled)

    def test_mode_directory_and_tokenizer_replacement_cannot_reuse_live_context(self):
        compiler = self.compiler()
        handle = self.handles["F05"]
        compiled = compiler.compile_handle(handle)
        with (
            patch.dict(os.environ, {"MIXED_GRAMMAR_DEBUG_VALIDATION": "1"}),
            self.assertRaisesRegex(ValueError, "validation mode changed"),
        ):
            compiler.compile_handle(handle)
        with (
            patch.dict(
                os.environ, {"MIXED_GRAMMAR_DIRECTORY": str(self.directory / "other")}
            ),
            self.assertRaisesRegex(ValueError, "grammar directory changed"),
        ):
            compiler.compile_handle(handle)
        original = self.adapter.mixed
        self.adapter.mixed = copy.copy(original)
        with self.assertRaisesRegex(ValueError, "tokenizer identity changed"):
            compiler.compile_handle(handle)
        self.adapter.mixed = original
        self.assertIs(compiler.compile_handle(handle), compiled)

    def test_prepared_and_compiled_lru_are_bounded_and_reimport_evicted_handles(self):
        with patch.object(runtime, "_MAX_CONTEXTS", 2):
            compiler = self.compiler()
            first = compiler.compile_handle(self.handles["F05"])
            compiler.compile_handle(self.handles["F07"])
            # Prepared-only traffic can evict a prepared snapshot without
            # invalidating the independently resident completed context.
            runtime.validate_mixed_handle(self.adapter, self.handles["F11"])
            self.assertNotIn(self.handles["F05"], compiler._registry._snapshots)
            with patch.object(
                runtime,
                "_load_grammar",
                side_effect=AssertionError("unnecessary import"),
            ):
                self.assertIs(compiler.compile_handle(self.handles["F05"]), first)
            compiler.compile_handle(self.handles["F11"])
            self.assertLessEqual(len(compiler._registry._snapshots), 2)
            self.assertLessEqual(len(compiler._contexts), 2)
            self.assertNotIn(self.handles["F07"], compiler._contexts)
            # Also evict F07 from the prepared LRU. Its next call must import
            # its file again, and a removed file is not a valid new import.
            runtime.validate_mixed_handle(self.adapter, self.handles["F05"])
            (self.directory / (self.handles["F07"] + ".json")).unlink()
            with self.assertRaises((FileNotFoundError, ValueError)):
                compiler.compile_handle(self.handles["F07"])

    def test_invalid_debug_setting_fails_before_registry_publication(self):
        os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = "true"
        with self.assertRaises(ValueError):
            runtime.validate_mixed_handle(self.adapter, self.handles["F05"])
        self.assertFalse(hasattr(self.adapter, "_mixed_grammar_registry"))


if __name__ == "__main__":
    unittest.main()
