"""Cold-import byte equivalence and hot-hit isolation from cold work.

Event gates pause a real cold operation before it delegates to the actual
loader/compiler. They test ordering rather than timing a synthetic compiler;
all completed Grammar objects still come from the patched native library.
Existing T03/T04 suites cover debug, malformed plans, LRU and Matcher semantics.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mixed_tokenizer.grammar_runtime as runtime
from mixed_tokenizer.codec import canonical_json, digest_json, load_json
from mixed_tokenizer.runtime import MixedTokenizer


class CanonicalRetentionTests(unittest.TestCase):
    def test_incremental_payload_digest_matches_existing_canonical_digest(self):
        # Include JSON spellings that make hashing unvalidated raw substrings
        # incorrect: Unicode, escaped quotes/backslashes, floats and key order.
        values = (
            {},
            {"z": None, "a": True},
            {
                "plan_json": {"x": [0, 255, -1, 1.5, -0.0, 1e20]},
                "grammar_json": {"z": 'a"\\\n\x00中文😀', "a": []},
                "é": r"\/",
                "a": False,
            },
        )
        for payload in values:
            retained = {}
            with self.subTest(payload=payload):
                self.assertEqual(
                    runtime._digest_and_retain_fields(payload, retained),
                    digest_json(payload),
                )
                self.assertEqual(
                    retained,
                    {
                        name: canonical_json(payload[name]).decode("ascii")
                        for name in ("grammar_json", "plan_json")
                        if name in payload
                    },
                )

    def test_compiler_fields_are_encoded_once_and_reused_without_mutation(self):
        payload = {
            "grammar_json": {"values": [1, 2, 3]},
            "plan_json": {"values": list(range(100))},
            "format": "test",
        }
        before = canonical_json(payload)
        calls = []
        native = runtime.canonical_json

        def observed(value):
            calls.append(id(value))
            return native(value)

        retained = {}
        with patch.object(runtime, "canonical_json", side_effect=observed):
            runtime._digest_and_retain_fields(payload, retained)
        for field in ("grammar_json", "plan_json"):
            self.assertEqual(calls.count(id(payload[field])), 1)
        self.assertEqual(canonical_json(payload), before)

    def test_envelope_retention_keeps_noncanonical_valid_input_contract(self):
        payload = {"plan_json": [1, 2, 3], "grammar_json": {"é": "😀"}}
        envelope = {"sha256": digest_json(payload), "payload": payload}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.json"
            # Older loading accepts arbitrary whitespace and key order after
            # recomputing canonical content identity. Keep that compatibility.
            path.write_text(json.dumps(envelope, ensure_ascii=False, indent=3))
            expected = runtime._read_envelope(path, no_follow=True)
            retained = {}
            actual = runtime._read_envelope(
                path, no_follow=True, retained_fields=retained
            )
            self.assertEqual(actual, expected)
            self.assertEqual(
                retained["grammar_json"],
                canonical_json(payload["grammar_json"]).decode(),
            )

    def test_bad_envelopes_still_reject_before_snapshot_publication(self):
        valid = {"payload": {"grammar_json": {}, "plan_json": []}}
        valid["sha256"] = digest_json(valid["payload"])
        wrong = {**valid, "sha256": "0" * 64}
        bad = (
            canonical_json(wrong),
            b'{"payload":{"x":1,"x":2},"sha256":"' + b"0" * 64 + b'"}',
            b'{"payload":{"x":NaN},"sha256":"' + b"0" * 64 + b'"}',
            b'{"payload":[],"sha256":"' + b"0" * 64 + b'"}',
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bad.json"
            for raw in bad:
                path.write_bytes(raw)
                for retain in (False, True):
                    with (
                        self.subTest(raw=raw, retain=retain),
                        self.assertRaises(ValueError),
                    ):
                        runtime._read_envelope(
                            path, retained_fields={} if retain else None
                        )


class HotContextIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        inputs = Path(
            os.environ.get(
                "MIXED_GRAMMAR_TEST_INPUTS", root / "artifacts/t03/e2e-inputs"
            )
        )
        manifest = load_json(inputs / "e2e-manifest.json")
        config = manifest["profiles"]["P4"]
        tokenizer = Path(config["deployment"]) / "tokenizer"
        cls.mixed = MixedTokenizer.from_file(tokenizer / "mixed_tokenizer.json")
        cls.profile_bytes = (tokenizer / "grammar_profile.json").read_bytes()
        cls.documents = {}
        cls.handles = {}
        for fixture in ("F05", "F07"):
            case = next(
                item for item in manifest["cases"] if item["fixture"] == fixture
            )
            handle = case["handles"]["P4"]
            cls.handles[fixture] = handle
            cls.documents[handle] = (
                Path(config["grammar_directory"]) / (handle + ".json")
            ).read_bytes()

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        (self.directory / "grammar_profile.json").write_bytes(self.profile_bytes)
        for handle, raw in self.documents.items():
            (self.directory / (handle + ".json")).write_bytes(raw)
        environment = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": str(self.directory),
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_MAX_THREADS": "1",
                "MIXED_GRAMMAR_RULE_CACHE": "0",
                "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "0",
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.adapter = SimpleNamespace(
            mixed=self.mixed, deployment_directory=self.directory
        )

    def test_hot_snapshot_completes_while_another_import_is_paused(self):
        registry = runtime._artifact_registry(self.adapter)
        hot_handle, cold_handle = self.handles["F05"], self.handles["F07"]
        expected = registry.snapshot(self.adapter, hot_handle)
        entered, release = threading.Event(), threading.Event()
        original = runtime._load_grammar

        def blocked(handle, *args, **kwargs):
            if handle == cold_handle:
                entered.set()
                if not release.wait(10):
                    raise TimeoutError("cold import test gate was not released")
            return original(handle, *args, **kwargs)

        with (
            patch.object(runtime, "_load_grammar", side_effect=blocked),
            ThreadPoolExecutor(2) as pool,
        ):
            cold = pool.submit(registry.snapshot, self.adapter, cold_handle)
            try:
                self.assertTrue(entered.wait(10))
                hot = pool.submit(registry.snapshot, self.adapter, hot_handle)
                self.assertIs(hot.result(timeout=2), expected)
                self.assertFalse(cold.done())
            finally:
                release.set()
            self.assertEqual(cold.result(timeout=30).handle, cold_handle)

    def test_hot_compiled_context_completes_while_native_cold_build_is_paused(self):
        compiler = runtime.MixedGrammarCompiler(
            self.adapter, self.mixed.model_vocab_size
        )
        hot_handle, cold_handle = self.handles["F05"], self.handles["F07"]
        expected = compiler.compile_handle(hot_handle)
        entered, release = threading.Event(), threading.Event()
        original = compiler._compiler.compile_optimized_byte_grammar
        calls = []

        def blocked(*args):
            calls.append(1)
            entered.set()
            if not release.wait(10):
                raise TimeoutError("native build test gate was not released")
            return original(*args)

        with (
            patch.object(
                compiler._compiler,
                "compile_optimized_byte_grammar",
                side_effect=blocked,
            ),
            ThreadPoolExecutor(4) as pool,
        ):
            cold = pool.submit(compiler.compile_handle, cold_handle)
            try:
                self.assertTrue(entered.wait(10))
                hot = pool.submit(compiler.compile_handle, hot_handle)
                self.assertIs(hot.result(timeout=2), expected)
                # A second caller for the in-flight handle must not observe a
                # partial context or launch an additional native build.
                same = pool.submit(compiler.compile_handle, cold_handle)
                self.assertFalse(cold.done())
            finally:
                release.set()
            result = cold.result(timeout=30)
            self.assertIs(same.result(timeout=30), result)
        self.assertEqual(len(calls), 1)

    def test_discard_orders_after_inflight_import_and_prevents_republication(self):
        registry = runtime._artifact_registry(self.adapter)
        handle = self.handles["F05"]
        entered, release = threading.Event(), threading.Event()
        discard_started, discard_finished = threading.Event(), threading.Event()
        original = runtime._load_grammar

        def blocked(*args, **kwargs):
            entered.set()
            if not release.wait(10):
                raise TimeoutError("import test gate was not released")
            return original(*args, **kwargs)

        def discard():
            discard_started.set()
            registry.discard(handle)
            discard_finished.set()

        with (
            patch.object(runtime, "_load_grammar", side_effect=blocked),
            ThreadPoolExecutor(2) as pool,
        ):
            imported = pool.submit(registry.snapshot, self.adapter, handle)
            try:
                self.assertTrue(entered.wait(10))
                discarded = pool.submit(discard)
                self.assertTrue(discard_started.wait(10))
                # Cleanup must wait for the in-flight publisher. Merely popping
                # the LRU here would allow the released load to republish later.
                self.assertFalse(discard_finished.wait(0.030))
            finally:
                release.set()
            self.assertEqual(imported.result(timeout=30).handle, handle)
            discarded.result(timeout=30)
        self.assertNotIn(handle, registry._snapshots)
        self.assertEqual(registry.snapshot(self.adapter, handle).handle, handle)


if __name__ == "__main__":
    unittest.main(verbosity=2)
