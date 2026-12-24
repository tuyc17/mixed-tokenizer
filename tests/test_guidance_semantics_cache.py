"""Trusted factory backend-default semantics and gzip cache-key checks."""
import os
from pathlib import Path
import tempfile
import threading
from collections import OrderedDict
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from mixed_tokenizer.trusted_constraints import (
    EXACT_GUIDANCE_SEMANTICS,
    RELAXED_GUIDANCE_SEMANTICS,
    GrammarSpec,
    TrustedGrammarFactory,
)


class GuidanceSemanticsCacheTests(unittest.TestCase):
    def factory(self, root, backend="guidance"):
        value = object.__new__(TrustedGrammarFactory)
        value.source_dir = Path("/unused/source")
        value.artifact = Path("/unused/artifact")
        value.trusted_map = Path("/unused/map")
        value.profile = Path("/unused/profile")
        value.output_dir = Path(root)
        value.backend = backend
        value.model_profile = None
        value.native_options = None
        value.compile_timeout_s = None
        value._pid = os.getpid()
        value._cache = OrderedDict()
        value._cache_lock = threading.Lock()
        value._build_lock = threading.Lock()
        value._context = SimpleNamespace(
            source_dir=value.source_dir,
            artifact=value.artifact,
            trusted_map=value.trusted_map,
            identity="fake-context",
        )
        value._context_identity = "fake-context"
        value._current_context = lambda identity: value._context
        return value

    def test_gzip_backend_default_and_exact_are_cache_keys(self):
        with tempfile.TemporaryDirectory() as root:
            factory = self.factory(root)
            spec = GrammarSpec("json_schema", {"type": "object"})

            def build(*args, **kwargs):
                semantics = kwargs["guidance_semantics"]
                return {
                    "backend": "guidance",
                    "semantics": semantics,
                    "prepare_and_export_seconds": 0.0,
                    "gzip": os.environ.get("MIXED_GRAMMAR_GZIP_DIAGNOSTICS", "0"),
                }

            with (
                patch("mixed_tokenizer.trusted_constraints.build_grammar", side_effect=build) as builder,
                patch.dict(os.environ, {"MIXED_GRAMMAR_GZIP_DIAGNOSTICS": "0"}, clear=False),
            ):
                first = factory.compile(spec)
                self.assertEqual(first["semantics"], EXACT_GUIDANCE_SEMANTICS)
                self.assertEqual(first["gzip"], "0")
                factory.compile(spec)
                self.assertEqual(builder.call_count, 1)
                with patch.dict(
                    os.environ, {"MIXED_GRAMMAR_GZIP_DIAGNOSTICS": "1"}, clear=False
                ):
                    second = factory.compile(spec)
                    self.assertEqual(second["gzip"], "1")
                    self.assertEqual(builder.call_count, 2)
                    factory.compile(spec)
                    self.assertEqual(builder.call_count, 2)
                exact = GrammarSpec(
                    "json_schema", {"type": "object"},
                    semantics=EXACT_GUIDANCE_SEMANTICS,
                )
                self.assertEqual(
                    factory.compile(exact)["semantics"], EXACT_GUIDANCE_SEMANTICS
                )
                self.assertEqual(builder.call_count, 2)
                factory.compile(exact)
                self.assertEqual(builder.call_count, 2)
                relaxed = factory.compile_relaxed(spec)
                self.assertEqual(relaxed["semantics"], RELAXED_GUIDANCE_SEMANTICS)
                self.assertEqual(builder.call_count, 3)
                self.assertEqual(len(factory._cache), 3)

    def test_relaxed_auto_uses_guidance_and_xgrammar_rejects(self):
        with tempfile.TemporaryDirectory() as root:
            spec = GrammarSpec("json_schema", {"type": "object"})

            def build(*args, **kwargs):
                return {
                    "backend": kwargs["backend"],
                    "prepare_and_export_seconds": 0.0,
                }

            with patch("mixed_tokenizer.trusted_constraints.build_grammar", side_effect=build) as builder:
                result = self.factory(root, backend="auto").compile_relaxed(spec)
                self.assertEqual(result["backend"], "guidance")
                self.assertEqual(result["semantics"], RELAXED_GUIDANCE_SEMANTICS)
                self.assertEqual(builder.call_args.kwargs["backend"], "guidance")
            with self.assertRaisesRegex(ValueError, "exact semantics only"):
                self.factory(root, backend="xgrammar").compile_relaxed(spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
