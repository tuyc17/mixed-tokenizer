"""Native-option parity and real compilation beyond the previous proof gates."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
import xgrammar as xgr
from transformers import AutoTokenizer

from mixed_tokenizer.grammar_build import build_grammar, source_grammar
from mixed_tokenizer.grammar_options import frontend_options_from_vllm
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {
    "type": "object",
    "properties": {"ok": {"const": True}},
    "required": ["ok"],
    "additionalProperties": False,
}


class UnprovenCompileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = json.loads(
            (ROOT / "artifacts/t04c/inputs-v2/manifest.json").read_text()
        )
        cls.source = Path(manifest["source_dir"])
        cls.config = manifest["profiles"]["P4"]
        cls.token_dir = Path(cls.config["deployment"]) / "tokenizer"
        cls.reference = AutoTokenizer.from_pretrained(cls.source, local_files_only=True)
        cls.info = xgr.TokenizerInfo.from_huggingface(cls.reference, vocab_size=248320)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.environment = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": str(self.directory),
                "MIXED_GRAMMAR_RULE_CACHE": "0",
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "0",
                "MIXED_GRAMMAR_MAX_THREADS": "8",
                "MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN": "0",
            },
        )
        self.environment.start()

    def tearDown(self):
        self.environment.stop()
        self.temporary.cleanup()

    def build(self, kind, source, *, options=None, experimental=True):
        return build_grammar(
            self.source,
            self.token_dir / "mixed_tokenizer.json",
            Path(self.config["trusted_map"]),
            self.token_dir / "grammar_profile.json",
            kind,
            source,
            self.directory,
            frontend_options=options,
            experimental_unproven=experimental,
        )

    def compare(self, native, mixed, text):
        left, right = xgr.GrammarMatcher(native), xgr.GrammarMatcher(mixed)
        a, b = (
            xgr.allocate_token_bitmask(1, 248320),
            xgr.allocate_token_bitmask(1, 248320),
        )
        ids = self.reference.encode(text, add_special_tokens=False) + [248046]
        for tid in ids:
            need_a, need_b = (
                left.fill_next_token_bitmask(a),
                right.fill_next_token_bitmask(b),
            )
            self.assertEqual(need_a, need_b)
            if need_a:
                self.assertTrue(torch.equal(a, b))
                self.assertTrue(int(a[0, tid // 32]) & (1 << (tid % 32)))
            self.assertTrue(left.accept_token(tid))
            self.assertTrue(right.accept_token(tid))
            self.assertEqual(
                (left.is_completed(), left.is_terminated()),
                (right.is_completed(), right.is_terminated()),
            )
        self.assertTrue(left.is_terminated() and right.is_terminated())

    def test_explicit_native_whitespace_options_and_distinct_artifacts(self):
        compiler = MixedGrammarCompiler(
            MixedVllmTokenizer(self.token_dir), 248320, experimental_unproven=True
        )
        handles = []
        for disabled in (False, True):
            options = frontend_options_from_vllm(disabled)
            artifact = self.build("json_schema", SCHEMA, options=options)
            handles.append(artifact["handle"])
            payload = json.loads(Path(artifact["path"]).read_text())["payload"]
            self.assertEqual(payload["frontend_options"]["options"], options)
            native = xgr.GrammarCompiler(
                self.info, max_threads=1, cache_enabled=False
            ).compile_json_schema(
                SCHEMA,
                any_whitespace=not disabled,
                separators=(",", ":") if disabled else None,
            )
            candidate = compiler.compile_handle(artifact["handle"])
            self.compare(native, candidate, '{"ok":true}')
            if not disabled:
                # These actual contexts expose why F14's whole-language gate
                # was too broad: CRCRLF is correctly accepted here by native.
                for text in (
                    '{\n"ok": true\n}',
                    '{\r\r\n"ok":true}',
                    '{"ok":\r\r\ntrue}',
                    '{"ok":true\r\r\n}',
                ):
                    self.compare(native, candidate, text)
            else:
                # Feed identical model IDs, not original bytes to a mixed
                # matcher: its byte alphabet is deliberately different.
                for compiled in (native, candidate):
                    matcher = xgr.GrammarMatcher(compiled)
                    accepted = all(
                        matcher.accept_token(tid)
                        for tid in self.reference.encode(
                            "{\n", add_special_tokens=False
                        )
                    )
                    self.assertFalse(accepted)
        self.assertNotEqual(*handles)

    def test_frontend_default_and_original_config_are_explicit(self):
        for disabled in (False, True):
            expected = xgr.Grammar.from_json_schema(
                SCHEMA,
                any_whitespace=not disabled,
                separators=(",", ":") if disabled else None,
            )
            actual = source_grammar(
                "json_schema",
                SCHEMA,
                frontend_options=frontend_options_from_vllm(disabled),
            )
            self.assertEqual(actual.serialize_json(), expected.serialize_json())
        self.assertEqual(
            source_grammar("json_schema", SCHEMA, frontend_options={}).serialize_json(),
            xgr.Grammar.from_json_schema(SCHEMA).serialize_json(),
        )

    def test_cli_default_matches_native_service_whitespace_switch(self):
        from mixed_tokenizer.grammar_build import main

        source = self.directory / "schema.json"
        source.write_text(json.dumps(SCHEMA))
        arguments = [
            "grammar-build",
            "grammar",
            "--source-dir",
            str(self.source),
            "--artifact",
            str(self.token_dir / "mixed_tokenizer.json"),
            "--trusted-map",
            self.config["trusted_map"],
            "--profile",
            str(self.token_dir / "grammar_profile.json"),
            "--kind",
            "json_schema",
            "--source-file",
            str(source),
            "--output-dir",
            str(self.directory),
        ]
        for disabled in (False, True):
            argv = arguments + (["--disable-any-whitespace"] if disabled else [])
            with (
                patch("sys.argv", argv),
                patch(
                    "mixed_tokenizer.grammar_build.build_grammar", return_value={}
                ) as build,
                patch("builtins.print"),
            ):
                main()
            self.assertEqual(
                build.call_args.kwargs["frontend_options"],
                frontend_options_from_vllm(disabled),
            )

    def test_non_tail_recursion_strict_compile_and_native_parity(self):
        text = 'root ::= expr\nexpr ::= "call(" expr ")" | "ok"'
        result = self.build("ebnf", text, experimental=False)
        tokenizer = MixedVllmTokenizer(self.token_dir)
        strict = MixedGrammarCompiler(tokenizer, 248320, experimental_unproven=False)
        candidate = strict.compile_handle(result["handle"])
        native = xgr.GrammarCompiler(
            self.info, max_threads=1, cache_enabled=False
        ).compile_grammar(text)
        self.assertFalse(strict.experimental_unproven)
        self.compare(native, candidate, "call(call(ok))")

        # The real target-tokenizer artifact must not accept an unfinished call.
        prefix = self.reference.encode("call(call(ok)", add_special_tokens=False)
        left, right = xgr.GrammarMatcher(native), xgr.GrammarMatcher(candidate)
        for token_id in prefix:
            self.assertTrue(left.accept_token(token_id))
            self.assertTrue(right.accept_token(token_id))
        a = xgr.allocate_token_bitmask(1, 248320)
        b = xgr.allocate_token_bitmask(1, 248320)
        left.fill_next_token_bitmask(a)
        right.fill_next_token_bitmask(b)
        self.assertTrue(torch.equal(a, b))
        eos = 248046
        self.assertFalse(int(a[0, eos // 32]) & (1 << (eos % 32)))
        self.assertFalse(left.accept_token(eos))
        self.assertFalse(right.accept_token(eos))

    def test_environment_mode_is_frozen_and_cache_on_is_rejected(self):
        tokenizer = MixedVllmTokenizer(self.token_dir)
        compiler = MixedGrammarCompiler(tokenizer, 248320)
        os.environ["MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN"] = "1"
        with self.assertRaisesRegex(ValueError, "mode changed"):
            compiler._registry.assert_binding(tokenizer)
        os.environ["MIXED_GRAMMAR_RULE_CACHE"] = "1"
        with self.assertRaisesRegex(ValueError, "rule cache off"):
            MixedGrammarCompiler(
                MixedVllmTokenizer(self.token_dir), 248320, experimental_unproven=True
            )

    def test_known_native_failure_is_recorded_after_actual_compile(self):
        # Compiling a known bad original witness is useful diagnostic work;
        # successful compilation alone must never classify it as semantic PASS.
        result = self.build("regex", r"\r\r\n")
        self.assertTrue(any("F14" in risk for risk in result["semantic_risks"]))
        candidate = MixedGrammarCompiler(
            MixedVllmTokenizer(self.token_dir), 248320, experimental_unproven=True
        ).compile_handle(result["handle"])
        matcher = xgr.GrammarMatcher(candidate)
        mask = xgr.allocate_token_bitmask(1, 248320)
        matcher.fill_next_token_bitmask(mask)
        self.assertFalse(int(mask[0, 5744 // 32]) & (1 << (5744 % 32)))
        self.assertTrue(matcher.accept_token(5744))


if __name__ == "__main__":
    unittest.main(verbosity=2)
