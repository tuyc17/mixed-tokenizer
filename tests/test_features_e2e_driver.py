"""Acceptance-driver contract tests; no model server is started."""

from __future__ import annotations

import contextlib
import io
import inspect
import sys
import unittest
from types import SimpleNamespace
import urllib.error
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_features_e2e as driver


class FeatureDriverTests(unittest.TestCase):
    def test_all_eight_features_have_an_explicit_stage(self):
        self.assertEqual(
            set(driver.FEATURE_STAGES),
            {
                "unconstrained",
                "response_format",
                "tools",
                "stop",
                "thinking",
                "async",
                "mtp",
                "multimodal",
            },
        )

    def test_multimodal_dispatches_to_real_driver(self):
        argv = ["run_features_e2e.py", "--feature", "multimodal", "--media", "image"]
        with (
            patch.object(sys, "argv", argv),
            patch.object(driver, "run_multimodal", return_value={"status": "PASS"}) as run,
        ):
            self.assertEqual(driver.main(), 0)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[0].media, "image")

    def _run_s3b_cli(self, *arguments):
        argv = [
            "run_features_e2e.py",
            "--feature",
            "thinking",
            "--native-reasoner",
            "--generic-parser-bindings",
            *arguments,
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(
                driver, "run_native_thinking", return_value={"status": "PASS"}
            ) as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(driver.main(), 0)
        run.assert_called_once()
        return run.call_args.args[0]

    def test_s3b_grammar_backend_cli_default_and_guidance(self):
        self.assertEqual(self._run_s3b_cli().grammar_backend, "xgrammar")
        self.assertEqual(
            self._run_s3b_cli(
                "--grammar-backend", "guidance"
            ).grammar_backend,
            "guidance",
        )

    def test_s3b_reasoner_commands_select_native_and_mixed_backend(self):
        for backend in ("xgrammar", "guidance"):
            for reasoning_parser in ("qwen3", "mixed_qwen3"):
                for enabled, enabled_json in ((False, "false"), (True, "true")):
                    with self.subTest(
                        backend=backend,
                        reasoning_parser=reasoning_parser,
                        enable_in_reasoning=enabled,
                    ):
                        command = driver._s3b_reasoner_command(
                            ["server"],
                            reasoning_parser=reasoning_parser,
                            grammar_backend=backend,
                            enable_in_reasoning=enabled,
                        )
                        expected = (
                            f"{{\"backend\": \"{backend}\", "
                            f"\"enable_in_reasoning\": {enabled_json}, "
                            "\"disable_any_whitespace\": true}"
                        )
                        self.assertEqual(
                            command,
                            [
                                "server",
                                "--reasoning-parser",
                                reasoning_parser,
                                "--structured-outputs-config",
                                expected,
                            ],
                        )

    def test_s5_modes_and_counter_parser(self):
        self.assertIsNone(driver.speculative_config("k0", Path("draft")))
        self.assertEqual(
            driver.speculative_config("ngram", Path("draft"))[
                "num_speculative_tokens"
            ],
            3,
        )
        for mode in ("draft_model", "draft_model_partial", "draft_model_full_reject"):
            self.assertEqual(
                driver.speculative_config(mode, Path("draft"))["method"],
                "draft_model",
            )
        metrics = "\n".join((
            "vllm:spec_decode_num_drafts_total{engine_id=\"0\"} 2",
            "vllm:spec_decode_num_draft_tokens_total{engine_id=\"0\"} 6",
            "vllm:spec_decode_num_accepted_tokens_total{engine_id=\"0\"} 3",
        ))
        self.assertEqual(
            driver.speculative_metrics(metrics),
            {"drafts": 2, "draft_tokens": 6, "accepted_tokens": 3},
        )
        s5_source = inspect.getsource(driver.run_speculative)
        self.assertNotIn("derived_weights_hash", s5_source)
        self.assertIn('"draft_model_sha256": draft_hashes', s5_source)

    def test_s1_cases_cover_all_native_modes(self):
        response_cases = driver.structured_cases("response_format", "probe")
        tool_cases = driver.structured_cases("tools", "probe")
        self.assertEqual(
            [case["name"] for case in response_cases],
            ["text", "json_object", "json_schema", "structural_tag"],
        )
        self.assertEqual(
            [case["name"] for case in tool_cases],
            ["none", "auto", "required", "named"],
        )
        self.assertTrue(
            all(case["parallel_tool_calls"] is False for case in tool_cases)
        )
        thinking_cases = driver.structured_cases("thinking", "probe")
        self.assertEqual(
            [case["name"] for case in thinking_cases],
            ["prompt_open", "prompt_closed"],
        )

    def test_http_error_diagnostics_type_is_bound(self):
        self.assertIs(driver.urllib.error.HTTPError, urllib.error.HTTPError)

    def test_optional_thinking_character_budget(self):
        self.assertEqual(len(driver.async_case_specs()), 16)
        self.assertEqual(len(driver.async_case_specs(4)), 4)
        for count in (0, 1, 65, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                driver.async_case_specs(count)
        self.assertIsNone(driver.optional_nonnegative_int("none"))
        self.assertIsNone(driver.optional_nonnegative_int("unlimited"))
        self.assertEqual(driver.optional_nonnegative_int("0"), 0)
        self.assertEqual(driver.optional_nonnegative_int("16"), 16)
        for value in ("-1", "1.5", "bad"):
            with self.subTest(value=value), self.assertRaises(Exception):
                driver.optional_nonnegative_int(value)

    def test_s3b_kimi_request_preserves_special_token_byte_contract(self):
        kimi = SimpleNamespace(native_tiktoken_adapter=object())
        qwen = SimpleNamespace(native_tiktoken_adapter=None)
        self.assertEqual(
            driver._s3b_exact_detokenizer_options(kimi),
            {"skip_special_tokens": False, "spaces_between_special_tokens": False},
        )
        self.assertEqual(driver._s3b_exact_detokenizer_options(qwen), {})

    def test_s3b_native_terminal_policy_uses_bound_mixed_eos(self):
        # Qwen preserves the old engine == artifact behavior and source order.
        qwen_controls = {
            "tokenizer_eos": (248046,),
            "generation_eos": (248046, 248044),
        }
        self.assertEqual(
            driver._aligned_native_terminal_ids(
                [248044, 248046], [248046, 248044], qwen_controls
            ),
            (248046, [248046, 248044]),
        )
        # Kimi source generation and artifact declared generation have different
        # roles; both remain bound to the effective generic mixed-engine set.
        kimi_controls = {"tokenizer_eos": [163585], "generation_eos": [163586]}
        self.assertEqual(
            driver._aligned_native_terminal_ids(
                [163585, 163586], [163585, 163586], kimi_controls
            ),
            (163585, [163585, 163586]),
        )
        self.assertEqual(
            driver._aligned_native_terminal_ids(
                163585, [163585], {"tokenizer_eos": [163585], "generation_eos": [163585]}
            ),
            (163585, [163585]),
        )
        self.assertEqual(
            driver.validate_mixed_engine_terminal_ids(
                kimi_controls, [163585, 163586]
            ),
            ([163585, 163586], 163585),
        )
        self.assertEqual(
            driver._s3b_mixed_output_id_roles(
                {"ids": [163607, 90, 163585], "finish_reason": "stop"},
                [163585, 163586],
            ),
            ([163607, 90], [163585]),
        )
        self.assertEqual(
            driver._s3b_mixed_output_id_roles(
                {"ids": [163607, 163585, 90], "finish_reason": "length"},
                [163585, 163586],
            ),
            ([163607, 163585, 90], []),
        )
        self.assertEqual(
            driver.validate_mixed_engine_terminal_ids(qwen_controls, [248044, 248046]),
            ([248044, 248046], 248046),
        )
        legacy_empty = {"generation_eos": [], "tokenizer_eos": [1]}
        with self.assertRaisesRegex(ValueError, "artifact-declared"):
            driver.validate_mixed_engine_terminal_ids(legacy_empty, 1)
        self.assertEqual(
            driver.validate_mixed_engine_terminal_ids(
                legacy_empty, 1, require_declared_generation=False
            ),
            ([1], 1),
        )
        invalid = (
            ([163585], [163585, 163586], kimi_controls, "not aligned"),
            ([163585, 163586], [163585, 163586], {"tokenizer_eos": [163585], "generation_eos": [163586, 999]}, "subset"),
            ([163585, 163586], [163585, 163586], {"tokenizer_eos": [163587], "generation_eos": [163586]}, "tokenizer EOS is not"),
            ([], [163585], kimi_controls, "native generation EOS"),
            ([163585], [], kimi_controls, "effective mixed-engine"),
            ([163585], [163585], {"tokenizer_eos": [163585], "generation_eos": []}, "artifact-declared"),
            ([163585], [163585], {"tokenizer_eos": [], "generation_eos": [163585]}, "artifact tokenizer EOS"),
            ([163585], [163585], {"tokenizer_eos": [163585, 163586], "generation_eos": [163585]}, "one tokenizer EOS"),
            ([True], [True], kimi_controls, "native generation EOS"),
            ([163585], [False], kimi_controls, "effective mixed-engine"),
            ([163585], [163585], {"tokenizer_eos": [163585], "generation_eos": ["163585"]}, "artifact-declared"),
            ([163585], [163585], {"tokenizer_eos": [True], "generation_eos": [163585]}, "artifact tokenizer EOS"),
            ([163585], [163585], {"tokenizer_eos": [163585], "generation_eos": 163585}, "artifact-declared"),
            (None, [163585], kimi_controls, "native generation EOS"),
            ([163585], {"bad": True}, kimi_controls, "effective mixed-engine"),
        )
        for native, engine, mixed, error in invalid:
            with self.subTest(native=native, engine=engine, mixed=mixed), self.assertRaisesRegex(ValueError, error):
                driver._aligned_native_terminal_ids(native, engine, mixed)

    def test_invalid_token_budget_is_rejected_before_server_startup(self):
        argv = [
            "run_features_e2e.py",
            "--feature",
            "unconstrained",
            "--max-tokens",
            "0",
        ]
        with (
            patch.object(sys, "argv", argv),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as caught,
        ):
            driver.main()
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
