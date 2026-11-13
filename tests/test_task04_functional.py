"""T04-C independent long-output and finite-language acceptance witnesses."""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_task03_e2e import ReplayOracle
from run_task04c_e2e import constraint_payload, semantic

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


class FunctionalWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = json.loads(
            (ROOT / "artifacts/t04c/inputs-v2/manifest.json").read_text()
        )
        cls.cases = {row["fixture"]: row for row in cls.manifest["cases"]}
        cls.oracle = ReplayOracle(
            Path(cls.manifest["source_dir"]), cls.manifest["cases"], 248320
        )
        cls.original_env = dict(os.environ)
        cls.candidates = {}
        for profile, config in cls.manifest["profiles"].items():
            os.environ.update(
                MIXED_GRAMMAR_DIRECTORY=config["grammar_directory"],
                MIXED_GRAMMAR_MAX_THREADS="8",
                MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_DEBUG_VALIDATION="0",
                MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
            )
            adapter = MixedVllmTokenizer(Path(config["deployment"]) / "tokenizer")
            compiler = MixedGrammarCompiler(adapter, 248320)
            cls.candidates[profile] = {
                "compiled": {
                    key: compiler.compile_handle(row["handles"][profile])
                    for key, row in cls.cases.items()
                    if key in ("LONG", "SHORT", "W01", "W02", "W03", "W04", "F05")
                },
                "stops": adapter.mixed.control_ids["generation_eos"],
            }

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.original_env)

    def test_long_decode_bound_covers_every_vocabulary_entry(self):
        # The independent TI includes control and padding entries. Empty bytes
        # cannot shorten a required output, and all nonzero bytes are illegal.
        tokens = [
            (tid, len(raw))
            for tid, raw in enumerate(self.oracle.raw_vocab)
            if raw and all(value == 48 for value in raw)
        ]
        self.assertEqual(tokens, [(15, 1)])
        proof = self.manifest["long_decode_proof"]
        self.assertEqual(
            proof["maximum_bytes_per_token"], max(length for _, length in tokens)
        )
        self.assertEqual(proof["minimum_nonempty_output_tokens"], 1001)
        self.assertEqual(self.cases["LONG"]["source"], "0{1001}")

    def test_full_mask_at_every_step_cannot_finish_before_1001_tokens(self):
        for profile, candidate in self.candidates.items():
            with self.subTest(profile=profile):
                prefix = self.oracle.replay(
                    "LONG",
                    [15] * 1000,
                    candidate["compiled"]["LONG"],
                    candidate["stops"],
                )
                self.assertEqual(prefix["full_mask_comparisons"], 1001)
                self.assertFalse(prefix["completed"])
                self.assertFalse(prefix["terminated"])
                finished = self.oracle.replay(
                    "LONG",
                    [15] * 1001 + list(candidate["stops"][:1]),
                    candidate["compiled"]["LONG"],
                    candidate["stops"],
                )
                self.assertTrue(finished["completed"])
                self.assertTrue(finished["terminated"])

    def test_finite_agent_branch_witnesses_complete_under_both_profiles(self):
        witnesses = {
            "W01": [
                '{"tool":"read_file","approved":true}',
                '{"tool":"run_tests","approved":false}',
            ],
            "W02": ["read_file:ok", "run_tests:error"],
            "W03": ['{"result":"通过","retry":0}', '{"result":"失败","retry":1}'],
            "W04": ["tests/unit.py:PASS", "tests/integration.py:FAIL"],
            "SHORT": ["000"],
            "F05": ["d", "abac" * 250 + "d"],
        }
        for fixture, values in witnesses.items():
            for value in values:
                self.assertTrue(
                    semantic(self.cases[fixture], value.encode())["complete_member"]
                )
                for profile, candidate in self.candidates.items():
                    with self.subTest(
                        profile=profile, fixture=fixture, bytes=len(value.encode())
                    ):
                        ids = self.oracle.prompt_ids(value) + list(
                            candidate["stops"][:1]
                        )
                        result = self.oracle.replay(
                            fixture,
                            ids,
                            candidate["compiled"][fixture],
                            candidate["stops"],
                        )
                        self.assertTrue(result["completed"])
                        self.assertTrue(result["terminated"])

    def test_wrong_grammar_and_invalid_branch_are_detected(self):
        candidate = self.candidates["P4"]
        with self.assertRaisesRegex(
            AssertionError, "completion or termination differs"
        ):
            self.oracle.replay(
                "LONG", [15] * 4, candidate["compiled"]["SHORT"], candidate["stops"]
            )
        for fixture, raw in (
            ("W02", b"delete_file:ok"),
            ("W03", b'{"result":"bad","retry":2}'),
            ("W04", b"tests/production.py:PASS"),
            ("LONG", b"0" * 1002),
        ):
            self.assertFalse(semantic(self.cases[fixture], raw)["complete_member"])

    def test_schema_order_survives_native_HTTP_request_serialization(self):
        from vllm.entrypoints.openai.completion.protocol import CompletionRequest

        constraint = constraint_payload(self.cases["W01"], None)
        wire = canonical_json(
            {"model": "mixed-tiny", "prompt": "test", "structured_outputs": constraint}
        )
        request = CompletionRequest.model_validate_json(wire)
        retained = json.loads(request.structured_outputs.json)
        self.assertEqual(list(retained["properties"]), ["tool", "approved"])
        self.assertEqual(retained, self.cases["W01"]["source"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
