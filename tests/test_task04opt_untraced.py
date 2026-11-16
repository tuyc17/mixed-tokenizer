"""Pure measurement-contract checks; never start a server or performance run."""

import unittest
from pathlib import Path
from types import SimpleNamespace

from benchmark_task04opt_untraced import GROUPS, make_jobs, sample_metrics


class MatrixContractTests(unittest.TestCase):
    def sample(self):
        return {
            "item": "long",
            "output_ids": [15] * 4,
            "finish_reason": "length",
            "token_events": [
                {"at_ns": 1_000_000, "tokens": 2},
                {"at_ns": 4_000_000, "tokens": 2},
            ],
            "first_token_ns": 1_000_000,
            "HTTP_TTFT_ms": 1,
            "HTTP_wall_ms": 4,
            "client_parse_ms": 0.1,
            "client_restore_ms": 0.2,
            "preparation_wall_ns": 300_000,
            "trusted_TTFT_ms": 1.3,
        }

    def test_tpot_uses_full_id_count_not_event_count(self):
        result = sample_metrics(self.sample(), 4)
        self.assertEqual(result["client_TPOT_ms"], 1)
        self.assertEqual(result["client_preparation_ms"], 0.3)

    def test_partial_ids_and_partial_events_are_rejected(self):
        for kind in ("ids", "events", "finish"):
            sample = self.sample()
            if kind == "ids":
                sample["output_ids"].pop()
            elif kind == "events":
                sample["token_events"][0]["tokens"] = 1
            else:
                sample["finish_reason"] = "stop"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                sample_metrics(sample, 4)

    def test_prepared_has_no_trusted_ttft_and_single_token_has_no_tpot(self):
        sample = self.sample()
        sample.update(
            output_ids=[15],
            token_events=[{"at_ns": 1_000_000, "tokens": 1}],
            trusted_TTFT_ms=None,
        )
        result = sample_metrics(sample, 1)
        self.assertNotIn("client_TPOT_ms", result)
        self.assertNotIn("trusted_TTFT_ms", result)

    def test_job_order_and_options_are_fixed_without_launching(self):
        for group, options in GROUPS.items():
            args = SimpleNamespace(
                group=group,
                baseline=Path("/tmp/baseline"),
                output=Path("/tmp/matrix"),
                inputs=Path("/tmp/input"),
            )
            jobs = make_jobs(args)
            self.assertEqual("".join(job["label"] for job in jobs), options["order"])
            self.assertEqual(len({job["output"] for job in jobs}), len(jobs))
            for job in jobs:
                command = job["command"]
                self.assertEqual(command[command.index("--trace") + 1], "off")
                self.assertEqual(
                    command[command.index("--budget") + 1], str(options["budget"])
                )
                self.assertEqual(
                    command[command.index("--prepare-mode") + 1],
                    options["prepare_mode"],
                )


if __name__ == "__main__":
    unittest.main()
