"""RL-001: full-model monolithic 131 versus 130-prefill+1-decode."""
from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

from scripts.verify_p4_minimax_cache_equivalence import cache_equivalence_evidence


class MiniMaxCacheEquivalenceTests(unittest.TestCase):
    def test_monolithic_131_equals_prefill_130_decode_1_bitwise(self):
        evidence = cache_equivalence_evidence()
        output = os.environ.get("P4_MINIMAX_V4_EVIDENCE")
        if output:
            path = Path(output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        self.assertEqual(
            "PASS",
            evidence["status"],
            json.dumps(
                {
                    "failed_comparisons": evidence.get("failed_comparisons"),
                    "error": evidence.get("error"),
                    "traceback": evidence.get("traceback"),
                    "comparisons": evidence.get("comparisons"),
                },
                indent=2,
            ),
        )
        self.assertFalse(evidence.get("failed_comparisons"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
