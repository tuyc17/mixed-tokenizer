"""DeepSeek public-contract tests intended only for ``python -O``."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_TARGET_DEVICE"] = "cpu"
sys.dont_write_bytecode = True

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_p4_deepseek_fixture as fixture


class DeepseekOptimizedContractTests(unittest.TestCase):
    def setUp(self):
        self.assertFalse(__debug__)
        self.parallel = fixture._contract_parallel()
        self.model = SimpleNamespace(
            config=SimpleNamespace(hidden_size=4),
            vllm_config=SimpleNamespace(parallel_config=self.parallel),
            layers=[], use_sequence_parallel=False, engram_hash=None,
            _cpu_token_ids=torch.arange(3, dtype=torch.int64),
        )
        self.ids = torch.tensor([3, 4], dtype=torch.int64)
        self.positions = torch.tensor([3, 4], dtype=torch.int64)
        self.embeds = torch.zeros(2, 4, dtype=torch.float32)

    def validate(self, **overrides):
        from vllm.models.deepseek_v41.cpu_functional import (
            validate_cpu_functional_inputs,
        )
        values = {
            "model": self.model, "input_ids": self.ids,
            "positions": self.positions, "inputs_embeds": self.embeds,
        }
        values.update(overrides)
        return validate_cpu_functional_inputs(**values)

    def test_public_input_contract_survives_optimization(self):
        self.assertFalse(self.validate())
        invalid = [
            (ValueError, {"positions": torch.tensor([4, 5])}),
            (ValueError, {"positions": torch.tensor([3, 5])}),
            (ValueError, {"input_ids": self.ids.to(torch.int32)}),
            (ValueError, {"input_ids": self.ids.reshape(1, 2), "inputs_embeds": None}),
            (ValueError, {"inputs_embeds": torch.zeros(2, 3)}),
            (ValueError, {"inputs_embeds": self.embeds.double()}),
            (ValueError, {"inputs_embeds": torch.full((2, 4), torch.nan)}),
            (NotImplementedError, {
                "input_ids": torch.tensor([129264, 4]), "inputs_embeds": None,
            }),
        ]
        original = self.model._cpu_token_ids.clone()
        for exception, overrides in invalid:
            with self.subTest(exception=exception, overrides=overrides):
                with self.assertRaises(exception):
                    self.validate(**overrides)
                self.assertTrue(torch.equal(self.model._cpu_token_ids, original))

    def test_attention_and_parallel_contracts_survive_optimization(self):
        from vllm.models.deepseek_v41.cpu_functional import cpu_attention_with_sink
        with self.assertRaises(ValueError):
            cpu_attention_with_sink(
                torch.zeros(2, 4), torch.zeros(1, 4), torch.zeros(3), 0.5,
            )
        self.assertEqual(fixture._parallel_rejection_checks()["status"], "PASS")


if __name__ == "__main__":
    unittest.main(verbosity=2)
