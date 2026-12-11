"""CPU slot mapping through vLLM's real launcher, override, and native op.

This platform regression is independent of mixed-tokenizer plugins. It loads
the compiled CPU extension but neither model weights nor an inference server.
"""

from __future__ import annotations

import unittest

import torch


class CpuSlotMappingRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import vllm
        from vllm.platforms import current_platform

        # Use the supported multi-ISA dispatcher. Directly importing _C selects
        # the AVX512/AMX build and can SIGILL on an AVX2-only host.
        current_platform.import_kernels()
        from vllm.triton_utils.dispatcher import KernelOverride
        from vllm.utils.cpu_triton_utils import _compute_slot_mapping_kernel_impl
        from vllm.v1.worker.block_table import ComputeSlotMappingKernel

        if not vllm.__version__.startswith("0.32.0"):
            raise RuntimeError("regression requires fixed vLLM 0.32.0 CPU build")
        if not current_platform.is_cpu():
            raise RuntimeError("regression requires the real CPU platform")
        cls.kernel_class = ComputeSlotMappingKernel
        cls.override_class = KernelOverride
        cls.cpu_impl = staticmethod(_compute_slot_mapping_kernel_impl)

    def _launch(
        self,
        positions: list[int],
        query_starts: list[int],
        block_table: torch.Tensor,
        block_size: int,
        max_tokens: int,
        cp_world: int = 1,
    ) -> torch.Tensor:
        # Use an isolated owner so this test never changes the global registry.
        owner = self.kernel_class()
        owner.kernel = self.override_class(self.kernel_class.kernel, self.cpu_impl)
        slots = torch.full((max_tokens,), 99999, dtype=torch.int64)
        owner(
            len(query_starts) - 1,
            len(positions),
            max_tokens,
            torch.tensor(query_starts, dtype=torch.int32),
            torch.tensor(positions, dtype=torch.int64),
            block_table,
            block_table.stride(0),
            slots,
            block_size,
            cp_world,
            0,
            1,
        )
        return slots

    def test_two_requests_cross_blocks_and_clear_unused_tail(self) -> None:
        for block_size in (16, 32):
            with self.subTest(block_size=block_size):
                # A non-contiguous view also exercises the real row stride.
                blocks = torch.tensor(
                    [[7, 9, 999, 999], [12, 14, 999, 999]], dtype=torch.int32
                )[:, :2]
                actual = self._launch(
                    [0, block_size - 1, block_size, block_size + 1, 2 * block_size - 1],
                    [0, 3, 5],
                    blocks,
                    block_size,
                    8,
                )
                self.assertEqual(
                    actual.tolist(),
                    [
                        7 * block_size,
                        8 * block_size - 1,
                        9 * block_size,
                        14 * block_size + 1,
                        15 * block_size - 1,
                        -1,
                        -1,
                        -1,
                    ],
                )

    def test_single_decode_token_uses_absolute_position_without_padding(self) -> None:
        for block_size in (16, 32):
            with self.subTest(block_size=block_size):
                actual = self._launch(
                    [block_size + 3],
                    [0, 1],
                    torch.tensor([[5, 6]], dtype=torch.int32),
                    block_size,
                    1,
                )
                self.assertEqual(actual.tolist(), [6 * block_size + 3])

    def test_empty_batch_clears_all_padding_slots(self) -> None:
        actual = self._launch([], [0], torch.empty((0, 2), dtype=torch.int32), 16, 4)
        self.assertEqual(actual.tolist(), [-1, -1, -1, -1])

    def test_context_parallelism_remains_rejected(self) -> None:
        with self.assertRaisesRegex(
            AssertionError, "Context Parallelism is not supported on CPU"
        ):
            self._launch(
                [0, 1],
                [0, 2],
                torch.tensor([[3, 4]], dtype=torch.int32),
                16,
                2,
                cp_world=2,
            )


if __name__ == "__main__":
    unittest.main()
