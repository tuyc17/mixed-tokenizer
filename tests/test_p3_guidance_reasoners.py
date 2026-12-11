"""P3 LLGuidance mixed-reasoner registration boundary tests."""

from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from vllm.v1.structured_output.backend_guidance import GuidanceBackend


class GuidanceReasonerBoundaryTests(TestCase):
    def config(self, name):
        return SimpleNamespace(
            structured_outputs_config=SimpleNamespace(
                disable_any_whitespace=True,
                disable_additional_properties=False,
                reasoning_parser=name,
            ),
            speculative_config=None,
        )

    def test_all_registered_mixed_reasoners_and_unknown_rejection(self):
        names = (
            "",
            "mixed_qwen3",
            "mixed_glm47",
            "mixed_deepseek_v4",
            "mixed_deepseek_v41",
            "mixed_kimi_k2",
            "mixed_kimi_k3",
            "mixed_minimax_m3",
        )
        # This is only constructor routing. Real lgram compilation and HTTP
        # execution are separate P3 E2E evidence, not replaced by this mock.
        with patch(
            "mixed_tokenizer.process_runtime.process_isolation_enabled",
            return_value=True,
        ):
            for name in names:
                with self.subTest(name=name):
                    backend = GuidanceBackend(
                        self.config(name), SimpleNamespace(mixed=object()), 128
                    )
                    self.assertTrue(backend._mixed_byte_mode)
                    self.assertTrue(backend._mixed_process_isolation)
            with self.assertRaisesRegex(ValueError, "registered mixed reasoner"):
                GuidanceBackend(
                    self.config("not_registered"), SimpleNamespace(mixed=object()), 128
                )


if __name__ == "__main__":
    main()
