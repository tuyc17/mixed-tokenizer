from __future__ import annotations

import unittest
from types import SimpleNamespace

from vllm.transformers_utils.processor import _patch_minimax_m3_video_processor


class MiniMaxM3VLVideoProcessor:
    def __init__(self, default=True):
        self.do_convert_rgb = default
        self.calls = []

    def _preprocess(self, videos, do_convert_rgb, scale):
        self.calls.append((list(videos), do_convert_rgb, scale))
        return self.calls[-1]


class OtherVideoProcessor(MiniMaxM3VLVideoProcessor):
    pass


class CompatibleMiniMax(MiniMaxM3VLVideoProcessor):
    def _preprocess(self, videos, do_convert_rgb=True, scale=1):
        return super()._preprocess(videos, do_convert_rgb, scale)


# Match the pinned class name while already exposing a compatible default.
CompatibleMiniMax.__name__ = "MiniMaxM3VLVideoProcessor"


class MiniMaxProcessorCompatibilityTests(unittest.TestCase):
    def test_missing_argument_delegates_to_original_and_is_idempotent(self):
        video = MiniMaxM3VLVideoProcessor(default=True)
        processor = SimpleNamespace(video_processor=video)
        _patch_minimax_m3_video_processor(processor)
        adapted = video._preprocess
        self.assertEqual(adapted([1, 2], scale=3), ([1, 2], True, 3))
        self.assertEqual(adapted([4], do_convert_rgb=False, scale=5), ([4], False, 5))
        self.assertEqual(adapted([6], False, 7), ([6], False, 7))
        _patch_minimax_m3_video_processor(processor)
        self.assertIs(video._preprocess, adapted)
        self.assertEqual(len(video.calls), 3)

    def test_other_and_already_compatible_processors_are_unchanged(self):
        other = OtherVideoProcessor()
        original = other._preprocess
        _patch_minimax_m3_video_processor(other)
        self.assertIs(other._preprocess.__func__, original.__func__)
        self.assertIs(other._preprocess.__self__, other)
        compatible = CompatibleMiniMax()
        original = compatible._preprocess
        _patch_minimax_m3_video_processor(compatible)
        self.assertIs(compatible._preprocess.__func__, original.__func__)
        self.assertIs(compatible._preprocess.__self__, compatible)


if __name__ == "__main__":
    unittest.main()
