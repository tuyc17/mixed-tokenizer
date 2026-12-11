"""Focused stock-vLLM tests for TrustedNativeOutputDecoder.

All token IDs and finish events are preset.  No model, HTTP server, sampler,
mock tokenizer, replacement detokenizer, or network download is used.  Both
the real Qwen TokenizersBackend and real Kimi TikToken adapter are mandatory:
an adapter interface failure fails the run rather than becoming a skip/pass.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "*"
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

from transformers import AutoTokenizer
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer

from mixed_tokenizer.frontend import TrustedNativeOutputDecoder
from mixed_tokenizer.reference import load_reference

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
QWEN_SOURCE = ROOT / "artifacts/t03/source-qwen38-27b"
KIMI_SOURCE = WORKSPACE / "model-materials/Kimi-K3"


class TrustedNativeOutputDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native = {
            "qwen": AutoTokenizer.from_pretrained(
                QWEN_SOURCE, local_files_only=True
            ),
            "kimi": KimiTikTokenTokenizer.from_pretrained(
                KIMI_SOURCE, trust_remote_code=True, local_files_only=True
            ),
        }
        reference = load_reference(QWEN_SOURCE)
        cls.qwen_byte_ids = {
            value[0]: token_id
            for token_id, value in reference.vocab.items()
            if len(value) == 1
        }
        cls.kimi_byte_ids = {
            value[0]: token_id
            for token_id, value in enumerate(
                cls.native["kimi"].native_token_bytes
            )
            if len(value) == 1
        }
        cls.special_ids = {
            "qwen": [248045, 248046],
            "kimi": [
                cls.native["kimi"].convert_tokens_to_ids("[BOS]"),
                cls.native["kimi"].convert_tokens_to_ids("[EOS]"),
            ],
        }

    def _params(
        self,
        *,
        skip: bool = False,
        spaces: bool = False,
        stop=None,
        stop_token_ids=None,
        include_stop: bool = False,
        final: bool = False,
    ) -> SamplingParams:
        return SamplingParams(
            temperature=0,
            max_tokens=256,
            skip_special_tokens=skip,
            spaces_between_special_tokens=spaces,
            stop=stop,
            stop_token_ids=stop_token_ids,
            include_stop_str_in_output=include_stop,
            output_kind=(
                RequestOutputKind.FINAL_ONLY if final else RequestOutputKind.DELTA
            ),
        )

    def _request(
        self, name: str, prompt_ids: list[int], params: SamplingParams
    ) -> EngineCoreRequest:
        return EngineCoreRequest(
            request_id=name,
            prompt_token_ids=list(prompt_ids),
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    def _pair(self, profile: str, prompt_ids=None, **kwargs):
        prompt_ids = [] if prompt_ids is None else list(prompt_ids)
        stock_params = self._params(**kwargs)
        native_params = self._params(**kwargs)
        stock = IncrementalDetokenizer.from_new_request(
            self.native[profile], self._request("stock", prompt_ids, stock_params)
        )
        native = TrustedNativeOutputDecoder(
            self.native[profile],
            request_id="native",
            prompt_token_ids=prompt_ids,
            sampling_params=native_params,
        )
        return stock, native

    def _assert_nonstream(
        self,
        profile: str,
        token_ids: list[int],
        *,
        prompt_ids=None,
        stop_terminated: bool = False,
        **kwargs,
    ) -> str:
        kwargs["final"] = True
        stock, native = self._pair(profile, prompt_ids, **kwargs)
        stock_stop_reason = stock.update(token_ids, stop_terminated)
        expected = stock.get_next_output_text(True, False)
        actual = native.feed_token_ids(
            token_ids,
            finished=True,
            stop_terminated=stop_terminated,
            delta=False,
        )
        self.assertEqual(actual, expected)
        self.assertEqual(native.output_token_ids, token_ids)
        self.assertEqual(native.stop_reason, stock_stop_reason)
        self.assertTrue(native.finished)
        return actual

    def _assert_stream(
        self,
        profile: str,
        chunks: list[list[int]],
        *,
        prompt_ids=None,
        stop_terminated: bool = False,
        **kwargs,
    ) -> str:
        self.assertTrue(chunks)
        stock, native = self._pair(profile, prompt_ids, **kwargs)
        expected_parts = []
        actual_parts = []
        expected_ids = []
        for index, chunk in enumerate(chunks):
            final = index == len(chunks) - 1
            stopped = stop_terminated and final
            stock_stop_reason = stock.update(chunk, stopped)
            expected_parts.append(stock.get_next_output_text(final, True))
            actual_parts.append(
                native.feed_token_ids(
                    chunk, finished=final, stop_terminated=stopped, delta=True
                )
            )
            expected_ids.extend(chunk)
            self.assertEqual(actual_parts[-1], expected_parts[-1])
            self.assertEqual(native.output_token_ids, expected_ids)
            self.assertEqual(native.finished, final)
            if stock_stop_reason is not None:
                self.assertEqual(native.stop_reason, stock_stop_reason)
        self.assertEqual("".join(actual_parts), "".join(expected_parts))
        return "".join(actual_parts)

    def test_01_real_nonstream_ascii_multilingual_and_emoji(self) -> None:
        for profile, tokenizer in self.native.items():
            for text in ("ASCII only", "中文，Café naïve 😀🚀"):
                with self.subTest(profile=profile, text=text):
                    token_ids = tokenizer.encode(text, add_special_tokens=False)
                    actual = self._assert_nonstream(profile, token_ids)
                    self.assertEqual(actual, text)
                    self.assertEqual(
                        actual, tokenizer.decode(token_ids, skip_special_tokens=False)
                    )

    def test_02_utf8_token_boundaries_and_final_incomplete_suffix(self) -> None:
        byte_ids = {"qwen": self.qwen_byte_ids, "kimi": self.kimi_byte_ids}
        for profile, profile_byte_ids in byte_ids.items():
            for raw in (b"\xc3", b"\xe4\xb8", b"\xf0\x9f"):
                with self.subTest(profile=profile, incomplete=raw):
                    token_ids = [profile_byte_ids[value] for value in raw]
                    actual = self._assert_nonstream(profile, token_ids)
                    self.assertEqual(actual, "")
                    self.assertIn(
                        "\ufffd",
                        self.native[profile].decode(
                            token_ids, skip_special_tokens=False
                        ),
                    )
            first, second = [profile_byte_ids[value] for value in "é".encode()]
            self.assertEqual(
                self._assert_stream(profile, [[first], [second]]), "é"
            )

    def test_03_special_adjacency_skip_and_spaces_matrix(self) -> None:
        for profile, tokenizer in self.native.items():
            left = tokenizer.encode("A", add_special_tokens=False)
            right = tokenizer.encode("B", add_special_tokens=False)
            token_ids = left + self.special_ids[profile] + right
            prompt_ids = tokenizer.encode("user\n", add_special_tokens=False)
            for skip in (False, True):
                for spaces in (False, True):
                    with self.subTest(profile=profile, skip=skip, spaces=spaces):
                        actual = self._assert_nonstream(
                            profile,
                            token_ids,
                            prompt_ids=prompt_ids,
                            skip=skip,
                            spaces=spaces,
                        )
                        self.assertIsInstance(actual, str)

    def test_04_prompt_primed_leading_space_matches_stock(self) -> None:
        for profile, tokenizer in self.native.items():
            with self.subTest(profile=profile):
                prompt_ids = tokenizer.encode("prefix", add_special_tokens=False)
                token_ids = tokenizer.encode(" hello", add_special_tokens=False)
                actual = self._assert_stream(
                    profile, [token_ids], prompt_ids=prompt_ids
                )
                self.assertEqual(actual, " hello")

    def test_05_eos_stop_finish_state_and_id_retention(self) -> None:
        for profile, tokenizer in self.native.items():
            eos = tokenizer.eos_token_id
            self.assertIs(type(eos), int)
            body = tokenizer.encode("done", add_special_tokens=False)
            for include in (False, True):
                with self.subTest(profile=profile, include=include):
                    actual = self._assert_nonstream(
                        profile,
                        body + [eos],
                        stop_terminated=True,
                        stop_token_ids=[eos],
                        include_stop=include,
                    )
                    if include:
                        self.assertEqual(actual, "done" + tokenizer.decode([eos]))
                    else:
                        self.assertEqual(actual, "done")

    def test_06_text_stop_across_sse_delta_boundaries(self) -> None:
        for profile, tokenizer in self.native.items():
            token_ids = tokenizer.encode("leftSTOP", add_special_tokens=False)
            midpoint = max(1, len(token_ids) // 2)
            chunks = [token_ids[:midpoint], [], token_ids[midpoint:]]
            for include in (False, True):
                with self.subTest(profile=profile, include=include):
                    actual = self._assert_stream(
                        profile,
                        chunks,
                        stop="STOP",
                        include_stop=include,
                        stop_terminated=True,
                    )
                    self.assertEqual(actual, "leftSTOP" if include else "left")

    def test_07_empty_coalesced_and_final_empty_deltas(self) -> None:
        for profile, tokenizer in self.native.items():
            token_ids = tokenizer.encode("A中😀B", add_special_tokens=False)
            variants = (
                [token_ids],
                [[], token_ids[:1], [], token_ids[1:], []],
                [token_ids[:2], [], token_ids[2:]],
            )
            for chunks in variants:
                with self.subTest(profile=profile, chunks=chunks):
                    self.assertEqual(self._assert_stream(profile, chunks), "A中😀B")

    def test_08_request_choice_state_isolation(self) -> None:
        params = dict(skip=False, spaces=False)
        left = TrustedNativeOutputDecoder(
            self.native["qwen"],
            request_id="request:0",
            prompt_token_ids=[],
            sampling_params=self._params(**params),
        )
        right = TrustedNativeOutputDecoder(
            self.native["qwen"],
            request_id="request:1",
            prompt_token_ids=[],
            sampling_params=self._params(**params),
        )
        self.assertEqual(
            left.feed_token_ids([self.qwen_byte_ids[0xC3]]), ""
        )
        self.assertEqual(
            right.feed_token_ids(
                [self.qwen_byte_ids[ord("x")]], finished=True
            ),
            "x",
        )
        self.assertEqual(
            left.feed_token_ids([self.qwen_byte_ids[0xA9]], finished=True),
            "é",
        )
        with self.assertRaisesRegex(ValueError, "already finished"):
            right.feed_token_ids([], finished=True)

    def test_09_input_validation_and_terminal_lifecycle(self) -> None:
        valid = self._params()
        with self.assertRaisesRegex(TypeError, "real tokenizer"):
            TrustedNativeOutputDecoder(
                None,
                request_id="invalid",
                prompt_token_ids=[],
                sampling_params=valid,
            )
        with self.assertRaisesRegex(TypeError, "SamplingParams"):
            TrustedNativeOutputDecoder(
                self.native["qwen"],
                request_id="invalid",
                prompt_token_ids=[],
                sampling_params=object(),
            )
        with self.assertRaisesRegex(ValueError, "prompt_token_ids"):
            TrustedNativeOutputDecoder(
                self.native["qwen"],
                request_id="invalid",
                prompt_token_ids=[True],
                sampling_params=valid,
            )
        native = TrustedNativeOutputDecoder(
            self.native["qwen"],
            request_id="valid",
            prompt_token_ids=[],
            sampling_params=self._params(),
        )
        for bad in ([True], [-1], ["1"]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                native.feed_token_ids(bad)
        with self.assertRaises(TypeError):
            native.feed_token_ids((32,))
        with self.assertRaises(TypeError):
            native.feed_token_ids([], finished=1)
        with self.assertRaises(ValueError):
            native.feed_token_ids([], stop_terminated=True)
        self.assertFalse(native.finished)
        token_id = self.qwen_byte_ids[ord("x")]
        self.assertEqual(native.feed_token_ids([token_id], finished=True), "x")
        returned_ids = native.output_token_ids
        returned_ids.clear()
        self.assertEqual(native.output_token_ids, [token_id])
        with self.assertRaisesRegex(ValueError, "already finished"):
            native.finish()


if __name__ == "__main__":
    unittest.main()
