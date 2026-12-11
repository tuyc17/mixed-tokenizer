"""A-layer tests of the fixed, unmodified vLLM output processing objects.

Token IDs and EngineCore finish events are deliberately supplied by the tests.
There is no model execution, sampling, HTTP server, scheduler or MTP verification
in this module. The real model path is tested separately by run_task02_e2e.py.
Both comparison tracks use native FastIncrementalDetokenizer/OutputProcessor;
the test does not implement a replacement detokenization algorithm.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import tempfile
import unittest
from pathlib import Path

import tokenizers
import transformers

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.deployment import build_tokenizer_deployment
from mixed_tokenizer.frontend import TrustedOutputDecoder
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.transport import carrier_to_bytes
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

METRICS: dict = {
    "scope": "A-layer native output processing with preset token IDs and finish events",
    "model_executed": False,
    "sampler_executed": False,
    "HTTP_executed": False,
    "MTP_executed": False,
}

# Tag v0.32.0, commit 5df63a7203cdb9328d824a27b682e77c7b9928be.
# Check imported files, not an arbitrary local source tree or version label.
NATIVE_SHA256 = {
    "vllm.v1.engine": "5a525d4fc6e9a802be0d211d98b42cd196ac3bfd91906eb98a9dd47a15ecac22",
    "vllm.v1.engine.detokenizer": "b9e23b5714b80fbccbff3149541f690bc3ff1d41b064f27bfa7fe85b2bc15476",
    "vllm.v1.engine.output_processor": "e78c5af6b0db10c93f19af359d4cb003a82f7ddfde1ae2c58084a53a56d0adb4",
}


class VllmNativeOutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if tokenizers.__version__ != "0.23.2" or transformers.__version__ != "5.19.0":
            raise RuntimeError(
                "output tests require tokenizers 0.23.2 / transformers 5.19.0"
            )
        import vllm
        from vllm.sampling_params import RequestOutputKind, SamplingParams
        from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest, FinishReason
        from vllm.v1.engine.detokenizer import (
            FastIncrementalDetokenizer,
            IncrementalDetokenizer,
        )
        from vllm.v1.engine.output_processor import OutputProcessor

        actual_sources = {}
        for name, expected in NATIVE_SHA256.items():
            module = importlib.import_module(name)
            filename = Path(module.__file__)
            digest = hashlib.sha256(filename.read_bytes()).hexdigest()
            if digest != expected:
                raise RuntimeError(f"fixed vLLM source mismatch: {name}")
            actual_sources[name] = {"path": str(filename), "sha256": digest}
        METRICS["native_sources"] = actual_sources
        METRICS["vllm_version"] = vllm.__version__
        METRICS["tokenizers_version"] = tokenizers.__version__
        METRICS["transformers_version"] = transformers.__version__
        cls.SamplingParams = SamplingParams
        cls.RequestOutputKind = RequestOutputKind
        cls.EngineCoreRequest = EngineCoreRequest
        cls.EngineCoreOutput = EngineCoreOutput
        cls.FinishReason = FinishReason
        cls.IncrementalDetokenizer = IncrementalDetokenizer
        cls.FastIncrementalDetokenizer = FastIncrementalDetokenizer
        cls.OutputProcessor = OutputProcessor

        source = os.environ.get("MIXED_TOKENIZER_SOURCE_DIR")
        if not source:
            raise RuntimeError(
                "set MIXED_TOKENIZER_SOURCE_DIR to pinned tokenizer assets"
            )
        cls.source_dir = Path(source)
        cls.reference = load_reference(cls.source_dir)
        cls.original = transformers.AutoTokenizer.from_pretrained(
            cls.source_dir, local_files_only=True
        )
        cls.original_bytes = dict(cls.reference.vocab)
        cls.original_bytes.update(
            {
                entry["id"]: entry["content"].encode("utf-8")
                for entry in cls.reference.tokenizer["added_tokens"]
            }
        )
        cls.byte_ids = {
            value[0]: tid
            for tid, value in cls.reference.vocab.items()
            if len(value) == 1
        }

        prototype = Path(__file__).resolve().parents[1]
        bundle = Path(
            os.environ.get(
                "MIXED_TOKENIZER_TEST_BUNDLE",
                prototype / "artifacts/t03/e2e/P6/trusted-bundle",
            )
        )
        # One deployment for the entire class, not one per matrix case.
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        deployment = build_tokenizer_deployment(
            bundle / "runtime/mixed_tokenizer.json",
            Path(cls.temporary.name) / "deployment",
        )
        cls.adapter = MixedVllmTokenizer(deployment)
        cls.runtime = cls.adapter.mixed
        cls.permutation = load_trusted_mapping(
            bundle / "trusted/byte_permutation.json",
            profile_id=cls.runtime.profile_id,
            artifact_digest=cls.runtime.artifact_digest,
            permutation_commitment=cls.runtime.permutation_commitment,
        )
        cls.prompts = [
            [],
            cls.original.encode("user\n你好\n", add_special_tokens=False),
            [248045, 248046],
        ]

    def _request(
        self,
        request_id,
        prompt,
        *,
        skip,
        spaces,
        kind=None,
        stop_id=None,
        include_stop=False,
    ):
        params = self.SamplingParams(
            temperature=0,
            max_tokens=256,
            skip_special_tokens=skip,
            spaces_between_special_tokens=spaces,
            stop=[],
            stop_token_ids=[] if stop_id is None else [stop_id],
            include_stop_str_in_output=include_stop,
            output_kind=self.RequestOutputKind.DELTA if kind is None else kind,
        )
        return self.EngineCoreRequest(
            request_id=request_id,
            external_req_id=request_id,
            prompt_token_ids=list(prompt),
            mm_features=None,
            sampling_params=params,
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
        )

    def _sequences(self):
        unicode_ids = [self.byte_ids[b] for b in "é中😀".encode()]
        added_ids = [tid for tid in sorted(self.runtime.added_ids) for _ in range(2)]
        mixed_ids = [
            self.byte_ids[97],
            248045,
            248046,
            248068,
            248069,
            self.byte_ids[98],
        ]
        return [unicode_ids, added_ids, mixed_ids]

    @staticmethod
    def _chunks(ids, width):
        return [ids[start : start + width] for start in range(0, len(ids), width)]

    def _visible(self, ids, skip, exclude_stop=False):
        ids = ids[:-1] if exclude_stop else ids
        return [tid for tid in ids if not skip or tid not in self.runtime.special_ids]

    def _assert_byte_lookup(self, carrier, visible_ids):
        mixed = carrier_to_bytes(carrier)
        self.assertEqual(
            mixed, b"".join(self.runtime.token_bytes(tid) for tid in visible_ids)
        )
        self.assertEqual(
            self.permutation.restore(mixed),
            b"".join(self.original_bytes[tid] for tid in visible_ids),
        )
        return mixed

    def test_fast_detokenizer_full_matrix_preserves_each_ID_and_byte(self):
        cases = steps = 0
        for skip in (False, True):
            for spaces in (False, True):
                for prompt in self.prompts:
                    for ids in self._sequences():
                        for width in (1, 3, len(ids)):
                            with self.subTest(
                                skip=skip,
                                spaces=spaces,
                                prompt=prompt,
                                width=width,
                                first_id=ids[0],
                            ):
                                request = self._request(
                                    "direct", prompt, skip=skip, spaces=spaces
                                )
                                original = self.IncrementalDetokenizer.from_new_request(
                                    self.original, request
                                )
                                mixed = self.IncrementalDetokenizer.from_new_request(
                                    self.adapter, request
                                )
                                self.assertIsInstance(
                                    original, self.FastIncrementalDetokenizer
                                )
                                self.assertIsInstance(
                                    mixed, self.FastIncrementalDetokenizer
                                )
                                decoder = TrustedOutputDecoder(self.permutation)
                                original_text = restored = carrier = ""
                                accepted = []
                                chunks = self._chunks(ids, width)
                                for index, chunk in enumerate(chunks):
                                    final = index == len(chunks) - 1
                                    self.assertIsNone(
                                        original.update(chunk, stop_terminated=False)
                                    )
                                    self.assertIsNone(
                                        mixed.update(chunk, stop_terminated=False)
                                    )
                                    accepted.extend(chunk)
                                    original_text += original.get_next_output_text(
                                        final, delta=True
                                    )
                                    delta = mixed.get_next_output_text(
                                        final, delta=True
                                    )
                                    carrier += delta
                                    restored += decoder.feed_bytes(
                                        carrier_to_bytes(delta)
                                    )
                                    self.assertEqual(restored, original_text)
                                    self.assertEqual(
                                        original.output_token_ids, accepted
                                    )
                                    self.assertEqual(mixed.output_token_ids, accepted)
                                    self._assert_byte_lookup(
                                        carrier, self._visible(accepted, skip)
                                    )
                                    steps += 1
                                restored += decoder.finish()
                                self.assertEqual(restored, original_text)
                                self.assertEqual(
                                    restored,
                                    self.original.decode(ids, skip_special_tokens=skip),
                                )
                                cases += 1
        METRICS["fast_detokenizer_matrix_cases"] = cases
        METRICS["fast_detokenizer_update_steps"] = steps

    def test_stop_finish_excludes_text_but_retains_stop_ID(self):
        cases = 0
        body = [self.byte_ids[b] for b in "中".encode()] + [248068, 248069]
        for skip in (False, True):
            for spaces in (False, True):
                for prompt in self.prompts[:2]:
                    for stop_id in (self.byte_ids[33], 248046):
                        for include in (False, True):
                            with self.subTest(
                                skip=skip,
                                spaces=spaces,
                                prompt=prompt,
                                stop_id=stop_id,
                                include=include,
                            ):
                                request = self._request(
                                    "stop",
                                    prompt,
                                    skip=skip,
                                    spaces=spaces,
                                    stop_id=stop_id,
                                    include_stop=include,
                                )
                                original = self.IncrementalDetokenizer.from_new_request(
                                    self.original, request
                                )
                                mixed = self.IncrementalDetokenizer.from_new_request(
                                    self.adapter, request
                                )
                                for detokenizer in (original, mixed):
                                    # The simulated EngineCore has already decided STOP.
                                    # This checks output handling, not the sampler's stop decision.
                                    self.assertIsNone(
                                        detokenizer.update(
                                            body + [stop_id], stop_terminated=True
                                        )
                                    )
                                    self.assertEqual(
                                        detokenizer.output_token_ids, body + [stop_id]
                                    )
                                ids = self._visible(
                                    body + [stop_id], skip, exclude_stop=not include
                                )
                                raw = self._assert_byte_lookup(
                                    mixed.get_next_output_text(True, False), ids
                                )
                                restored = TrustedOutputDecoder(
                                    self.permutation
                                ).feed_bytes(raw, final=True)
                                self.assertEqual(
                                    restored, original.get_next_output_text(True, False)
                                )
                                self.assertEqual(
                                    restored,
                                    self.original.decode(
                                        ids, skip_special_tokens=False
                                    ),
                                )
                                cases += 1
        METRICS["fast_stop_flag_cases"] = cases

    def _processor_pair(self, request, interval=1):
        pair = [
            self.OutputProcessor(tokenizer, log_stats=False, stream_interval=interval)
            for tokenizer in (self.original, self.adapter)
        ]
        for processor in pair:
            processor.add_request(request, prompt=None)
            self.assertIsInstance(
                processor.request_states[request.request_id].detokenizer,
                self.FastIncrementalDetokenizer,
            )
        return pair

    def _processor_output(self, processor, request_id, chunk, final, stop_id=None):
        reason = (
            (
                self.FinishReason.STOP
                if stop_id is not None
                else self.FinishReason.LENGTH
            )
            if final
            else None
        )
        event = self.EngineCoreOutput(
            request_id=request_id,
            new_token_ids=list(chunk),
            finish_reason=reason,
            stop_reason=stop_id if final else None,
        )
        result = processor.process_outputs([event])
        self.assertEqual(result.reqs_to_abort, [])
        self.assertEqual(processor.has_request(request_id), not final)
        return result.request_outputs

    def _compare_processor_run(
        self,
        prompt,
        ids,
        *,
        skip,
        spaces,
        kind,
        interval,
        width,
        stop_id=None,
        include_stop=False,
    ):
        request = self._request(
            "processor",
            prompt,
            skip=skip,
            spaces=spaces,
            kind=kind,
            stop_id=stop_id,
            include_stop=include_stop,
        )
        original, mixed = self._processor_pair(request, interval)
        chunks = self._chunks(ids, width)
        emitted_ids, accepted = [], []
        emitted_carrier = original_text = ""
        decoder = TrustedOutputDecoder(self.permutation)
        restored = ""
        emissions = 0
        for index, chunk in enumerate(chunks):
            final = index == len(chunks) - 1
            accepted.extend(chunk)
            outputs = [
                self._processor_output(
                    processor, request.request_id, chunk, final, stop_id
                )
                for processor in (original, mixed)
            ]
            self.assertEqual(len(outputs[0]), len(outputs[1]))
            for original_output, mixed_output in zip(*outputs, strict=True):
                self.assertEqual(original_output.finished, final)
                self.assertEqual(mixed_output.finished, final)
                self.assertEqual(original_output.prompt_token_ids, prompt)
                self.assertEqual(mixed_output.prompt_token_ids, prompt)
                left, right = original_output.outputs[0], mixed_output.outputs[0]
                self.assertEqual(left.token_ids, right.token_ids)
                self.assertEqual(left.finish_reason, right.finish_reason)
                self.assertEqual(left.stop_reason, right.stop_reason)
                if final:
                    self.assertEqual(
                        right.finish_reason, "stop" if stop_id is not None else "length"
                    )
                    self.assertEqual(right.stop_reason, stop_id)
                if kind == self.RequestOutputKind.DELTA:
                    emitted_ids.extend(right.token_ids)
                    emitted_carrier += right.text
                    original_text += left.text
                    restored += decoder.feed_bytes(carrier_to_bytes(right.text))
                else:
                    emitted_ids = list(right.token_ids)
                    emitted_carrier = right.text
                    original_text = left.text
                    # A fresh trusted incremental decoder verifies a cumulative
                    # prefix without prematurely flushing an incomplete character.
                    decoder = TrustedOutputDecoder(self.permutation)
                    restored = decoder.feed_bytes(carrier_to_bytes(right.text))
                self.assertEqual(emitted_ids, accepted)
                visible = self._visible(
                    accepted,
                    skip,
                    exclude_stop=final and stop_id is not None and not include_stop,
                )
                self._assert_byte_lookup(emitted_carrier, visible)
                self.assertEqual(restored, original_text)
                emissions += 1
        restored += decoder.finish()
        visible = self._visible(
            ids, skip, exclude_stop=stop_id is not None and not include_stop
        )
        self.assertEqual(emitted_ids, ids)
        self.assertEqual(restored, original_text)
        self.assertEqual(
            restored, self.original.decode(visible, skip_special_tokens=False)
        )
        self.assertEqual(original.get_num_unfinished_requests(), 0)
        self.assertEqual(mixed.get_num_unfinished_requests(), 0)
        return emissions

    def test_output_processor_delta_cumulative_final_and_coalescing(self):
        cases = emissions = 0
        for kind in (
            self.RequestOutputKind.DELTA,
            self.RequestOutputKind.CUMULATIVE,
            self.RequestOutputKind.FINAL_ONLY,
        ):
            for interval in (1, 3):
                for skip in (False, True):
                    for spaces in (False, True):
                        for prompt in self.prompts[:2]:
                            for ids in self._sequences()[:2]:
                                for width in (1, 3):
                                    with self.subTest(
                                        kind=kind,
                                        interval=interval,
                                        skip=skip,
                                        spaces=spaces,
                                        prompt=prompt,
                                        width=width,
                                        first_id=ids[0],
                                    ):
                                        emissions += self._compare_processor_run(
                                            prompt,
                                            ids,
                                            skip=skip,
                                            spaces=spaces,
                                            kind=kind,
                                            interval=interval,
                                            width=width,
                                        )
                                        cases += 1
        METRICS["output_processor_matrix_cases"] = cases
        METRICS["output_processor_emissions"] = emissions

    def test_output_processor_stop_delivery(self):
        cases = 0
        body = [self.byte_ids[b] for b in "é".encode()] + [248068, 248069]
        for kind in (self.RequestOutputKind.DELTA, self.RequestOutputKind.FINAL_ONLY):
            for interval in (1, 3):
                for skip in (False, True):
                    for spaces in (False, True):
                        for include in (False, True):
                            for stop_id in (self.byte_ids[33], 248046):
                                with self.subTest(
                                    kind=kind,
                                    interval=interval,
                                    skip=skip,
                                    spaces=spaces,
                                    include=include,
                                    stop_id=stop_id,
                                ):
                                    self._compare_processor_run(
                                        self.prompts[1],
                                        body + [stop_id],
                                        skip=skip,
                                        spaces=spaces,
                                        kind=kind,
                                        interval=interval,
                                        width=2,
                                        stop_id=stop_id,
                                        include_stop=include,
                                    )
                                    cases += 1
        METRICS["output_processor_stop_cases"] = cases

    def test_output_processor_final_does_not_flush_original_half_character(self):
        cases = 0
        for skip in (False, True):
            for spaces in (False, True):
                for raw in (b"\xc3", b"\xe4\xb8", b"\xf0\x9f"):
                    with self.subTest(skip=skip, spaces=spaces, raw=raw):
                        request = self._request(
                            "partial", self.prompts[1], skip=skip, spaces=spaces
                        )
                        original, mixed = self._processor_pair(request)
                        ids = [self.byte_ids[value] for value in raw]
                        original_output = self._processor_output(
                            original, "partial", ids, True
                        )[0].outputs[0]
                        mixed_output = self._processor_output(
                            mixed, "partial", ids, True
                        )[0].outputs[0]
                        self.assertEqual(original_output.token_ids, ids)
                        self.assertEqual(mixed_output.token_ids, ids)
                        self.assertEqual(original_output.text, "")
                        encoded = self._assert_byte_lookup(mixed_output.text, ids)
                        decoder = TrustedOutputDecoder(self.permutation)
                        self.assertEqual(decoder.feed_bytes(encoded), "")
                        self.assertEqual(decoder.finish(), "\ufffd")
                        self.assertEqual(
                            self.original.decode(ids, skip_special_tokens=skip),
                            "\ufffd",
                        )
                        cases += 1
        METRICS["output_processor_incomplete_final_UTF8_cases"] = cases

    def test_output_processor_request_local_UTF8_state_and_cleanup(self):
        # A's first byte must not consume B's ASCII output or vice versa.
        pair = [
            self.OutputProcessor(tokenizer, log_stats=False)
            for tokenizer in (self.original, self.adapter)
        ]
        for name in ("A", "B"):
            request = self._request(name, self.prompts[1], skip=False, spaces=False)
            for processor in pair:
                processor.add_request(request, prompt=None)
        decoders = {name: TrustedOutputDecoder(self.permutation) for name in ("A", "B")}
        original_text = {"A": "", "B": ""}
        restored = {"A": "", "B": ""}
        traces = [
            ("A", self.byte_ids[0xC3], False),
            ("B", self.byte_ids[ord("x")], True),
            ("A", self.byte_ids[0xA9], True),
        ]
        for name, token_id, final in traces:
            left, right = [
                self._processor_output(processor, name, [token_id], final)[0].outputs[0]
                for processor in pair
            ]
            self.assertEqual(left.token_ids, [token_id])
            self.assertEqual(right.token_ids, [token_id])
            raw = self._assert_byte_lookup(right.text, [token_id])
            original_text[name] += left.text
            restored[name] += decoders[name].feed_bytes(raw, final=final)
            self.assertEqual(restored[name], original_text[name])
        self.assertEqual(restored, {"A": "é", "B": "x"})
        for processor in pair:
            self.assertEqual(processor.get_num_unfinished_requests(), 0)
            late = processor.process_outputs(
                [
                    self.EngineCoreOutput(
                        request_id="A", new_token_ids=[self.byte_ids[97]]
                    )
                ]
            )
            self.assertEqual(late.request_outputs, [])
        METRICS["output_processor_interleaved_requests"] = 2


if __name__ == "__main__":
    unittest.main()
