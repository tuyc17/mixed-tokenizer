"""Offline fake-JSON/SSE integration of native-ID P5/client migration.

Only HTTP bytes are fake.  Token IDs, native tokenizers, stock vLLM
 detokenizers, mixed runtime artifacts and inverse-byte audit maps are real.
No model, sampler, HTTP listener, hidden-reasoning response, or mock tokenizer
is used.  Missing required metadata is a hard failure, never an empty-ID pass.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "*"
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")

import run_features_e2e as driver
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.client import TrustedInferenceClient
from mixed_tokenizer.frontend import TrustedNativeOutputDecoder
from mixed_tokenizer.p5_text import load_p5_text_manifest
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import bytes_to_carrier, carrier_to_bytes
from mixed_tokenizer.trusted_stop import stop_from_carrier, stop_to_carrier
from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.detokenizer import IncrementalDetokenizer

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
QWEN_SOURCE = ROOT / "artifacts/t03/source-qwen38-27b"
LEGACY_BUNDLE = ROOT / "artifacts/t03/e2e/P6/trusted-bundle"


class NativeOutputMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.manifest = load_p5_text_manifest(driver.DEFAULT_P5_MANIFEST)
        cls.profiles = {
            "qwen": cls.manifest.by_canonical("qwen38-27b-current"),
            "kimi": cls.manifest.by_alias("kimi3"),
        }
        cls.qwen_bound = driver.build_profile_parser_bindings(cls.profiles["qwen"])
        cls.tokenizers = {
            "qwen": driver.native_tokenizer(
                cls.qwen_bound.reference, cls.qwen_bound.chat_template
            ),
            "kimi": KimiTikTokenTokenizer.from_pretrained(
                cls.profiles["kimi"].source_dir,
                trust_remote_code=True,
                local_files_only=True,
            ),
        }
        cls.runtimes = {}
        cls.mappings = {}
        for name, profile in cls.profiles.items():
            runtime = MixedTokenizer.from_file(profile.runtime_artifact)
            cls.runtimes[name] = runtime
            cls.mappings[name] = load_trusted_mapping(
                profile.trusted_map,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
        reference = load_reference(QWEN_SOURCE)
        cls.byte_ids = {
            "qwen": {
                value[0]: token_id
                for token_id, value in reference.vocab.items()
                if len(value) == 1
            },
            "kimi": {
                value[0]: token_id
                for token_id, value in enumerate(
                    cls.tokenizers["kimi"].native_token_bytes
                )
                if len(value) == 1
            },
        }
        cls.special_ids = {
            "qwen": [248045, 248046],
            "kimi": [
                cls.tokenizers["kimi"].convert_tokens_to_ids("[BOS]"),
                cls.tokenizers["kimi"].convert_tokens_to_ids("[EOS]"),
            ],
        }

    def _payload(self, stream=False, **overrides):
        return {
            "model": "mixed-tiny",
            "prompt": "prompt",
            "max_tokens": 64,
            "return_token_ids": True,
            "stream": stream,
            **overrides,
        }

    def _prompt_ids(self, profile):
        return self.tokenizers[profile].encode("prefix", add_special_tokens=False)

    def _carrier(self, profile, token_ids):
        return bytes_to_carrier(
            b"".join(self.runtimes[profile].token_bytes(token) for token in token_ids)
        )

    def _plain(self, profile, token_ids, *, visible_ids=None, finish="length", **request):
        visible_ids = token_ids if visible_ids is None else visible_ids
        payload = self._payload(False, **request)
        body = {
            "id": f"plain-{profile}",
            "choices": [
                {
                    "index": 0,
                    "text": self._carrier(profile, visible_ids),
                    "token_ids": list(token_ids),
                    "prompt_token_ids": self._prompt_ids(profile),
                    "finish_reason": finish,
                    "stop_reason": "STOP" if request.get("stop") else None,
                }
            ],
        }
        return driver._normalize_nonstream_completion(body, payload)

    def _stream(
        self,
        profile,
        chunks,
        *,
        visible_frames=None,
        finish="length",
        stop_reason=None,
        **request,
    ):
        payload = self._payload(True, **request)
        states = {}
        for index, token_ids in enumerate(chunks):
            final = index == len(chunks) - 1
            text = (
                self._carrier(profile, token_ids)
                if visible_frames is None
                else visible_frames[index]
            )
            choice = {
                "index": 0,
                "text": text,
                "token_ids": list(token_ids),
                "finish_reason": finish if final else None,
                "stop_reason": stop_reason if final else None,
            }
            if index == 0:
                choice["prompt_token_ids"] = self._prompt_ids(profile)
            event = {"id": f"stream-{profile}", "choices": [choice]}
            driver._record_completion_choice(states, choice, event)
        return driver._finalize_completion_result(
            f"stream-{profile}", payload, states, stream=True
        )

    def _restore(self, result, profile, **kwargs):
        return driver._restore_native_result(
            result,
            self.tokenizers[profile],
            self.runtimes[profile],
            self.mappings[profile],
            **kwargs,
        )

    def _stock_display(self, result, profile):
        decoder = IncrementalDetokenizer.from_new_request(
            self.tokenizers[profile],
            EngineCoreRequest(
                request_id="stock",
                prompt_token_ids=result["prompt_ids"],
                mm_features=None,
                sampling_params=driver._native_sampling_params(result),
                pooling_params=None,
                arrival_time=0.0,
                lora_request=None,
                cache_salt=None,
                data_parallel_rank=None,
            ),
        )
        decoder.update(result["ids"], result["finish_reason"] == "stop")
        return decoder.get_next_output_text(True, False)

    def test_01_default_display_nonstream_sse_and_final_empty(self):
        for profile, tokenizer in self.tokenizers.items():
            ids = tokenizer.encode("A中😀B", add_special_tokens=False)
            plain = self._plain(profile, ids)
            streamed = self._stream(profile, [ids[:1], ids[1:], []])
            with self.subTest(profile=profile):
                self.assertNotIn("skip_special_tokens", plain["request"])
                self.assertNotIn("spaces_between_special_tokens", plain["request"])
                self.assertEqual(self._restore(plain, profile), "A中😀B")
                self.assertEqual(self._restore(streamed, profile), "A中😀B")
                self.assertEqual(plain["native_text"], streamed["native_text"])
                self.assertEqual(streamed["events"][-1]["text"], "")
                self.assertEqual(streamed["events"][-1]["token_ids"], [])
                self.assertEqual(streamed["prompt_ids"], plain["prompt_ids"])
                self.assertEqual(
                    plain["restoration_audit"]["contract"],
                    "stock_display_projection_raw_equality_not_applicable",
                )
                self.assertIsNone(
                    plain["restoration_audit"]["raw_equals_visible"]
                )

    def test_02_special_adjacency_skip_spaces_and_stock_parity(self):
        for profile, tokenizer in self.tokenizers.items():
            normal = tokenizer.encode("A", add_special_tokens=False)
            normal += tokenizer.encode("B", add_special_tokens=False)
            ids = normal[:1] + self.special_ids[profile] + normal[1:]
            for skip in (False, True):
                for spaces in (False, True):
                    visible = normal if skip else ids
                    plain = self._plain(
                        profile,
                        ids,
                        visible_ids=visible,
                        skip_special_tokens=skip,
                        spaces_between_special_tokens=spaces,
                    )
                    chunks = [[token] for token in ids] + [[]]
                    frames = (
                        None
                        if not skip
                        else [self._carrier(profile, visible)]
                        + [""] * (len(chunks) - 1)
                    )
                    streamed = self._stream(
                        profile,
                        chunks,
                        visible_frames=frames,
                        skip_special_tokens=skip,
                        spaces_between_special_tokens=spaces,
                    )
                    with self.subTest(profile=profile, skip=skip, spaces=spaces):
                        expected = self._stock_display(plain, profile)
                        self.assertEqual(self._restore(plain, profile), expected)
                        self.assertEqual(self._restore(streamed, profile), expected)
                        contract = plain["restoration_audit"]["contract"]
                        if skip:
                            self.assertIn("not_applicable", contract)
                        else:
                            self.assertIn("raw_equality", contract)

    def test_03_stop_eos_and_incomplete_utf8_projection_contracts(self):
        for profile, tokenizer in self.tokenizers.items():
            stop_ids = tokenizer.encode("leftSTOP", add_special_tokens=False)
            self.assertGreaterEqual(len(stop_ids), 2)
            visible_stop_ids = [self.byte_ids[profile][byte] for byte in b"left"]
            for include in (False, True):
                plain = self._plain(
                    profile,
                    stop_ids,
                    visible_ids=visible_stop_ids if not include else stop_ids,
                    finish="stop",
                    stop="STOP",
                    skip_special_tokens=False,
                    include_stop_str_in_output=include,
                )
                frames = [
                    self._carrier(profile, visible_stop_ids if not include else stop_ids),
                    "",
                ]
                midpoint = min(max(1, len(stop_ids) // 2), len(stop_ids) - 1)
                streamed = self._stream(
                    profile,
                    [stop_ids[:midpoint], stop_ids[midpoint:]],
                    visible_frames=frames,
                    finish="stop",
                    stop_reason="STOP",
                    stop="STOP",
                    skip_special_tokens=False,
                    include_stop_str_in_output=include,
                )
                with self.subTest(profile=profile, stop_include=include):
                    expected = "leftSTOP" if include else "left"
                    self.assertEqual(self._restore(plain, profile), expected)
                    self.assertEqual(self._restore(streamed, profile), expected)
                    self.assertIn("stop_projection", plain["restoration_audit"]["contract"])
            eos = self.special_ids[profile][1]
            body = tokenizer.encode("done", add_special_tokens=False)
            plain = self._plain(
                profile,
                body + [eos],
                visible_ids=body,
                finish="stop",
                stop_token_ids=[eos],
                skip_special_tokens=False,
            )
            streamed = self._stream(
                profile,
                [body, [eos]],
                visible_frames=[self._carrier(profile, body), ""],
                finish="stop",
                stop_token_ids=[eos],
                skip_special_tokens=False,
            )
            with self.subTest(profile=profile, eos=eos):
                self.assertEqual(self._restore(plain, profile, excluded_ids=[eos]), "done")
                self.assertEqual(self._restore(streamed, profile, excluded_ids=[eos]), "done")
                self.assertIn(eos, plain["ids"])
            streamed_final_empty = self._stream(
                profile,
                [body, [eos], [], []],
                visible_frames=[self._carrier(profile, body), "", "", ""],
                finish="stop",
                stop_token_ids=[eos],
                skip_special_tokens=False,
            )
            with self.subTest(profile=profile, eos=eos, final_empty=True):
                self.assertEqual(
                    self._restore(streamed_final_empty, profile, excluded_ids=[eos]),
                    "done",
                )
                self.assertEqual(streamed_final_empty["events"][-1]["token_ids"], [])
            incomplete = [self.byte_ids[profile][0xC3]]
            plain = self._plain(
                profile, incomplete, visible_ids=[], skip_special_tokens=False
            )
            streamed = self._stream(
                profile,
                [incomplete, []],
                visible_frames=["", ""],
                skip_special_tokens=False,
            )
            with self.subTest(profile=profile, incomplete=True):
                self.assertEqual(self._restore(plain, profile), "")
                self.assertEqual(self._restore(streamed, profile), "")
                self.assertEqual(
                    plain["restoration_audit"]["contract"],
                    "visible_complete_prefix_of_final_incomplete_utf8",
                )
                self.assertIsNone(plain["restoration_audit"]["raw_equals_visible"])

    def test_04_missing_metadata_and_final_events_fail(self):
        ids = self.tokenizers["qwen"].encode("x", add_special_tokens=False)
        payload = self._payload(False)
        base_choice = {
            "index": 0,
            "text": self._carrier("qwen", ids),
            "token_ids": ids,
            "prompt_token_ids": [],
            "finish_reason": "length",
        }
        for field in ("token_ids", "prompt_token_ids"):
            choice = dict(base_choice)
            choice.pop(field)
            with self.subTest(missing=field), self.assertRaises(AssertionError):
                driver._normalize_nonstream_completion(
                    {"id": "bad", "choices": [choice]}, payload
                )
        choice = dict(base_choice, token_ids=None)
        with self.assertRaises(AssertionError):
            driver._normalize_nonstream_completion(
                {"id": "bad", "choices": [choice]}, payload
            )
        missing_delta_ids = dict(base_choice, finish_reason=None)
        missing_delta_ids.pop("token_ids")
        with self.assertRaises(AssertionError):
            driver._record_completion_choice(
                {}, missing_delta_ids, {"choices": [missing_delta_ids]}
            )
        states = {}
        first = dict(base_choice, prompt_token_ids=None, finish_reason=None)
        with self.assertRaisesRegex(AssertionError, "first.*prompt_token_ids"):
            driver._record_completion_choice(states, first, {"choices": [first]})
        # A later prompt-ID field must not legalize the missing first-SSE metadata.
        self.assertEqual(states[0]["events"], [])
        missing_final_states = {}
        first_valid = dict(base_choice, finish_reason=None)
        driver._record_completion_choice(
            missing_final_states, first_valid, {"choices": [first_valid]}
        )
        with self.assertRaisesRegex(AssertionError, "final event"):
            driver._finalize_completion_result(
                "bad", self._payload(True), missing_final_states, stream=True
            )

    def test_05_async_fake_json_sse_retains_all_metadata(self):
        ids = self.tokenizers["qwen"].encode("async😀", add_special_tokens=False)
        plain = self._plain("qwen", ids)
        chunks = [ids[:1], ids[1:], []]
        streamed = self._stream("qwen", chunks, finish="stop", stop_reason=7)

        def handler(request):
            payload = json.loads(request.content)
            if not payload["stream"]:
                body = {
                    "id": plain["id"],
                    "prompt_token_ids": plain["prompt_ids"],
                    "choices": [{
                        "index": 0,
                        "text": plain["text"],
                        "token_ids": plain["ids"],
                        "finish_reason": plain["finish_reason"],
                    }],
                }
                return httpx.Response(200, json=body)
            lines = []
            for event in streamed["events"]:
                lines.append("data: " + json.dumps({
                    "id": streamed["id"],
                    "choices": [{
                        "index": 0,
                        "text": event["text"],
                        "token_ids": event["token_ids"],
                        "prompt_token_ids": event["prompt_token_ids"],
                        "finish_reason": event["finish_reason"],
                        "stop_reason": event["stop_reason"],
                    }],
                }) + "\n\n")
            lines.append("data: [DONE]\n\n")
            return httpx.Response(200, content="".join(lines).encode())

        async def exercise():
            async with httpx.AsyncClient(
                base_url="http://test", transport=httpx.MockTransport(handler)
            ) as client:
                nonstream = await driver.async_completion(client, "envelope")
                stream = await driver.async_completion(client, "envelope", stream=True)
                return nonstream, stream

        import asyncio
        nonstream, stream = asyncio.run(exercise())
        self.assertEqual(nonstream["ids"], ids)
        self.assertEqual(nonstream["prompt_ids"], self._prompt_ids("qwen"))
        self.assertEqual(stream["delta_ids"], chunks)
        self.assertEqual(stream["frames"], streamed["frames"])
        self.assertEqual(stream["prompt_ids"], self._prompt_ids("qwen"))
        self.assertEqual(stream["finish_reason"], "stop")
        self.assertEqual(stream["stop_reason"], 7)
        self.assertEqual(stream["events"][-1]["token_ids"], [])

    def test_06_interleaved_choices_keep_native_state_isolated(self):
        left = [self.byte_ids["qwen"][0xC3]]
        right = [self.byte_ids["qwen"][ord("x")]]
        right_final = [self.byte_ids["qwen"][0xA9]]
        events = [
            [
                {"index": 0, "text": self._carrier("qwen", left), "token_ids": left, "prompt_token_ids": [1], "finish_reason": None},
                {"index": 1, "text": self._carrier("qwen", right), "token_ids": right, "prompt_token_ids": [2], "finish_reason": None},
            ],
            [
                {"index": 0, "text": "", "token_ids": [], "finish_reason": None},
                {"index": 1, "text": "", "token_ids": [], "finish_reason": "length"},
            ],
            [
                {"index": 0, "text": self._carrier("qwen", right_final), "token_ids": right_final, "finish_reason": "length"},
            ],
        ]
        states = {}
        for choices in events:
            event = {"id": "multi", "choices": choices}
            for choice in choices:
                driver._record_completion_choice(states, choice, event)
        result = driver._finalize_completion_result(
            "multi", self._payload(True), states, stream=True
        )
        driver._attach_native_display(result, self.tokenizers["qwen"])
        by_index = {choice["index"]: choice for choice in result["choices"]}
        self.assertEqual(by_index[0]["native_text"], "é")
        self.assertEqual(by_index[1]["native_text"], "x")
        self.assertEqual(result["native_text"], "é")
        self.assertEqual(len(by_index[0]["events"]), 3)
        self.assertEqual(len(by_index[1]["events"]), 2)

    def test_07_profile_bound_factory_uses_full_kimi_adapter(self):
        qwen = driver._native_output_tokenizer(self.profiles["qwen"], self.qwen_bound)
        kimi = driver._native_output_tokenizer(self.profiles["kimi"])
        self.assertIsInstance(kimi, KimiTikTokenTokenizer)
        self.assertIs(type(qwen), type(self.tokenizers["qwen"]))
        self.assertEqual(kimi.decode(kimi.encode("factory😀", add_special_tokens=False)), "factory😀")

    def test_08_legacy_client_fake_json_sse_uses_real_native_ids(self):
        client = TrustedInferenceClient(
            QWEN_SOURCE,
            LEGACY_BUNDLE / "runtime/mixed_tokenizer.json",
            LEGACY_BUNDLE / "trusted/byte_permutation.json",
            base_url="http://test",
        )
        ids = self.tokenizers["qwen"].encode("client😀", add_special_tokens=False)
        prompt = [11, 12]
        carrier = self._carrier("qwen", ids)
        body = json.dumps({
            "id": "client-plain",
            "choices": [{
                "index": 0,
                "text": carrier,
                "token_ids": ids,
                "prompt_token_ids": prompt,
                "finish_reason": "length",
            }],
        }).encode()
        chunks = [ids[:1], ids[1:], []]
        lines = []
        for index, chunk in enumerate(chunks):
            final = index == len(chunks) - 1
            lines.append(b"data: " + json.dumps({
                "id": "client-stream",
                "choices": [{
                    "index": 0,
                    "text": self._carrier("qwen", chunk),
                    "token_ids": chunk,
                    "prompt_token_ids": prompt if index == 0 else None,
                    "finish_reason": "length" if final else None,
                }],
            }).encode() + b"\n\n")
        lines.append(b"data: [DONE]\n\n")
        eos = self.special_ids["qwen"][1]
        done_ids = self.tokenizers["qwen"].encode("done", add_special_tokens=False)
        eos_lines = []
        for index, chunk in enumerate([done_ids, [eos], [], []]):
            final = index == 3
            eos_lines.append(b"data: " + json.dumps({
                "id": "client-stream-eos",
                "choices": [{
                    "index": 0,
                    "text": self._carrier("qwen", chunk) if index == 0 else "",
                    "token_ids": chunk,
                    "prompt_token_ids": prompt if index == 0 else None,
                    "finish_reason": "stop" if final else None,
                }],
            }).encode() + b"\n\n")
        eos_lines.append(b"data: [DONE]\n\n")

        class Response(io.BytesIO):
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        observed = []
        responses = [
            Response(body),
            Response(b"".join(lines)),
            Response(b"".join(eos_lines)),
        ]
        def fake_urlopen(request, timeout):
            observed.append(json.loads(request.data))
            return responses.pop(0)

        with patch("mixed_tokenizer.client.urllib.request.urlopen", fake_urlopen):
            plain_parts = list(client.generate(text="hello", stream=False))
            stream_parts = list(client.generate(text="hello", stream=True))
            eos_stream_parts = list(client.generate(text="hello", stream=True))
        self.assertEqual(plain_parts, ["client😀"])
        self.assertEqual("".join(stream_parts), "client😀")
        self.assertEqual(stream_parts[-1], "")
        self.assertEqual("".join(eos_stream_parts), "done")
        self.assertEqual(eos_stream_parts[-1], "")
        self.assertTrue(all(item["return_token_ids"] is True for item in observed))

    def test_09_client_reexports_legacy_output_decoder(self):
        from mixed_tokenizer.client import TrustedOutputDecoder as client_decoder
        from mixed_tokenizer.frontend import TrustedOutputDecoder as frontend_decoder

        self.assertIs(client_decoder, frontend_decoder)


    def test_10_qwen36_capture_string_stop_terminal_replay(self):
        # Real Qwen36 F4 capture: the penultimate token displays " ral" and
        # the final token displays ".a".  String-stop replay must not drop
        # that final token before the stock detokenizer can match " ral.a".
        tokenizer = driver._native_output_tokenizer(
            self.manifest.by_alias("qwen36")
        )
        prompt_ids = [
            50, 15, 24268, 55792, 15170, 21059, 220,
            22, 69, 18, 16, 66, 24, 13,
        ]
        token_ids = [57273, 247882, 105619, 121699, 196329, 47166]
        stops = ["S2_DECOY_NEVER_MATCH_9c31", " ral.a"]
        visible = "corr節約科院亿元人民币"

        def payload(stream, include, **overrides):
            return self._payload(
                stream,
                max_tokens=24,
                seed=23,
                ignore_eos=True,
                skip_special_tokens=False,
                include_stop_str_in_output=include,
                **overrides,
            )

        def attach_nonstream(include):
            expected = visible + (" ral.a" if include else "")
            body = {
                "id": "qwen36-capture-nonstream",
                "choices": [{
                    "index": 0,
                    "text": expected,
                    "token_ids": token_ids,
                    "prompt_token_ids": prompt_ids,
                    "finish_reason": "stop",
                    "stop_reason": " ral.a",
                }],
            }
            result = driver._normalize_nonstream_completion(
                body, payload(False, include, stop=stops)
            )
            driver._attach_native_display(result, tokenizer)
            self.assertEqual(result["native_text"], expected)
            self.assertEqual(result["native_text"], result["text"])
            self.assertEqual(result["native_frames"], [expected])

        def attach_stream(
            chunks, include, *, stop_reason=" ral.a", expected_text=None, **request
        ):
            states = {}
            for index, chunk in enumerate(chunks):
                final = index == len(chunks) - 1
                choice = {
                    "index": 0,
                    "text": "",
                    "token_ids": chunk,
                    "prompt_token_ids": prompt_ids if index == 0 else None,
                    "finish_reason": "stop" if final else None,
                    "stop_reason": stop_reason if final else None,
                }
                driver._record_completion_choice(
                    states, choice, {"id": "qwen36-capture-sse", "choices": [choice]}
                )
            result = driver._finalize_completion_result(
                "qwen36-capture-sse", payload(True, include, **request),
                states, stream=True,
            )
            driver._attach_native_display(result, tokenizer)
            if expected_text is None:
                expected_text = visible + (" ral.a" if include else "")
            self.assertEqual(result["native_text"], expected_text)
            self.assertEqual(len(result["native_frames"]), len(chunks))
            self.assertEqual(result["ids"], [i for chunk in chunks for i in chunk])
            return result

        for include in (False, True):
            with self.subTest(shape="nonstream", include=include):
                attach_nonstream(include)
            with self.subTest(shape="sse", include=include):
                attach_stream([[i] for i in token_ids], include, stop=stops)
            with self.subTest(shape="final-empty-string", include=include):
                result = attach_stream(
                    [[i] for i in token_ids] + [[]], include, stop=stops
                )
                self.assertEqual(result["events"][-2]["stop_reason"], None)
                self.assertEqual(result["events"][-1]["stop_reason"], " ral.a")
                self.assertEqual(result["native_frames"][-1], "")

        # An integer stop-token reason remains token-terminated when the final
        # finish arrives in an empty SSE event.  Global False would expose EOS.
        eos = 248046
        self.assertEqual(tokenizer.convert_ids_to_tokens([eos]), ["<|im_end|>"])
        stop_token_expected = tokenizer.decode(token_ids, skip_special_tokens=False)
        self.assertEqual(stop_token_expected, visible + " ral.authenticate")
        with self.subTest(shape="final-empty-stop-token", stop_reason=eos):
            result = attach_stream(
                [token_ids, [eos], []], False,
                stop_reason=eos, stop_token_ids=[eos],
                expected_text=stop_token_expected,
            )
            self.assertEqual(result["native_text"], stop_token_expected)
            self.assertEqual(result["native_frames"][-1], "")


    def test_f4_stop_reason_inverse_and_audit_contract(self):
        profile = self.profiles["qwen"]
        mapping = self.mappings["qwen"]
        native_stop = "corr節約"
        carrier = stop_to_carrier(native_stop, mapping)
        map_sha = hashlib.sha256(profile.trusted_map.read_bytes()).hexdigest()
        token_ids = self.tokenizers["qwen"].encode(native_stop, add_special_tokens=False)
        for include in (False, True):
            visible = token_ids if include else []
            plain = self._plain(
                "qwen", token_ids, visible_ids=visible, finish="stop",
                stop="placeholder", skip_special_tokens=False,
                include_stop_str_in_output=include,
            )
            plain["stop_reason"] = carrier
            plain["events"][-1]["stop_reason"] = carrier
            plain["choices"][0]["stop_reason"] = carrier
            plain["choices"][0]["events"][-1]["stop_reason"] = carrier
            expected = native_stop if include else ""
            self.assertEqual(self._restore(
                plain, "qwen", stop_override=[native_stop],
                stop_permutation_sha256=map_sha,
            ), expected)
            self.assertEqual(plain["stop_reason"], native_stop)
            self.assertEqual(plain["events"][-1]["stop_reason"], native_stop)
            self.assertEqual(plain["choices"][0]["stop_reason"], native_stop)
            self.assertEqual(plain["choices"][0]["events"][-1]["stop_reason"], native_stop)
            midpoint = min(max(1, len(token_ids) // 2), len(token_ids) - 1)
            streamed = self._stream(
                "qwen", [token_ids[:midpoint], token_ids[midpoint:]],
                visible_frames=[self._carrier("qwen", visible), ""], finish="stop",
                stop_reason=carrier, stop="placeholder", skip_special_tokens=False,
                include_stop_str_in_output=include,
            )
            self.assertEqual(self._restore(
                streamed, "qwen", stop_override=[native_stop],
                stop_permutation_sha256=map_sha,
            ), expected)
            self.assertEqual(streamed["stop_reason"], native_stop)
            self.assertEqual(streamed["events"][-1]["stop_reason"], native_stop)
            self.assertEqual(streamed["choices"][0]["events"][-1]["stop_reason"], native_stop)
            stream_audit = streamed["restoration_audit"]["stop_reason_restoration"]
            self.assertEqual(stream_audit["transport_stop_reason"], carrier)
            self.assertEqual(stream_audit["native_text"], native_stop)
            audit = plain["restoration_audit"]["stop_reason_restoration"]
            self.assertEqual(set(audit), {
                "schema", "applies", "transport_stop_reason", "carrier_bytes_hex",
                "permutation_table_sha256", "native_bytes_hex", "native_text",
            })
            self.assertEqual(audit["schema"], "scheme3-stop-reason-restoration-v1")
            self.assertTrue(audit["applies"])
            self.assertEqual(audit["transport_stop_reason"], carrier)
            carrier_bytes = carrier_to_bytes(carrier)
            native_bytes = mapping.restore(carrier_bytes)
            self.assertEqual(audit["carrier_bytes_hex"], carrier_bytes.hex())
            self.assertEqual(audit["permutation_table_sha256"], map_sha)
            self.assertEqual(audit["native_bytes_hex"], native_bytes.hex())
            self.assertEqual(audit["native_text"], native_bytes.decode("utf-8"))
            self.assertNotEqual(audit["transport_stop_reason"], audit["native_text"])
        for raw in (None, 17):
            plain = self._plain("qwen", [self.byte_ids["qwen"][65]], skip_special_tokens=False)
            plain["stop_reason"] = raw
            plain["events"][-1]["stop_reason"] = raw
            plain["choices"][0]["stop_reason"] = raw
            plain["choices"][0]["events"][-1]["stop_reason"] = raw
            self._restore(plain, "qwen", stop_override=[native_stop], stop_permutation_sha256=map_sha)
            self.assertEqual(plain["stop_reason"], raw)
            self.assertEqual(plain["events"][-1]["stop_reason"], raw)
            self.assertEqual(plain["choices"][0]["stop_reason"], raw)
            audit = plain["restoration_audit"]["stop_reason_restoration"]
            self.assertFalse(audit["applies"])
            self.assertEqual(audit["transport_stop_reason"], raw)
            self.assertTrue(all(audit[key] is None for key in (
                "carrier_bytes_hex", "permutation_table_sha256", "native_bytes_hex", "native_text"
            )))
        self.assertEqual(stop_from_carrier(stop_to_carrier([native_stop, "warning"], mapping), mapping), [native_stop, "warning"])
        with self.assertRaises(UnicodeDecodeError):
            stop_from_carrier(bytes_to_carrier(mapping.apply(b"\xff")), mapping)
        with self.assertRaises(ValueError):
            stop_from_carrier("ordinary warning, not carrier", mapping)

    def test_f4_owner_aggregator_independent_inverse_negatives(self):
        import aggregate_nine_model_acceptance as aggregator
        profile = self.profiles["qwen"]
        mapping = self.mappings["qwen"]
        map_sha = hashlib.sha256(profile.trusted_map.read_bytes()).hexdigest()
        native_stop = "corr節約"
        raw = stop_to_carrier(native_stop, mapping)
        carrier = carrier_to_bytes(raw)
        native = mapping.restore(carrier)
        audit = {
            "schema": "scheme3-stop-reason-restoration-v1", "applies": True,
            "transport_stop_reason": raw, "carrier_bytes_hex": carrier.hex(),
            "permutation_table_sha256": map_sha, "native_bytes_hex": native.hex(),
            "native_text": native_stop,
        }
        case = {
            "restoration_audit": {"stop_reason_restoration": copy.deepcopy(audit)},
            "stream_restoration_audit": {"stop_reason_restoration": copy.deepcopy(audit)},
        }
        transports = {
            side: {mode: {"stop_reason": native_stop} for mode in ("nonstream", "stream")}
            for side in ("native", "mixed")
        }
        validate = lambda c, t, path=profile.trusted_map, expected=map_sha: aggregator._validate_f4_stop_reason_restoration(
            c, t, path, expected, "negative-control"
        )
        validate(case, transports)
        wrong_map = self.profiles["kimi"].trusted_map
        with self.subTest(negative="wrong-map"), self.assertRaises(aggregator.AcceptanceError):
            validate(case, transports, wrong_map, None)
        tampered_case = copy.deepcopy(case)
        tampered_case["restoration_audit"]["stop_reason_restoration"]["native_text"] = "tampered"
        with self.subTest(negative="tampered-restored"), self.assertRaises(aggregator.AcceptanceError):
            validate(tampered_case, transports)
        tampered_transport = copy.deepcopy(transports)
        tampered_transport["mixed"]["stream"]["stop_reason"] = "tampered"
        with self.subTest(negative="tampered-transport"), self.assertRaises(aggregator.AcceptanceError):
            validate(case, tampered_transport)
        missing_raw = copy.deepcopy(case)
        missing_raw["restoration_audit"]["stop_reason_restoration"]["transport_stop_reason"] = ""
        with self.subTest(negative="missing-raw"), self.assertRaises(aggregator.AcceptanceError):
            validate(missing_raw, transports)
        invalid = copy.deepcopy(case)
        invalid_raw = bytes_to_carrier(mapping.apply(b"\xff"))
        for container in ("restoration_audit", "stream_restoration_audit"):
            entry = invalid[container]["stop_reason_restoration"]
            entry.update({
                "transport_stop_reason": invalid_raw,
                "carrier_bytes_hex": mapping.apply(b"\xff").hex(),
                "native_bytes_hex": "ff", "native_text": "",
            })
        with self.subTest(negative="invalid-utf8"), self.assertRaises(aggregator.AcceptanceError):
            validate(invalid, transports)


class NativeMixedParityV3Tests(unittest.TestCase):
    def setUp(self):
        def attach(result, tokenizer, *, stop_override=None):
            result["native_text"] = result["_stock_text"]
            result["native_frames"] = [result["_stock_text"]]
        def restore(result, tokenizer, runtime, mapping, **kwargs):
            result["restoration_audit"] = {"offline_parity_fixture": True}
            return result["_stock_text"]
        self.patches = [
            patch.object(driver, "_attach_native_display", side_effect=attach),
            patch.object(driver, "_restore_native_result", side_effect=restore),
            patch.object(driver, "carrier_to_bytes", side_effect=lambda text: text.encode()),
        ]
        for patcher in self.patches:
            patcher.start()
        self.handle = "mgram_" + "11" * 32
        self.byte_vocab = {101: b"A", 102: b"B", 8: b"<eos>", 900: b"R", 999: b"X"}

    def tearDown(self):
        for patcher in reversed(self.patches):
            patcher.stop()

    def result(self, side, stream, extensions, *, ids=None, stock="AB"):
        ids = list(ids or [101, 102, 8])
        request = {
            "prompt": "offline", "max_tokens": 4, "temperature": 0, "seed": 19,
            "ignore_eos": False, "skip_special_tokens": False,
            "return_token_ids": True, "stream": stream, **copy.deepcopy(extensions),
        }
        text = f"{side}:offline"
        event = {"token_ids": ids, "finish_reason": "stop", "stop_reason": None}
        return {
            "id": f"{side}-{stream}", "ids": ids, "prompt_ids": [1, 2],
            "text": text, "finish_reason": "stop", "stop_reason": None,
            "stream": stream, "request": request, "events": [event],
            "frames": [text], "_stock_text": stock,
        }

    def mask(self, output, governed=None, prefix=None):
        governed = list(output if governed is None else governed)
        steps = []
        for index, token in enumerate(governed + [None]):
            digest = hashlib.sha256(f"mask:{index}".encode()).hexdigest()
            step = {"index": index, "selected_token": token, "native_mask_sha256": digest, "mixed_mask_sha256": digest, "masks_equal": True}
            if token is not None:
                step.update(native_selected_allowed=True, mixed_selected_allowed=True, native_consumed=True, mixed_consumed=True)
            steps.append(step)
        prefix_record = None
        if prefix is not None:
            prefix_record = {
                "status": "PASS", "reason": "BODY_ONLY_GRAMMAR_ENABLE_IN_REASONING_FALSE",
                "token_ids": list(prefix),
                "token_ids_sha256": hashlib.sha256(driver.canonical_json(prefix)).hexdigest(),
                "native_mixed_equal": True,
            }
        return {
            "status": "PASS", "native_backend": "xgrammar", "mixed_backend": "xgrammar",
            "native_grammar_sha256": "22" * 32, "mixed_handle": self.handle,
            "mixed_envelope_file_sha256": "33" * 32,
            "mixed_envelope_declared_sha256": "11" * 32,
            "mixed_handle_digest_sha256": "11" * 32,
            "mixed_grammar_sha256": "44" * 32,
            "output_token_ids": list(output),
            "output_ids_sha256": hashlib.sha256(driver.canonical_json(output)).hexdigest(),
            "scope": "FULL_OUTPUT" if prefix is None else "REASONING_PREFIX_THEN_BODY",
            "governed_output_token_ids": governed,
            "governed_output_ids_sha256": hashlib.sha256(driver.canonical_json(governed)).hexdigest(),
            "reasoning_prefix": prefix_record, "steps": steps,
            "all_masks_equal": True, "all_real_tokens_consumed": True,
            "final_native_accepting": False, "final_mixed_accepting": False,
            "final_state_equal": True,
        }

    def build(self, *, mutate=None, ids=None, stock="AB", prefix=None, stats_mutation=None):
        ids = list(ids or [101, 102, 8])
        output = ids[:-1]
        native_ext = {"response_format": {"type": "json_object"}}
        mixed_ext = {"structured_outputs": {"serialized_grammar_handle": self.handle}}
        results = {
            "native": self.result("native", False, native_ext, ids=ids, stock=stock),
            "native_stream": self.result("native", True, native_ext, ids=ids, stock=stock),
            "mixed": self.result("mixed", False, mixed_ext, ids=ids, stock=stock),
            "mixed_stream": self.result("mixed", True, mixed_ext, ids=ids, stock=stock),
        }
        if mutate:
            mutate(results)
        stats = {"drafts": 1, "draft_tokens": 3, "accepted_tokens": 0, "rejected_tokens": 3}
        native_stats, mixed_stats = dict(stats), dict(stats)
        if stats_mutation:
            stats_mutation(native_stats, mixed_stats)
        mask = self.mask(output, governed=output[len(prefix or []):], prefix=prefix)
        return driver._build_native_mixed_case(
            **results, output_tokenizer=None, runtime=None, mapping=None,
            native_byte_vocab=self.byte_vocab, effective_eos=[8],
            semantic_validator=lambda text: {"valid": False, "diagnostic_only": True},
            mask_replay=mask, grammar_kind="json_object", mixed_handle=self.handle,
            native_allowed_extensions=sorted(native_ext), mixed_allowed_extensions=sorted(mixed_ext),
            native_stats=native_stats, mixed_stats=mixed_stats,
        )

    def test_semantic_invalid_and_real_accepted_zero_pass(self):
        case = self.build()
        self.assertEqual(case["status"], "PASS")
        self.assertEqual(len(case["parity"]["checks"]), 13)
        self.assertFalse(case["parity"]["semantic_diagnostics"]["mixed_nonstream"]["valid"])
        self.assertEqual(case["parity"]["speculative_stats"]["native"]["accepted_tokens"], 0)

    def test_intermediate_eos_is_never_silently_filtered(self):
        case = self.build(ids=[101, 8, 102, 8], stock="A<eos>B")
        transport = case["parity"]["mixed"]["nonstream"]
        self.assertEqual(transport["output_token_ids"], [101, 8, 102])
        self.assertEqual(transport["excluded_terminal_token_ids"], [8])
        self.assertEqual(transport["native_output_bytes_hex"], b"A<eos>B".hex())

    def test_reasoning_prefix_then_body_decomposition(self):
        case = self.build(ids=[900, 101, 102, 8], stock="RAB", prefix=[900])
        mask = case["parity"]["mask_replay"]
        self.assertEqual(mask["scope"], "REASONING_PREFIX_THEN_BODY")
        self.assertEqual(mask["governed_output_token_ids"], [101, 102])
        self.assertEqual(mask["reasoning_prefix"]["token_ids"] + mask["governed_output_token_ids"], [900, 101, 102])
        self.assertEqual(len(mask["steps"]), 3)

    def test_every_transport_mask_and_stats_mismatch_fails(self):
        variants = []
        variants.append(("full-id", lambda r: r["native_stream"].__setitem__("ids", [101, 999, 8])))
        variants.append(("finish", lambda r: r["native"].__setitem__("finish_reason", "length")))
        variants.append(("stop", lambda r: r["mixed_stream"].__setitem__("stop_reason", 8)))
        variants.append(("stock-text", lambda r: r["mixed"].__setitem__("_stock_text", "different")))
        variants.append(("common-option", lambda r: r["native_stream"]["request"].__setitem__("seed", 20)))
        variants.append(("unknown-extension", lambda r: r["mixed_stream"]["request"].__setitem__("unknown", True)))
        for name, mutation in variants:
            with self.subTest(negative=name):
                with self.assertRaises(AssertionError):
                    self.build(mutate=mutation)
        with self.subTest(negative="stats"):
            with self.assertRaises(AssertionError):
                self.build(stats_mutation=lambda native, mixed: mixed.update(accepted_tokens=1, rejected_tokens=2))
        with self.subTest(negative="prefix"):
            with self.assertRaises(AssertionError):
                self.build(ids=[900, 101, 102, 8], stock="RAB", prefix=[999])

    def test_backend_specific_grammar_envelopes_are_digest_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            declared = "11" * 32
            xgrammar = {"sha256": declared, "payload": {"grammar_json": {"type": "object"}}}
            handle = "mgram_" + declared
            (root / (handle + ".json")).write_text(json.dumps(xgrammar), encoding="utf-8")
            metadata = driver._mixed_grammar_differential_metadata(root, {"backend": "xgrammar", "handle": handle})
            self.assertEqual(metadata["mixed_envelope_declared_sha256"], declared)
            self.assertEqual(metadata["mixed_handle_digest_sha256"], declared)
            self.assertEqual(metadata["mixed_grammar_sha256"], hashlib.sha256(driver.canonical_json(xgrammar["payload"]["grammar_json"])).hexdigest())
            wrong = "mgram_" + "22" * 32
            (root / (wrong + ".json")).write_text(json.dumps(xgrammar), encoding="utf-8")
            with self.assertRaises(AssertionError):
                driver._mixed_grammar_differential_metadata(root, {"backend": "xgrammar", "handle": wrong})
            guidance = {"format": "llguidance-mixed-prepared-grammar-v1", "payload_sha256": "33" * 32, "grammar": {"symbols": []}}
            original = root / ("lgram_" + "44" * 32 + ".json")
            original.write_text(json.dumps(guidance), encoding="utf-8")
            file_digest = hashlib.sha256(original.read_bytes()).hexdigest()
            handle = "lgram_" + file_digest
            renamed = root / (handle + ".json")
            original.rename(renamed)
            metadata = driver._mixed_grammar_differential_metadata(root, {"backend": "guidance", "handle": handle})
            self.assertEqual(metadata["mixed_envelope_declared_sha256"], "33" * 32)
            self.assertEqual(metadata["mixed_envelope_file_sha256"], file_digest)
            renamed.write_text(json.dumps({**guidance, "grammar": {"symbols": [1]}}), encoding="utf-8")
            with self.assertRaises(AssertionError):
                driver._mixed_grammar_differential_metadata(root, {"backend": "guidance", "handle": handle})


    def test_constrained_requests_respect_process_isolation_eos_policy(self):
        from unittest import mock
        from mixed_tokenizer.service_guard import validate_completion_request
        for extension in (
            {"response_format": {"type": "json_object"}},
            {"structured_outputs": {"structural_tag": "{}"}},
            {"structured_outputs": {"serialized_grammar_handle": "mgram_" + "1" * 64}},
        ):
            payload = driver._completion_payload("mixed-input-v1:{}", False, extension)
            self.assertNotIn("model", payload)
            self.assertIn("ignore_eos", payload)
            self.assertIs(payload["ignore_eos"], False)
        constrained = driver._completion_payload(
            "mixed-input-v1:{}", False,
            {"structured_outputs": {"serialized_grammar_handle": "mgram_" + "1" * 64}},
        )
        unconstrained = driver._completion_payload("mixed-input-v1:{}", False, {})
        self.assertIs(unconstrained["ignore_eos"], True)
        with mock.patch.dict(os.environ, {"MIXED_GRAMMAR_PROCESS_ISOLATION": "1"}):
            validate_completion_request(constrained)
            validate_completion_request(unconstrained)
            invalid = dict(constrained, ignore_eos=True)
            with self.assertRaises(ValueError):
                validate_completion_request(invalid)


    def test_fixture_model_identity_binds_actual_common_files(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            native = root / "native"
            deployment = root / "deployment"
            mixed = deployment / "model"
            native.mkdir()
            mixed.mkdir(parents=True)
            config = b'{"fixture":true}\n'
            weights = b"shared fixture weights"
            for directory in (native, mixed):
                (directory / "config.json").write_bytes(config)
                (directory / "model.safetensors").write_bytes(weights)
            args = SimpleNamespace(native_model=native, deployment=deployment)
            identity = driver._fixture_model_identity(args)
            self.assertEqual(identity["schema"], "scheme3-fixture-model-identity-v1")
            self.assertEqual(set(identity), {
                "schema", "native", "mixed", "common_fixture", "http_model_field_present"
            })
            for side in ("native", "mixed"):
                self.assertTrue(Path(identity[side]["model_path"]).is_absolute())
                self.assertEqual(identity[side]["served_model_name"], "mixed-tiny")
                self.assertEqual(identity[side]["config_sha256"], hashlib.sha256(config).hexdigest())
                self.assertEqual(identity[side]["model_weights_sha256"], hashlib.sha256(weights).hexdigest())
                self.assertEqual(identity[side]["config_sha256"], identity["common_fixture"]["config_sha256"])
                self.assertEqual(identity[side]["model_weights_sha256"], identity["common_fixture"]["model_weights_sha256"])
            self.assertEqual(identity["http_model_field_present"], {"native": False, "mixed": False})
            (mixed / "config.json").write_bytes(b'{"fixture":false}\n')
            with self.assertRaises(AssertionError):
                driver._fixture_model_identity(args)
            (mixed / "config.json").write_bytes(config)
            (mixed / "model.safetensors").write_bytes(b"rogue weights")
            with self.assertRaises(AssertionError):
                driver._fixture_model_identity(args)

    def test_async_and_abort_actual_payloads_share_the_common_contract(self):
        import asyncio
        completion_payloads = []

        def handler(request):
            if request.url.path == "/v1/completions":
                completion_payloads.append(json.loads(request.content))
                event = {"id": "abort-id", "choices": [{"token_ids": [1]}]}
                return httpx.Response(200, content=("data: " + json.dumps(event) + "\n\n").encode())
            self.assertEqual(request.url.path, "/inference/v1/abort_requests")
            self.assertEqual(json.loads(request.content), {"request_ids": ["abort-id"]})
            return httpx.Response(200, json={"aborted": True})

        async def exercise():
            async with httpx.AsyncClient(
                base_url="http://test", transport=httpx.MockTransport(handler)
            ) as client:
                return await driver.abort_stream_after_token(client, "envelope", "marker")

        observed, request_id, returned_payload = asyncio.run(exercise())
        self.assertEqual(observed, [1])
        self.assertEqual(request_id, "abort-id")
        self.assertEqual(len(completion_payloads), 1)
        self.assertEqual(returned_payload, completion_payloads[0])
        self.assertNotIn("model", returned_payload)
        self.assertTrue(set(driver.PARITY_COMMON_REQUEST_KEYS) <= set(returned_payload))
        self.assertIs(returned_payload["ignore_eos"], True)
        constrained = driver._completion_payload("envelope", True, {
            "response_format": {"type": "json_object"}
        })
        self.assertNotIn("model", constrained)
        self.assertTrue(set(driver.PARITY_COMMON_REQUEST_KEYS) <= set(constrained))
        self.assertIs(constrained["ignore_eos"], False)


    def test_async_constrained_payload_has_common_options_and_no_model(self):
        import asyncio
        ids = [101, 102]
        plain = {
            "id": "async-id", "prompt_ids": [1, 2], "text": "{}", "ids": ids,
            "finish_reason": "length",
        }
        observed = []

        def handler(request):
            observed.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": plain["id"], "prompt_token_ids": plain["prompt_ids"],
                "choices": [{
                    "index": 0, "text": plain["text"], "token_ids": plain["ids"],
                    "prompt_token_ids": plain["prompt_ids"],
                    "finish_reason": plain["finish_reason"], "stop_reason": None,
                }],
            })

        async def exercise():
            async with httpx.AsyncClient(
                base_url="http://test", transport=httpx.MockTransport(handler)
            ) as client:
                await driver.async_completion(
                    client, "envelope", response_format={"type": "json_object"}
                )

        asyncio.run(exercise())
        self.assertEqual(len(observed), 1)
        payload = observed[0]
        self.assertNotIn("model", payload)
        self.assertTrue(set(driver.PARITY_COMMON_REQUEST_KEYS) <= set(payload))
        self.assertIs(payload["ignore_eos"], False)


    def test_f3_plaintext_protocol_policy_is_output_and_fixture_scoped(self):
        warning = "Use the corresponding function from the launcher; warning only"
        driver._f3_plaintext_policy("none", "Return weather in prose.", [warning] * 4)
        self.assertTrue(driver._f3_sensitive_literals_absent_from_service_log(warning))
        self.assertTrue(driver._f3_sensitive_literals_absent_from_service_log(
            "grammar/handle/log text <function= is not an output probe"
        ))
        for index in range(4):
            outputs = [warning] * 4
            outputs[index] = "plain text <function=get_weather>"
            with self.subTest(output_index=index), self.assertRaises(AssertionError):
                driver._f3_plaintext_policy("none", "Return weather in prose.", outputs)
        for case_name in ("auto", "required", "named"):
            with self.subTest(case=case_name):
                driver._f3_plaintext_policy(
                    case_name, "Call the configured tool.",
                    ["<function=get_weather>\n</function>"] * 4,
                )
            with self.subTest(prompt_fixture=case_name), self.assertRaises(AssertionError):
                driver._f3_plaintext_policy(case_name, "bad prompt <function=get_weather>")
        with self.assertRaises(AssertionError):
            driver._f3_plaintext_policy("none", "bad prompt <function=get_weather>")
        for literal in ("get_weather", "Paris", "arguments"):
            self.assertFalse(driver._f3_sensitive_literals_absent_from_service_log(
                "sensitive literal: " + literal
            ))


    def test_f7_async_parallelism_uses_numeric_active_peak(self):
        good = {
            False: {"running": 2.0, "waiting": 0.0, "active": 2.0},
            True: {"running": 1.0, "waiting": 2.0, "active": 3.0},
        }
        driver._assert_async_parallelism(good)
        for stream in (False, True):
            bad = copy.deepcopy(good)
            bad[stream]["active"] = 1.0
            with self.subTest(stream=stream), self.assertRaises(AssertionError):
                driver._assert_async_parallelism(bad)
        with self.assertRaises(KeyError):
            driver._assert_async_parallelism({False: good[False]})

    def test_f8_regex_response_format_conversion_and_legacy_regressions(self):
        from pydantic import TypeAdapter, ValidationError
        from vllm.entrypoints.generate.base.protocol import (
            AnyResponseFormat, RegexResponseFormat,
            structured_outputs_from_response_format,
        )
        adapter = TypeAdapter(AnyResponseFormat)
        parsed = adapter.validate_python({"type": "regex", "regex": "abc[0-9]+"})
        self.assertIsInstance(parsed, RegexResponseFormat)
        converted = structured_outputs_from_response_format(None, parsed)
        self.assertEqual(converted.regex, "abc[0-9]+")
        self.assertIsNone(converted.json)
        existing = [
            ({"type": "text"}, None),
            ({"type": "json_object"}, True),
            ({"type": "json_schema", "json_schema": {"name": "n", "schema": {"type": "object"}}}, {"type": "object"}),
        ]
        for payload, expected in existing:
            with self.subTest(existing_type=payload["type"]):
                value = adapter.validate_python(payload)
                params = structured_outputs_from_response_format(None, value)
                if payload["type"] == "text":
                    self.assertIsNone(params)
                elif payload["type"] == "json_object":
                    self.assertEqual(params.json_object, expected)
                else:
                    self.assertEqual(params.json, expected)
        structural = adapter.validate_python({"type": "structural_tag", "format": {"type": "tag"}})
        self.assertIn("structural_tag", structured_outputs_from_response_format(None, structural).structural_tag)
        for invalid in ({"type": "regex"}, {"type": "regex", "regex": 7}):
            with self.subTest(invalid=invalid), self.assertRaises(ValidationError):
                adapter.validate_python(invalid)


if __name__ == "__main__":
    unittest.main()
