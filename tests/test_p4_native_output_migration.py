"""Real-tokenizer fake JSON/SSE coverage for P4 trusted-edge display replay."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import multimodal_feature_e2e as multimodal
import run_p4_deepseek_http as deepseek
import run_p4_kimi_http as kimi
import run_p4_minimax_http as minimax
import run_p4_qwen_http as qwen
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import bytes_to_carrier
from p4_native_output import replay_native_openai
from vllm.sampling_params import SamplingParams


class P4NativeOutputMigrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        cls.tokenizers = {
            "qwen": AutoTokenizer.from_pretrained(
                qwen.PROFILES["qwen38-27b-current"].native, local_files_only=True
            ),
            "kimi": kimi.native_tokenizer(
                kimi.PROFILES["kimi-k3"], kimi.PROFILES["kimi-k3"].native
            ),
            "deepseek": AutoTokenizer.from_pretrained(
                deepseek.NATIVE_FIXTURE, local_files_only=True
            ),
            "minimax": minimax.trusted_native_tokenizer(),
        }
        cls.runtimes = {}
        cls.mappings = {}
        for name, runtime_path, map_path in (
            (
                "qwen",
                qwen.PROFILES["qwen38-27b-current"].output
                / "trusted-bundle/runtime/mixed_tokenizer.json",
                qwen.PROFILES["qwen38-27b-current"].output
                / "trusted-bundle/trusted/byte_permutation.json",
            ),
            (
                "kimi",
                kimi.PROFILES["kimi-k3"].output
                / "trusted-bundle/runtime/mixed_tokenizer.json",
                kimi.PROFILES["kimi-k3"].output
                / "trusted-bundle/trusted/byte_permutation.json",
            ),
            ("deepseek", deepseek.RUNTIME, deepseek.TRUSTED_MAP),
        ):
            runtime = MixedTokenizer.from_file(runtime_path)
            cls.runtimes[name] = runtime
            cls.mappings[name] = load_trusted_mapping(
                map_path,
                profile_id=runtime.profile_id,
                artifact_digest=runtime.artifact_digest,
                permutation_commitment=runtime.permutation_commitment,
            )
        _, _, runtime, mapping = minimax.prepare_bundle()
        cls.runtimes["minimax"] = runtime
        cls.mappings["minimax"] = mapping
        cls.prompt_ids = {
            name: tokenizer.encode("P4 prefix", add_special_tokens=False)
            for name, tokenizer in cls.tokenizers.items()
        }

    def ids(self, profile: str, text: str) -> list[int]:
        return self.tokenizers[profile].encode(text, add_special_tokens=False)

    def decoded(self, profile: str, ids: list[int]) -> str:
        return self.tokenizers[profile].decode(ids, skip_special_tokens=False)

    def carrier(self, profile: str, ids: list[int]) -> str:
        raw = b"".join(
            self.runtimes[profile].token_bytes(token_id) for token_id in ids
        )
        return bytes_to_carrier(raw)

    def payload(self, profile: str, *, stream: bool) -> dict:
        return {
            "model": "p4-fake",
            "max_tokens": 24,
            "temperature": 0,
            "seed": 19,
            "return_token_ids": True,
            "skip_special_tokens": False,
            "stream": stream,
        }

    def choice(
        self, profile: str, mode: str, ids: list[int], *, stream: bool,
        finish="length", text: str | None = None,
    ) -> dict:
        if text is None:
            text = (
                self.decoded(profile, ids)
                if mode == "native"
                else self.carrier(profile, ids)
            )
        choice = {
            "index": 0,
            "token_ids": list(ids),
            "finish_reason": finish,
            "stop_reason": None,
        }
        if mode == "native":
            choice["delta" if stream else "message"] = {"content": text}
        else:
            choice["text"] = text
        return choice

    def response(self, profile: str, mode: str, ids: list[int], **kwargs) -> dict:
        return {
            "id": f"p4-{profile}-{mode}",
            "prompt_token_ids": self.prompt_ids[profile],
            "choices": [self.choice(profile, mode, ids, stream=False, **kwargs)],
        }

    def events(self, profile: str, mode: str, ids: list[int]) -> list[dict]:
        split = max(1, len(ids) // 2)
        chunks = [ids[:split], ids[split:]]
        return [
            {
                "id": f"p4-{profile}-{mode}-sse",
                **({"prompt_token_ids": self.prompt_ids[profile]} if index == 0 else {}),
                "choices": [
                    self.choice(
                        profile,
                        mode,
                        chunk,
                        stream=True,
                        finish="length" if index == 1 else None,
                    )
                ],
            }
            for index, chunk in enumerate(chunks)
        ]

    def test_01_real_qwen_kimi_json_and_sse_use_original_ids(self):
        for profile in ("qwen", "kimi"):
            for mode in ("mixed", "native"):
                ids = self.ids(profile, "P4 native 😀")
                with self.subTest(profile=profile, mode=mode, transport="json"):
                    result = replay_native_openai(
                        self.tokenizers[profile],
                        self.payload(profile, stream=False),
                        mode=mode,
                        stream=False,
                        response=self.response(profile, mode, ids),
                    )
                    self.assertEqual(result["output_ids"], ids)
                    self.assertEqual(result["prompt_token_ids"], self.prompt_ids[profile])
                    self.assertEqual(result["native_text"], self.decoded(profile, ids))
                    self.assertEqual(result["finish_reason"], "length")
                with self.subTest(profile=profile, mode=mode, transport="sse"):
                    result = replay_native_openai(
                        self.tokenizers[profile],
                        self.payload(profile, stream=True),
                        mode=mode,
                        stream=True,
                        events=self.events(profile, mode, ids),
                    )
                    self.assertEqual(result["output_ids"], ids)
                    self.assertEqual(result["native_text"], self.decoded(profile, ids))
                    self.assertEqual(len(result["native_frames"]), 2)
                    self.assertEqual(
                        [event["token_ids"] for event in result["events"]],
                        [event["choices"][0]["token_ids"] for event in self.events(profile, mode, ids)],
                    )

    def test_02_stock_role_only_chunk_is_zero_output_and_retains_raw_shape(self):
        content_ids = self.ids("qwen", "stock role")
        role_event = {
            "prompt_token_ids": self.prompt_ids["qwen"],
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
            }],
        }
        output_event = {
            "choices": [self.choice(
                "qwen", "native", content_ids, stream=True, finish="length"
            )]
        }
        result = replay_native_openai(
            self.tokenizers["qwen"], self.payload("qwen", stream=True),
            mode="native", stream=True, events=[role_event, output_event],
        )
        self.assertEqual(result["output_ids"], content_ids)
        self.assertEqual(result["native_text"], self.decoded("qwen", content_ids))
        self.assertEqual(result["native_frames"][0], "")
        self.assertFalse(result["events"][0]["token_ids_present"])
        self.assertNotIn("token_ids", result["events"][0]["raw_event"]["choices"][0])
        self.assertEqual(result["events"][0]["raw_event"], role_event)
        self.assertTrue(result["events"][1]["token_ids_present"])

    def test_02b_later_or_mixed_missing_ids_fail_and_retain_raw_events(self):
        content_ids = self.ids("qwen", "bad")
        role_event = {
            "prompt_token_ids": self.prompt_ids["qwen"],
            "choices": [{
                "index": 0, "delta": {"role": "assistant", "content": ""},
            }],
        }
        bad_choice = self.choice(
            "qwen", "native", content_ids, stream=True, finish=None
        )
        bad_choice.pop("token_ids")
        events = [role_event, {"choices": [bad_choice]}]
        with self.assertRaisesRegex(AssertionError, "choice token_ids") as caught:
            replay_native_openai(
                self.tokenizers["qwen"], self.payload("qwen", stream=True),
                mode="native", stream=True, events=events,
            )
        self.assertEqual(caught.exception.p4_raw_events, events)
        self.assertEqual(caught.exception.p4_replay_mode, "native")
        self.assertTrue(caught.exception.p4_replay_stream)
        mixed_role = {
            "prompt_token_ids": self.prompt_ids["qwen"],
            "choices": [{"index": 0, "text": "", "finish_reason": None}],
        }
        with self.assertRaisesRegex(AssertionError, "choice token_ids") as caught:
            replay_native_openai(
                self.tokenizers["qwen"], self.payload("qwen", stream=True),
                mode="mixed", stream=True, events=[mixed_role],
            )
        self.assertEqual(caught.exception.p4_raw_events, [mixed_role])

    def test_02_final_empty_stop_excludes_real_eos(self):
        for profile, eos in (("qwen", 248046), ("kimi", 163585)):
            content_ids = self.ids(profile, "visible")
            ids = content_ids + [eos]
            payload = self.payload(profile, stream=True)
            payload["include_stop_str_in_output"] = False
            events = [
                {
                    "prompt_token_ids": self.prompt_ids[profile],
                    "choices": [self.choice(profile, "mixed", content_ids, stream=True, finish=None)],
                },
                {"choices": [self.choice(profile, "mixed", [eos], stream=True, finish=None)]},
                {"choices": [self.choice(profile, "mixed", [], stream=True, finish="stop")]},
            ]
            events[-1]["choices"][0]["stop_reason"] = eos
            with self.subTest(profile=profile):
                result = replay_native_openai(
                    self.tokenizers[profile], payload, mode="mixed", stream=True, events=events
                )
                self.assertEqual(result["output_ids"], ids)
                self.assertEqual(result["native_text"], self.decoded(profile, content_ids))
                self.assertEqual(result["native_frames"][-1], "")
                self.assertEqual(result["stop_reason"], eos)

    def test_03_missing_metadata_and_parser_suppression_fail_closed(self):
        ids = self.ids("qwen", "content")
        payload = self.payload("qwen", stream=False)
        body = self.response("qwen", "native", ids)
        body.pop("prompt_token_ids")
        with self.assertRaisesRegex(AssertionError, "missing prompt_token_ids"):
            replay_native_openai(
                self.tokenizers["qwen"], payload, mode="native", stream=False, response=body
            )
        body = self.response("qwen", "native", ids)
        body["choices"][0]["finish_reason"] = None
        with self.assertRaisesRegex(AssertionError, "final choice"):
            replay_native_openai(
                self.tokenizers["qwen"], payload, mode="native", stream=False, response=body
            )
        body = self.response("qwen", "mixed", ids)
        body["choices"][0].pop("token_ids")
        with self.assertRaisesRegex(AssertionError, "choice token_ids"):
            replay_native_openai(
                self.tokenizers["qwen"], payload, mode="mixed", stream=False, response=body
            )
        hidden = dict(payload) | {"include_reasoning": False}
        with self.assertRaisesRegex(RuntimeError, "include_reasoning=False"):
            replay_native_openai(
                self.tokenizers["qwen"], hidden, mode="native", stream=False,
                response=self.response("qwen", "native", ids),
            )
        tools = self.response("qwen", "native", ids)
        tools["choices"][0]["message"] = {
            "content": None, "tool_calls": [{"id": "call-1"}],
        }
        with self.assertRaisesRegex(RuntimeError, "parsed tool_calls"):
            replay_native_openai(
                self.tokenizers["qwen"], payload, mode="native", stream=False, response=tools
            )

    def _exercise_http_harness(self, family: str, module) -> None:
        tokenizer = self.tokenizers[family]
        ids = self.ids(family, f"{family} P4")
        for mode in ("native", "mixed"):
            for stream in (False, True):
                def fake_json(base, path, payload, *, _mode=mode):
                    return 200, self.response(family, _mode, ids)

                def fake_stream(base, path, payload, *, _mode=mode):
                    return self.events(family, _mode, ids)

                with self.subTest(family=family, mode=mode, stream=stream), patch.object(
                    module, "http_json", fake_json
                ), patch.object(module, "http_stream", fake_stream):
                    kwargs = {
                        "stream": stream,
                        "constrained": False,
                        "grammar_handle": None,
                        "mapping": self.mappings[family],
                        "reference_tokenizer": tokenizer,
                    }
                    if family == "deepseek":
                        kwargs.pop("grammar_handle")
                        kwargs.pop("mapping")
                        result = module.execute_request(
                            mode, "http://unused", {"messages": []},
                            {"mixed_envelope": "mixed", "mapping": self.mappings[family]},
                            None, **kwargs,
                        )
                    else:
                        result = module.execute_request(
                            mode, "http://unused",
                            {"messages": [], "mixed_envelope": "mixed"}, **kwargs,
                        )
                self.assertEqual(result["output_ids"], ids)
                self.assertEqual(result["native_display_text"], self.decoded(family, ids))
                self.assertEqual(result["response_prompt_token_ids" if family != "deepseek" else "prompt_token_ids"], self.prompt_ids[family])
                if mode == "native":
                    parsed = (
                        result["restored_text"]
                        if family == "qwen"
                        else result["response_text"]
                    )
                    self.assertEqual(parsed, self.decoded(family, ids))
                else:
                    self.assertEqual(result["restored_text"], self.decoded(family, ids))
                    self.assertEqual(result["legacy_inverse_text"], self.decoded(family, ids))

    def test_04_qwen_actual_execute_request(self):
        self._exercise_http_harness("qwen", qwen)

    def test_05_kimi_actual_execute_request(self):
        self._exercise_http_harness("kimi", kimi)

    def test_06_deepseek_actual_execute_request(self):
        self._exercise_http_harness("deepseek", deepseek)

    def test_07_minimax_actual_plain_and_stream_restore(self):
        family = "minimax"
        ids = self.ids(family, '{"city":"Paris"}')
        for mode in ("native", "mixed"):
            request = self.payload(family, stream=False)
            # Real native_request/mixed_request omit ``stream``; post/stream
            # add transport metadata only on their own request copies.
            request.pop("stream")
            request["stop_token_ids"] = list(minimax.STOP_IDS)
            with self.subTest(mode=mode, transport="plain"):
                text, output_ids, original, replay = minimax.restore_plain(
                    self.response(family, mode, ids), self.runtimes[family],
                    self.mappings[family], self.tokenizers[family], mode, request,
                )
                self.assertEqual(output_ids, ids)
                self.assertEqual(text, self.decoded(family, ids))
                self.assertEqual(original, self.decoded(family, ids))
                self.assertEqual(replay["native_text"], self.decoded(family, ids))
                if mode == "mixed":
                    self.assertEqual(replay["legacy_inverse_text"], text)
                else:
                    self.assertTrue(replay["parsed_content_equals_native_display"])
            stream_request = dict(request)
            chunks = self.events(family, mode, ids)
            with self.subTest(mode=mode, transport="stream"):
                text, output_ids, original, replay = minimax.join_stream(
                    {"chunks": chunks, "done": True, "error": None},
                    self.runtimes[family], self.mappings[family],
                    self.tokenizers[family], mode, stream_request,
                )
                self.assertEqual(output_ids, ids)
                self.assertEqual(text, self.decoded(family, ids))
                self.assertEqual(original, self.decoded(family, ids))
                self.assertEqual(replay["native_text"], self.decoded(family, ids))

    def test_08_multimodal_direct_output_uses_real_native_replay(self):
        ids = self.ids("qwen", "multimodal native")
        params = SamplingParams(
            max_tokens=12, temperature=0, seed=19, skip_special_tokens=False
        )
        output = SimpleNamespace(
            token_ids=ids,
            text=self.decoded("qwen", ids),
            finish_reason="length",
            stop_reason=None,
        )
        result = SimpleNamespace(
            prompt_token_ids=self.prompt_ids["qwen"], outputs=[output]
        )
        text, stop_reason = multimodal._native_direct_display(
            self.tokenizers["qwen"], result, params
        )
        self.assertEqual(text, self.decoded("qwen", ids))
        self.assertIsNone(stop_reason)


if __name__ == "__main__":
    unittest.main()
