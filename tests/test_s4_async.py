"""S4 asynchronous driver contract tests; real execution is in the E2E driver."""

from __future__ import annotations

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import httpx

import run_features_e2e as driver
from run_features_e2e import (
    POSITIVE_HTTP_TIMEOUT_SECONDS,
    async_case_specs,
    async_completion,
    parse_request_gauges,
)
from mixed_tokenizer.service_guard import validate_abort_request


class AsyncDriverTests(unittest.IsolatedAsyncioTestCase):
    def test_sixteen_distinct_constraints(self):
        cases = async_case_specs()
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({case["city"] for case in cases}), 8)
        self.assertTrue(all(case["spec"].kind == "json_schema" for case in cases))

    def test_gauges_sum_labels_and_require_idle_fields(self):
        text = """vllm:num_requests_running{engine="0"} 2
vllm:num_requests_running{engine="1"} 1
vllm:num_requests_waiting 4
"""
        self.assertEqual(
            parse_request_gauges(text),
            {"num_requests_running": 3, "num_requests_waiting": 4},
        )
        self.assertEqual(
            driver._normalize_request_gauges(text),
            {"running": 3.0, "waiting": 4.0, "active": 7.0},
        )
        with self.assertRaises(AssertionError):
            parse_request_gauges("vllm:num_requests_running 0\n")

    async def test_request_gauges_exposes_normalized_active_idle_contract(self):
        response = SimpleNamespace(
            text="vllm:num_requests_running 2\nvllm:num_requests_waiting 3\n",
            raise_for_status=mock.Mock(),
        )
        client = mock.AsyncMock()
        client.get.return_value = response
        self.assertEqual(
            await driver.request_gauges(client),
            {"running": 2.0, "waiting": 3.0, "active": 5.0},
        )
        client.get.assert_awaited_once_with("/metrics", timeout=10)
        response.raise_for_status.assert_called_once_with()

    def test_abort_guard_accepts_only_bounded_request_ids(self):
        validate_abort_request({"request_ids": ["cmpl-abc_123"]})
        for body in (
            {},
            {"request_ids": []},
            {"request_ids": ["ok"], "prompt": "secret"},
            {"request_ids": ["not ascii 空间"]},
            {"request_ids": ["ok"] * 17},
        ):
            with self.subTest(body=body), self.assertRaises(ValueError):
                validate_abort_request(body)

    async def test_async_client_uses_existing_completion_route(self):
        observed = []

        def handler(request):
            observed.append(request)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "index": 0,
                            "text": "ok",
                            "token_ids": [1, 2],
                            "finish_reason": "stop",
                        }
                    ],
                    "prompt_token_ids": [3],
                },
            )

        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        ) as client:
            result = await async_completion(
                client, "envelope", request_id="async-contract", max_tokens=2
            )
        self.assertEqual(result["ids"], [1, 2])
        self.assertEqual(result["prompt_ids"], [3])
        self.assertEqual(result["events"][-1]["finish_reason"], "stop")
        self.assertEqual(str(observed[0].url.path), "/v1/completions")
        self.assertEqual(observed[0].headers["X-Request-Id"], "async-contract")
        request = json.loads(observed[0].content)
        self.assertEqual(request["max_tokens"], 2)
        self.assertIs(request["return_token_ids"], True)
        self.assertIs(request["skip_special_tokens"], False)


    async def test_positive_http_deadline_passthrough_nonstream_and_sse(self):
        observed = []

        def handler(request):
            payload = json.loads(request.content)
            stream = payload["stream"]
            observed.append((stream, request.extensions["timeout"]))
            if not stream:
                return httpx.Response(200, json={
                    "id": "plain", "prompt_token_ids": [3],
                    "choices": [{"index": 0, "text": "ok", "token_ids": [1],
                                 "finish_reason": "stop", "stop_reason": 7}],
                })
            events = [
                {"index": 0, "text": "ok", "token_ids": [1],
                 "prompt_token_ids": [3], "finish_reason": None, "stop_reason": None},
                {"index": 0, "text": "", "token_ids": [],
                 "prompt_token_ids": None, "finish_reason": "stop", "stop_reason": 7},
            ]
            lines = ["data: " + json.dumps({"id": "stream", "choices": [event]}) + "\n\n"
                     for event in events]
            lines.append("data: [DONE]\n\n")
            return httpx.Response(200, content="".join(lines).encode())

        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(handler)
        ) as client:
            for stream in (False, True):
                for explicit in (False, True):
                    kwargs = {"stream": stream}
                    if explicit:
                        kwargs["timeout"] = 0.2
                    result = await async_completion(client, "envelope", **kwargs)
                    self.assertEqual(result["ids"], [1])
        self.assertEqual([stream for stream, _ in observed], [False, False, True, True])
        for index, (_, timeout) in enumerate(observed):
            expected = 0.2 if index % 2 else POSITIVE_HTTP_TIMEOUT_SECONDS
            self.assertEqual(set(timeout.values()), {expected})
        self.assertEqual(POSITIVE_HTTP_TIMEOUT_SECONDS, 900.0)

    async def test_gauge_scope_computes_active_and_never_swallows_poll_errors(self):
        sample = driver._normalize_request_gauges(
            "vllm:num_requests_running 2\nvllm:num_requests_waiting 3\n"
        )
        async def gauges(_client):
            return dict(sample)
        with mock.patch.object(driver, "request_gauges", side_effect=gauges) as probe:
            async with driver.request_gauge_scope(None, None, "unit") as peak:
                for _ in range(100):
                    if peak["active"]:
                        break
                    await asyncio.sleep(0)
                self.assertEqual(peak, {"running": 2.0, "waiting": 3.0, "active": 5.0})
            self.assertGreaterEqual(probe.await_count, 1)
        async def broken(_client):
            raise RuntimeError("gauge-poll-probe")
        with mock.patch.object(driver, "request_gauges", side_effect=broken):
            with self.assertRaisesRegex(RuntimeError, "gauge-poll-probe"):
                async with driver.request_gauge_scope(None, None, "broken"):
                    await asyncio.sleep(0)

    async def test_async_client_uses_finite_positive_default(self):
        class Factory:
            def __init__(self):
                self.count = 0

            def compile(self, spec):
                self.count += 1
                return {"handle": f"handle-{self.count}"}

        class Frontend:
            def prepare_text(self, text):
                return text

        args = SimpleNamespace(
            async_requests=2, text="prompt", profile="qwen36-27b"
        )
        with mock.patch.object(driver.httpx, "AsyncClient") as client_type:
            client_type.return_value.__aenter__.side_effect = RuntimeError(
                "constructor-probe"
            )
            with mock.patch.object(driver, "_native_output_tokenizer", return_value=object()), \
                    mock.patch.object(driver, "serialize_envelope", side_effect=lambda value: value):
                with self.assertRaisesRegex(RuntimeError, "constructor-probe"):
                    await driver.run_async_requests(
                        args, "http://test", None,
                        SimpleNamespace(control_ids={"generation_eos": []}),
                        None, Frontend(), Factory(),
                        [{"compiled": {"handle": "constructor-probe-handle"}}],
                    )
        kwargs = client_type.call_args.kwargs
        self.assertEqual(kwargs["base_url"], "http://test")
        self.assertEqual(kwargs["timeout"], 900.0)
        self.assertIsNotNone(kwargs["timeout"])
        self.assertEqual(kwargs["limits"].max_connections, 32)

    async def test_malformed_and_timeout_still_fail(self):
        async with httpx.AsyncClient(
            base_url="http://test",
            transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        ) as client:
            with self.assertRaisesRegex(AssertionError, "missing choices"):
                await async_completion(client, "envelope")

        def timeout_handler(request):
            raise httpx.ReadTimeout("expected test timeout", request=request)

        async with httpx.AsyncClient(
            base_url="http://test", transport=httpx.MockTransport(timeout_handler)
        ) as client:
            with self.assertRaises(httpx.ReadTimeout):
                await async_completion(client, "envelope")


if __name__ == "__main__":
    unittest.main()
