"""Small tests for diagnostic transparency and request/CPU attribution."""
from __future__ import annotations

import asyncio
import concurrent.futures
import unittest
from unittest.mock import patch

import t04opt_trace as trace


class Sink:
    def __init__(self):
        self.events = []

    def emit(self, label, rids, started, **kwargs):
        self.events.append((label, rids, started, kwargs))


class TraceTests(unittest.TestCase):
    def test_request_id_is_stable_after_native_suffix(self):
        self.assertEqual(trace._rids("cmpl-t04o0123456789abcdef-0-randomsuffix"),
                         ("t04o0123456789abcdef",))
        self.assertEqual(trace._rids("ordinary-untraced-request"), ())

    def test_synchronous_wrapper_preserves_return_and_cpu_scope(self):
        sink = Sink()
        calls = []
        def original(value):
            calls.append(value)
            return value + 1
        token = trace.CURRENT.set(("t04o0123456789abcdef",))
        try:
            with patch.object(trace, "collector", return_value=sink):
                self.assertEqual(trace._wrap(original, "example")(7), 8)
        finally:
            trace.CURRENT.reset(token)
        self.assertEqual(calls, [7])
        self.assertEqual(sink.events[0][1], ("t04o0123456789abcdef",))
        self.assertIn("cpu_start", sink.events[0][3])

    def test_async_wall_is_never_reported_as_thread_cpu(self):
        sink = Sink()
        async def original(value):
            await asyncio.sleep(0)
            return value
        with patch.object(trace, "collector", return_value=sink):
            self.assertEqual(asyncio.run(trace._wrap(original, "example")(3)), 3)
        self.assertNotIn("cpu_start", sink.events[0][3])
        self.assertTrue(sink.events[0][3]["fields"]["async_wall_only"])

    def test_executor_propagates_only_trace_id_and_calls_once(self):
        sink, calls = Sink(), []
        class Executor:
            def __init__(self, pool):
                self.pool = pool
            def submit(self, function, *args, **kwargs):
                return self.pool.submit(function, *args, **kwargs)
        def function(value):
            calls.append((value, trace.CURRENT.get()))
            return value
        token = trace.CURRENT.set(("t04o0123456789abcdef",))
        try:
            with (concurrent.futures.ThreadPoolExecutor(1) as pool,
                  patch.object(trace, "collector", return_value=sink)):
                wrapped = trace._wrap_executor_submit(Executor.submit)
                self.assertEqual(wrapped(Executor(pool), function, 9).result(), 9)
        finally:
            trace.CURRENT.reset(token)
        self.assertEqual(calls, [(9, ("t04o0123456789abcdef",))])
        self.assertEqual([e[0] for e in sink.events],
                         ["renderer_submit", "renderer_queue", "renderer_worker"])

    def test_asgi_messages_are_forwarded_unchanged(self):
        sink, sent = Sink(), []
        incoming = {"type": "http.request", "body": b"{}"}
        start = {"type": "http.response.start", "status": 200, "headers": []}
        body = {"type": "http.response.body", "body": b'data: {"token_ids":[15]}\n\n'}
        async def app(scope, receive, send):
            self.assertIs(await receive(), incoming)
            await send(start)
            await send(body)
        async def receive():
            return incoming
        async def send(message):
            sent.append(message)
        with patch.object(trace, "collector", return_value=sink):
            asyncio.run(trace.RequestTraceMiddleware(app)(
                {"type": "http", "headers": [(b"x-request-id", b"t04o0123456789abcdef")]},
                receive, send))
        self.assertIs(sent[0], start)
        self.assertIs(sent[1], body)
        self.assertIn("asgi_first_token_body", [event[0] for event in sink.events])


if __name__ == "__main__":
    unittest.main()
