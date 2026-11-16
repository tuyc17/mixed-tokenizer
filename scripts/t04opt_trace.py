"""Opt-in request-correlated diagnostics; never imported by production code.

The trace uses monotonic_ns across local processes and thread_time_ns only for
synchronous calls. Async spans include waits and other tasks, so have no CPU
attribution. Payloads, token bytes and schemas are never recorded. The wrappers
invoke original operations once; optional artificial grammar-worker delay is a
separate test intervention, not a proposed production change.
"""

# Diagnostics must fail visibly instead of silently losing evidence.
# ruff: noqa: BLE001
from __future__ import annotations

import atexit
import contextvars
import functools
import importlib.abc
import inspect
import json
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

ENV = "T04OPT_TRACE_DIR"
RID = re.compile(r"t04o[0-9a-f]{16}")
CURRENT = contextvars.ContextVar("t04opt_request", default=())
EMPTY_STEP = contextvars.ContextVar("t04opt_empty_step", default=False)
TARGETS = {
    "starlette.requests": ("Request.body", "Request.json"),
    "mixed_tokenizer.service_guard": ("MixedRequestGuard.dispatch", "validate_completion_request"),
    "vllm.entrypoints.openai.completion.serving": (
        "OpenAIServingCompletion.render_completion_request",
    ),
    "vllm.renderers.base": (
        "BaseRenderer.__init__", "_SwappableExecutor.submit",
        "BaseRenderer._tokenize_prompt", "BaseRenderer.render_cmpl_async",
    ),
    "vllm.v1.engine.input_processor": ("InputProcessor.process_inputs",),
    "vllm.v1.engine.core_client": ("AsyncMPClient.add_request_async",),
    "vllm.v1.engine.core": (
        "EngineCore.preprocess_add_request", "EngineCore.add_request", "EngineCore.step",
        "EngineCoreProc._process_engine_step",
    ),
    "vllm.v1.structured_output": (
        "StructuredOutputManager.grammar_init", "StructuredOutputManager._create_grammar",
    ),
    "vllm.v1.core.sched.scheduler": (
        "Scheduler.schedule", "Scheduler.update_from_output", "Scheduler.get_grammar_bitmask",
    ),
    "vllm.v1.executor.uniproc_executor": (
        "UniProcExecutor.execute_model", "UniProcExecutor.sample_tokens",
    ),
    "vllm.v1.executor.multiproc_executor": (
        "MultiprocExecutor.execute_model", "MultiprocExecutor.sample_tokens",
    ),
    "vllm.v1.worker.cpu_model_runner": (
        "CPUModelRunner.execute_model", "CPUModelRunner.sample_tokens",
    ),
    "vllm.v1.engine.output_processor": ("OutputProcessor.process_outputs",),
    "mixed_tokenizer.grammar_runtime": (
        "_ArtifactRegistry.__init__", "_ArtifactRegistry.snapshot", "_load_grammar",
        "validate_mixed_handle", "MixedGrammarCompiler.__init__",
        "MixedGrammarCompiler.compile_handle",
    ),
    "vllm.v1.structured_output.backend_xgrammar": ("XgrammarBackend.compile_grammar",),
    "xgrammar.compiler": ("GrammarCompiler.compile_optimized_byte_grammar",),
}


def _rids(value):
    if isinstance(value, str):
        found = RID.search(value)
        return (found.group(),) if found else ()
    if isinstance(value, (list, tuple)):
        return tuple(dict.fromkeys(r for item in value for r in _rids(item)))
    return _rids(getattr(value, "request_id", ""))


class _Collector:
    def __init__(self):
        self.pid = os.getpid()
        self.directory = Path(os.environ[ENV])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.flush_lock = threading.Lock()
        self.events = []
        self.empty_runs = {}
        self.installed = {}
        self.finished = False
        self.writer = threading.Thread(target=self._writer, daemon=True)
        self.writer.start()
        atexit.register(self.flush)

    def emit(self, label, rids, started, *, cpu_start=None, fields=None, ended=None):
        if (not rids and label != "installed") or EMPTY_STEP.get():
            return
        end = time.monotonic_ns() if ended is None else ended
        row = {"label": label, "rids": list(rids), "pid": self.pid,
               "tid": threading.get_ident(), "start_ns": started, "end_ns": end}
        if cpu_start is not None:
            row["thread_cpu_ns"] = time.thread_time_ns() - cpu_start
        if fields:
            row.update(fields)
        with self.lock:
            self.events.append(row)
            if len(self.events) > 1_000_000:
                raise RuntimeError("trace buffer limit exceeded")

    def empty_step(self, rids, started, cpu_start, fields, label="empty_engine_steps"):
        """Aggregate spin-like empty scheduling; never serialize every spin."""
        now = time.monotonic_ns()
        key = (threading.get_ident(), tuple(rids), label)
        with self.lock:
            row = self.empty_runs.get(key)
            if row is None:
                row = {"label": label, "rids": list(rids), "pid": self.pid,
                       "tid": key[0], "start_ns": started, "count": 0,
                       "step_wall_ns": 0, "thread_cpu_ns": 0, **fields}
                self.empty_runs[key] = row
            row["count"] += 1
            row["end_ns"] = now
            row["step_wall_ns"] += now - started
            row["thread_cpu_ns"] += time.thread_time_ns() - cpu_start

    def finish_empty(self, rids):
        with self.lock:
            prefix = (threading.get_ident(), tuple(rids))
            for key in list(self.empty_runs):
                if key[:2] == prefix:
                    self.events.append(self.empty_runs.pop(key))

    def flush(self):
        with self.flush_lock:
            self._flush()

    def _flush(self):
        with self.lock:
            batch, self.events = self.events, []
            batch.extend(self.empty_runs.values())
            self.empty_runs = {}
        if batch:
            with (self.directory / f"events-{self.pid}.jsonl").open("a") as file:
                for event in batch:
                    file.write(json.dumps(event, separators=(",", ":")) + "\n")
        path = self.directory / f"meta-{self.pid}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps({"pid": self.pid, "installed": self.installed,
                                    "clock": "monotonic_ns local-host shared clock",
                                    "cpu": "thread_time_ns only synchronous spans",
                                    "status": "OK"}, sort_keys=True))
        os.replace(temp, path)

    def _writer(self):
        while not self.finished:
            time.sleep(0.25)
            try:
                self.flush()
            except BaseException as error:
                fatal(error)


COLLECTOR = None


def collector():
    global COLLECTOR
    if COLLECTOR is None or COLLECTOR.pid != os.getpid():
        COLLECTOR = _Collector()
    return COLLECTOR


def fatal(error):
    directory = Path(os.environ[ENV])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"error-{os.getpid()}.json").write_text(json.dumps({
        "error": repr(error), "traceback": traceback.format_exc()}))
    traceback.print_exc()
    os._exit(70)


class _MeasuredLock:
    """Delegate the same lock operations; record wait separately from hold."""
    def __init__(self, lock, label):
        self.inner, self.label = lock, label
        self.local = threading.local()

    def acquire(self, *args, **kwargs):
        rids = CURRENT.get()
        start, cpu = time.monotonic_ns(), time.thread_time_ns()
        result = self.inner.acquire(*args, **kwargs)
        collector().emit(self.label + ".wait", rids, start, cpu_start=cpu,
                         fields={"acquired": bool(result)})
        if result:
            self.local.hold = (rids, time.monotonic_ns())
        return result

    def release(self):
        hold = getattr(self.local, "hold", None)
        self.inner.release()
        if hold:
            collector().emit(self.label + ".hold", hold[0], hold[1])
            self.local.hold = None

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()

    def __getattr__(self, name):
        return getattr(self.inner, name)


def _call_rids(symbol, args, kwargs):
    if symbol in {"CPUModelRunner.execute_model", "MultiprocExecutor.execute_model",
                  "UniProcExecutor.execute_model", "Scheduler.get_grammar_bitmask",
                  "Scheduler.update_from_output"}:
        scheduled = args[1] if len(args) > 1 else kwargs["scheduler_output"]
        return _rids(list(scheduled.num_scheduled_tokens))
    if symbol == "CPUModelRunner.sample_tokens":
        return _rids(args[0].input_batch.req_ids)
    if symbol in {"InputProcessor.process_inputs"}:
        return _rids(args[1] if len(args) > 1 else kwargs.get("request_id", ""))
    if symbol in {"AsyncMPClient.add_request_async", "EngineCore.preprocess_add_request",
                  "EngineCore.add_request", "StructuredOutputManager.grammar_init",
                  "StructuredOutputManager._create_grammar"}:
        return _rids(args[1] if len(args) > 1 else kwargs.get("request"))
    if symbol == "OutputProcessor.process_outputs":
        return _rids(args[1] if len(args) > 1 else kwargs.get("engine_core_outputs", []))
    if symbol in {"Scheduler.schedule", "EngineCore.step", "EngineCoreProc._process_engine_step"}:
        scheduler = args[0] if symbol.startswith("Scheduler") else args[0].scheduler
        return _rids(list(scheduler.requests.values()))
    return CURRENT.get()


def _fields(symbol, args, kwargs):
    if symbol == "Scheduler.schedule":
        scheduler = args[0]
        return {"status_before": {r.request_id: str(r.status) for r in scheduler.requests.values()
                                  if _rids(r)}}
    if symbol == "MixedGrammarCompiler.compile_handle":
        handle = args[1] if len(args) > 1 else kwargs.get("handle")
        return {"context_present_at_entry": handle in args[0]._contexts}
    if symbol == "OutputProcessor.process_outputs":
        outputs = args[1] if len(args) > 1 else kwargs.get("engine_core_outputs", [])
        return {"token_counts": {_rids(o)[0]: len(o.new_token_ids) for o in outputs if _rids(o)}}
    return {}


def _return_fields(symbol, result):
    if symbol == "Scheduler.schedule":
        return {"scheduled_tokens": result.total_num_scheduled_tokens,
                "scheduled": {k: v for k, v in result.num_scheduled_tokens.items() if _rids(k)}}
    if symbol == "Scheduler.update_from_output":
        return {"token_counts": {_rids(o)[0]: len(o.new_token_ids)
                                 for batch in result.values() for o in batch.outputs if _rids(o)}}
    return {}


def _inject_delay():
    microseconds = float(os.environ.get("T04OPT_GRAMMAR_DELAY_US", "0"))
    mode = os.environ.get("T04OPT_GRAMMAR_DELAY_MODE", "sleep")
    case = None
    if os.environ.get("T04OPT_INTERLEAVED_DELAYS") == "1" and CURRENT.get():
        case = int(CURRENT.get()[0][-1], 16)
        microseconds, mode = ((0, "sleep"), (100, "sleep"), (1000, "sleep"),
                              (1000, "busy"))[case]
    if microseconds <= 0:
        if case is not None:
            start = time.monotonic_ns()
            collector().emit("injected_grammar_worker_delay", CURRENT.get(), start,
                             ended=start, fields={"requested_us": 0, "mode": mode, "case": case,
                                                 "thread_cpu_ns": 0})
        return
    start, cpu = time.monotonic_ns(), time.thread_time_ns()
    if mode == "sleep":
        time.sleep(microseconds / 1e6)
    elif mode == "busy":
        deadline = start + int(microseconds * 1000)
        while time.monotonic_ns() < deadline:
            pass
    else:
        raise ValueError("delay mode must be sleep or busy")
    collector().emit("injected_grammar_worker_delay", CURRENT.get(), start, cpu_start=cpu,
                     fields={"requested_us": microseconds, "mode": mode, "case": case})


def _wrap(original, symbol):
    if inspect.iscoroutinefunction(original):
        @functools.wraps(original)
        async def asynchronous(*args, **kwargs):
            rids = _call_rids(symbol, args, kwargs)
            token = CURRENT.set(rids)
            start = time.monotonic_ns()
            try:
                return await original(*args, **kwargs)
            finally:
                collector().emit(symbol, rids, start, fields={"async_wall_only": True})
                CURRENT.reset(token)
        return asynchronous

    @functools.wraps(original)
    def synchronous(*args, **kwargs):
        rids = _call_rids(symbol, args, kwargs)
        token = CURRENT.set(rids)
        fields = _fields(symbol, args, kwargs)
        start, cpu = time.monotonic_ns(), time.thread_time_ns()
        result = None
        empty_token = EMPTY_STEP.set(False) if symbol == "EngineCore.step" else None
        try:
            if symbol == "StructuredOutputManager._create_grammar":
                _inject_delay()
            result = original(*args, **kwargs)
            fields.update(_return_fields(symbol, result))
            if symbol == "Scheduler.schedule" and result.total_num_scheduled_tokens == 0:
                EMPTY_STEP.set(True)
            if symbol == "Scheduler.schedule" and result.total_num_scheduled_tokens > 0:
                collector().finish_empty(rids)
            if symbol == "BaseRenderer.__init__":
                owner = args[0]
                function = owner._tokenize_prompt_async

                async def await_tokenize(*call_args, **call_kwargs):
                    began = time.monotonic_ns()
                    try:
                        return await function(*call_args, **call_kwargs)
                    finally:
                        collector().emit("renderer_await", CURRENT.get(), began,
                                         fields={"async_wall_only": True})
                owner._tokenize_prompt_async = await_tokenize
            if symbol in {"_ArtifactRegistry.__init__", "MixedGrammarCompiler.__init__"}:
                owner = args[0]
                for name in ("_lock", "_load_lock", "_build_lock"):
                    if hasattr(owner, name):
                        setattr(owner, name, _MeasuredLock(getattr(owner, name), symbol.split(".")[0] + "." + name))
            return result
        except BaseException:
            fields["exception"] = True
            raise
        finally:
            if symbol == "EngineCoreProc._process_engine_step" and result is False:
                collector().empty_step(rids, start, cpu, {}, label="empty_engine_loops")
            elif symbol == "EngineCore.step" and EMPTY_STEP.get():
                statuses = {r.request_id: str(r.status) for r in args[0].scheduler.requests.values()
                            if _rids(r)}
                collector().empty_step(rids, start, cpu, {"status_after": statuses})
            else:
                collector().emit(symbol, rids, start, cpu_start=cpu, fields=fields)
            if empty_token is not None:
                EMPTY_STEP.reset(empty_token)
            CURRENT.reset(token)
    return synchronous


def _wrap_executor_submit(original):
    @functools.wraps(original)
    def submit(owner, function, /, *args, **kwargs):
        rids = CURRENT.get()
        start = time.monotonic_ns()
        collector().emit("renderer_submit", rids, start, ended=start)

        def worker():
            token = CURRENT.set(rids)
            began, cpu = time.monotonic_ns(), time.thread_time_ns()
            collector().emit("renderer_queue", rids, start, ended=began)
            try:
                return function(*args, **kwargs)
            finally:
                collector().emit("renderer_worker", rids, began, cpu_start=cpu)
                CURRENT.reset(token)
        future = original(owner, worker)
        return future
    return submit


def _patch(module):
    for symbol in TARGETS[module.__name__]:
        owner = module
        parts = symbol.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        name = parts[-1]
        original = getattr(owner, name)
        if getattr(original, "__t04opt_trace__", False):
            continue
        wrapped = _wrap_executor_submit(original) if symbol == "_SwappableExecutor.submit" else _wrap(original, symbol)
        wrapped.__t04opt_trace__ = True
        setattr(owner, name, wrapped)
        collector().installed[module.__name__ + "." + symbol] = getattr(module, "__file__", None)


class _Loader(importlib.abc.Loader):
    def __init__(self, original):
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec) if hasattr(self.original, "create_module") else None

    def exec_module(self, module):
        self.original.exec_module(module)
        try:
            _patch(module)
        except BaseException as error:
            fatal(error)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        # Delegate to the remaining finders, preserving package and editable
        # loader semantics rather than hardcoding filesystem paths.
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None:
                if spec.loader is None:
                    raise RuntimeError(f"missing loader for {fullname}")
                spec.loader = _Loader(spec.loader)
                return spec
        return None


def install():
    collector()
    sys.meta_path.insert(0, _Finder())
    for name in TARGETS:
        if name in sys.modules:
            _patch(sys.modules[name])


class RequestTraceMiddleware:
    """Pure ASGI outer observation; forwards every message unchanged."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope.get("headers", []))
        rids = _rids(headers.get(b"x-request-id", b"").decode("ascii", errors="ignore"))
        token = CURRENT.set(rids)
        start = time.monotonic_ns()
        collector().emit("api_received", rids, start, ended=start)
        first_body = True
        first_token = True

        async def traced_receive():
            began = time.monotonic_ns()
            message = await receive()
            collector().emit("asgi_receive", rids, began, fields={
                "bytes": len(message.get("body", b"")), "type": message["type"]})
            return message

        async def traced_send(message):
            nonlocal first_body, first_token
            began = time.monotonic_ns()
            kind = message["type"]
            body = message.get("body", b"")
            if kind == "http.response.start":
                collector().emit("asgi_response_start", rids, began, ended=began,
                                 fields={"status": message["status"]})
            elif kind == "http.response.body" and body:
                if first_body:
                    collector().emit("asgi_first_body", rids, began, ended=began,
                                     fields={"bytes": len(body)})
                    first_body = False
                if first_token and re.search(rb'"token_ids"\s*:\s*\[\s*\d', body):
                    collector().emit("asgi_first_token_body", rids, began, ended=began)
                    first_token = False
            await send(message)

        try:
            await self.app(scope, traced_receive, traced_send)
        finally:
            collector().emit("asgi_request", rids, start, fields={"async_wall_only": True})
            CURRENT.reset(token)
