"""Opt-in, test-only cumulative latency probes for T04 CPU HTTP diagnostics.

Set T04_LATENCY_TRACE_DIR and prepend scripts/t04_latency_hooks to PYTHONPATH.
The import hook instruments modules only when the application imports them; it
does not eagerly load vLLM/Torch or alter service initialization order. Each
wrapper calls the original synchronous method exactly once. A daemon publishes
atomic per-process snapshots every 100 ms, outside the measured method interval.

Inclusive time contains instrumented descendants. Exclusive time subtracts
their inclusive intervals on the same thread, preventing nested double counting.
These are wall-time diagnostics, not CPU/kernel time or a complete TTFT partition:
cross-thread work has no reconstructed parent, and probe bookkeeping contributes
overhead to surrounding calls. Count differences require settled batch boundaries.
"""

# Probe infrastructure failures must abort rather than conceal missing evidence.
# ruff: noqa: BLE001

from __future__ import annotations

import atexit
import functools
import importlib.abc
import inspect
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

ENVIRONMENT_KEY = "T04_LATENCY_TRACE_DIR"
WRITE_INTERVAL_SECONDS = 0.1

# Explicit symbols make a version mismatch fatal instead of silently dropping a
# requested observation. Methods inherited by FastIncrementalDetokenizer are
# installed on that subclass only, so the original method remains unchanged.
TARGETS = {
    "vllm.renderers.base": ("BaseRenderer._tokenize_prompt",),
    "vllm.v1.engine.input_processor": ("InputProcessor.process_inputs",),
    "mixed_tokenizer.grammar_runtime": (
        "validate_mixed_handle", "_load_grammar", "_ArtifactRegistry.snapshot",
        "MixedGrammarCompiler.compile_handle",
    ),
    "vllm.v1.structured_output.backend_xgrammar": (
        "XgrammarBackend.compile_grammar", "XgrammarGrammar.accept_tokens",
        "XgrammarGrammar.fill_bitmask",
    ),
    "xgrammar.compiler": (
        "GrammarCompiler.compile_optimized_byte_grammar",
        "GrammarCompiler.compile_grammar", "GrammarCompiler.compile_regex",
        "GrammarCompiler.compile_json_schema",
    ),
    "vllm.v1.engine.detokenizer": (
        "FastIncrementalDetokenizer.__init__", "FastIncrementalDetokenizer.decode_next",
        "FastIncrementalDetokenizer.update",
    ),
    "vllm.v1.engine.output_processor": ("OutputProcessor.process_outputs",),
}


def _atomic_json(path: Path, value: dict) -> None:
    """Readers see a whole snapshot; no append stream or partially written JSON."""
    temporary = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def fatal_error(error: BaseException, *, phase: str) -> None:
    """Abort this test process: Python otherwise swallows sitecustomize errors."""
    detail = {"pid": os.getpid(), "status": "ERROR", "phase": phase,
              "written_at_ns": time.time_ns(), "error": type(error).__name__,
              "traceback": "".join(traceback.format_exception(error))}
    try:
        directory = Path(os.environ[ENVIRONMENT_KEY]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_json(directory / f"error-{os.getpid()}.json", detail)
    except BaseException:
        # stderr remains evidence even when the trace directory itself failed.
        traceback.print_exc()
    print(f"T04 latency probe failed ({phase}); exiting with code 70", file=sys.stderr, flush=True)
    os._exit(70)


class _Collector:
    """One process's counters; no request payload, token bytes or schema is kept."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.pid = os.getpid()
        self.created_at_ns = time.time_ns()
        self.lock = threading.Lock()
        self.local = threading.local()
        self.stop = threading.Event()
        self.stats: dict[str, dict] = {}
        self.installed: dict[str, str | None] = {}
        self.writer: threading.Thread | None = None

    def snapshot(self) -> dict:
        with self.lock:
            stats = {label: {**row, "entry_tags": dict(row["entry_tags"])}
                     for label, row in self.stats.items()}
            installed = dict(self.installed)
        return {"pid": self.pid, "status": "OK", "created_at_ns": self.created_at_ns,
                "written_at_ns": time.time_ns(), "installed": sorted(installed),
                "installed_module_files": installed, "stats": stats,
                "pending": sorted(f"{module}.{symbol}" for module, symbols in TARGETS.items()
                                  for symbol in symbols if f"{module}.{symbol}" not in installed),
                "clock": "perf_counter_ns; same-thread nested wall intervals",
                "cache_entry_tags": "unlocked observations before call; not exact cache miss/hit counts",
                "write_interval_seconds": WRITE_INTERVAL_SECONDS,
                "scope": "test-only cumulative diagnostics; not request traces or a TTFT partition"}

    def flush(self) -> None:
        _atomic_json(self.directory / f"trace-{self.pid}.json", self.snapshot())

    def start(self) -> None:
        # Initial publication happens before measurements and fails loudly.
        self.flush()

        def publish() -> None:
            while not self.stop.wait(WRITE_INTERVAL_SECONDS):
                try:
                    self.flush()
                except BaseException as error:
                    fatal_error(error, phase="background-publication")

        self.writer = threading.Thread(target=publish, name="t04-latency-snapshot", daemon=True)
        self.writer.start()

    def register(self, label: str, module_file: str | None) -> None:
        with self.lock:
            self.installed[label] = module_file
            self.stats.setdefault(label, {"count": 0, "inclusive_ns": 0, "exclusive_ns": 0,
                                          "exceptions": 0, "entry_tags": {}})

    def record(self, label: str, inclusive_ns: int, exclusive_ns: int,
               exception: bool, tag: str | None) -> None:
        with self.lock:
            row = self.stats[label]
            row["count"] += 1
            row["inclusive_ns"] += inclusive_ns
            row["exclusive_ns"] += exclusive_ns
            row["exceptions"] += int(exception)
            if tag is not None:
                row["entry_tags"][tag] = row["entry_tags"].get(tag, 0) + 1


_collector: _Collector | None = None
_finder: _ProbeFinder | None = None


def _active_collector() -> _Collector:
    """A fork gets fresh counters and its own writer, never its parent's stats."""
    global _collector
    if _collector is None:
        raise RuntimeError("latency collector was not installed")
    if _collector.pid != os.getpid():
        old = _collector
        _collector = _Collector(old.directory)
        for label, module_file in old.installed.items():
            _collector.register(label, module_file)
        _collector.start()
    return _collector


def _entry_tag(symbol: str, args: tuple, kwargs: dict) -> str | None:
    if symbol == "MixedGrammarCompiler.compile_handle":
        # Do not acquire another compiler lock or change its scheduling. The
        # subsequent native compile entry count is the stronger observation.
        handle = args[1] if len(args) > 1 else kwargs.get("handle")
        if not isinstance(handle, str):
            # Let the original validator decide invalid request semantics.
            return "context_observation_unavailable_for_non_string_handle"
        present = handle in args[0]._contexts
        return "context_present_at_entry" if present else "context_absent_at_entry"
    if symbol == "BaseRenderer._tokenize_prompt":
        return "tokenizer_class=" + type(args[0].tokenizer).__name__
    if symbol == "FastIncrementalDetokenizer.__init__":
        tokenizer = args[1] if len(args) > 1 else kwargs.get("tokenizer")
        return "tokenizer_class=" + type(tokenizer).__name__
    return None


def _wrap(original, label: str, symbol: str):
    if inspect.iscoroutinefunction(original) or inspect.isgeneratorfunction(original):
        raise TypeError(f"probe requires a synchronous non-generator method: {label}")

    @functools.wraps(original)
    def measured(*args, **kwargs):
        try:
            collector = _active_collector()
            tag = _entry_tag(symbol, args, kwargs)
            stack = getattr(collector.local, "stack", None)
            if stack is None:
                stack = collector.local.stack = []
            frame = [0]  # Sum of direct instrumented child inclusive intervals.
            stack.append(frame)
        except BaseException as error:
            fatal_error(error, phase=f"wrapper-entry:{label}")
        failed = False
        started = time.perf_counter_ns()
        try:
            return original(*args, **kwargs)
        except BaseException:
            failed = True
            raise
        finally:
            elapsed = time.perf_counter_ns() - started
            try:
                popped = stack.pop()
                if popped is not frame or elapsed < frame[0]:
                    raise RuntimeError("invalid same-thread latency nesting")
                if stack:
                    stack[-1][0] += elapsed
                # Counter lock, JSON copies and writer I/O are outside this
                # method interval. A surrounding parent can still observe
                # their cost; probe-on/off must therefore be compared.
                collector.record(label, elapsed, elapsed - frame[0], failed, tag)
            except BaseException as error:
                fatal_error(error, phase=f"wrapper-exit:{label}")

    measured.__t04_latency_probe__ = label
    return measured


def _patch_module(module) -> None:
    collector = _active_collector()
    for symbol in TARGETS[module.__name__]:
        owner = module
        parts = symbol.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        name = parts[-1]
        original = getattr(owner, name)
        label = f"{module.__name__}.{symbol}"
        existing = getattr(original, "__t04_latency_probe__", None)
        if existing not in (None, label):
            raise RuntimeError(f"unexpected existing probe on {label}")
        if existing is None:
            if not callable(original):
                raise TypeError(f"target is not callable: {label}")
            setattr(owner, name, _wrap(original, label, symbol))
        collector.register(label, getattr(module, "__file__", None))


class _ProbeLoader:
    def __init__(self, original) -> None:
        self.original = original

    def create_module(self, spec):
        return self.original.create_module(spec) if hasattr(self.original, "create_module") else None

    def exec_module(self, module) -> None:
        self.original.exec_module(module)
        try:
            _patch_module(module)
        except BaseException as error:
            fatal_error(error, phase=f"module-install:{module.__name__}")

    def __getattr__(self, name):
        return getattr(self.original, name)


class _ProbeFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        # Preserve the order and behavior of all remaining finders; target
        # imports normally resolve via PathFinder, but editable installs may
        # supply a different finder. Calling their find_spec avoids recursion.
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None:
                    if spec.loader is None or not hasattr(spec.loader, "exec_module"):
                        raise ImportError(f"unsupported target module loader: {fullname}")
                    spec.loader = _ProbeLoader(spec.loader)
                    return spec
            raise ImportError(f"latency target module was not found: {fullname}")
        except BaseException as error:
            fatal_error(error, phase=f"module-discovery:{fullname}")


def _shutdown() -> None:
    collector = _collector
    if collector is None or collector.pid != os.getpid():
        return
    collector.stop.set()
    if collector.writer is not None:
        collector.writer.join(timeout=1)
    try:
        collector.flush()
    except BaseException as error:
        fatal_error(error, phase="shutdown-publication")


def install() -> bool:
    """Arm lazy instrumentation; return False without the opt-in environment."""
    global _collector, _finder
    directory = os.environ.get(ENVIRONMENT_KEY)
    if not directory:
        return False
    if _finder is not None:
        return True
    target = Path(directory).resolve()
    target.mkdir(parents=True, exist_ok=True)
    _collector = _Collector(target)
    _finder = _ProbeFinder()
    sys.meta_path.insert(0, _finder)
    # A runner may explicitly install after some imports; bind those too.
    for name in TARGETS:
        module = sys.modules.get(name)
        if module is not None:
            _patch_module(module)
    _collector.start()
    atexit.register(_shutdown)
    return True
