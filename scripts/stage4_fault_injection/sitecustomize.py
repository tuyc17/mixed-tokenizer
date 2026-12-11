"""Test-only child-loaded fault injection for Stage-4 HTTP validation.

This module is imported through PYTHONPATH only in the owned local test service.
It never changes production source or matcher masks. Interpreter startup remains
stdlib-only; vLLM is patched only when its guidance backend is actually imported.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path

_FALSE_HANDLE = os.environ.get("STAGE4_FAULT_FALSE_HANDLE")
_EXCEPTION_HANDLE = os.environ.get("STAGE4_FAULT_EXCEPTION_HANDLE")
_EVENTS = os.environ.get("STAGE4_FAULT_EVENTS")
_TARGET = "vllm.v1.structured_output.backend_guidance"


def _mode(handle):
    if handle == _FALSE_HANDLE:
        return "false"
    if handle == _EXCEPTION_HANDLE:
        return "exception"
    return None


def _record(mode, pid, grammar_type):
    with Path(_EVENTS).open("a", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "mode": mode,
                    "accepted": True,
                    "pid": pid,
                    "grammar_type": grammar_type,
                }
            )
            + "\n"
        )


def _inject_post_consume_fault(grammar, mode):
    original_accept = grammar.accept_tokens

    def accept_tokens(request_id, tokens):
        accepted = original_accept(request_id, tokens)
        if not accepted or getattr(grammar, "_stage4_fault_fired", False):
            return accepted
        grammar._stage4_fault_fired = True
        _record(mode, os.getpid(), type(grammar).__name__)
        if mode == "exception":
            raise RuntimeError("Stage-4 private injected exception")
        return False

    grammar.accept_tokens = accept_tokens


def _install(module):
    original_compile = module.GuidanceBackend.compile_grammar
    if getattr(original_compile, "_stage4_fault_injection", False):
        return

    def compile_grammar(self, request_type, grammar_spec, *args, **kwargs):
        grammar = original_compile(self, request_type, grammar_spec, *args, **kwargs)
        mode = _mode(grammar_spec)
        if mode:
            from mixed_tokenizer.process_runtime import NativeProcessGrammar

            if isinstance(
                grammar, (module.Scheme3GuidanceGrammar, NativeProcessGrammar)
            ):
                _inject_post_consume_fault(grammar, mode)
        return grammar

    compile_grammar._stage4_fault_injection = True
    module.GuidanceBackend.compile_grammar = compile_grammar


class _GuidanceLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        create_module = getattr(self._loader, "create_module", None)
        return None if create_module is None else create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        _install(module)


class _GuidanceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != _TARGET:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _GuidanceLoader(spec.loader)
        return spec


if _EVENTS and (_FALSE_HANDLE or _EXCEPTION_HANDLE):
    loaded = sys.modules.get(_TARGET)
    if loaded is not None:
        _install(loaded)
    else:
        sys.meta_path.insert(0, _GuidanceFinder())
