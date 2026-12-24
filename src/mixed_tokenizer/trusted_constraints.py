"""Trusted translation of OpenAI-style constraints into Scheme-3 handles.

This module runs only with the original tokenizer and private permutation. The
cloud request receives the resulting opaque handle, never these source objects.
"""

from __future__ import annotations

import copy
import math
import multiprocessing
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .codec import digest_json
from .grammar_build import (
    TrustedBuildContext,
    XGrammarCapabilityError,
    _model_profile_identity,
    build_grammar,
)
from .grammar_options import (
    EXACT_GUIDANCE_SEMANTICS,
    RELAXED_GUIDANCE_SEMANTICS,
    normalize_frontend_options,
)


class GrammarCompilationTimeoutError(TimeoutError):
    """Trusted grammar compilation exceeded the request admission deadline."""


def _isolated_entry(connection) -> None:
    try:
        while True:
            try:
                request = connection.recv()
            except EOFError:
                return
            if request is None:
                return
            function, args = request
            try:
                result = function(*args)
            except Exception as error:
                response = (
                    "error",
                    type(error).__module__,
                    type(error).__qualname__,
                    str(error),
                    getattr(error, "reason", None),
                )
            else:
                response = ("result", result)
            try:
                connection.send(response)
            except (BrokenPipeError, EOFError):
                return
    finally:
        connection.close()


def _raise_isolated_error(module: str, name: str, message: str, reason) -> None:
    if (
        module == XGrammarCapabilityError.__module__
        and name == "XGrammarCapabilityError"
    ):
        raise XGrammarCapabilityError(reason)
    if module == "builtins" and name in {"ValueError", "TypeError", "RuntimeError"}:
        error_types = {
            "ValueError": ValueError,
            "TypeError": TypeError,
            "RuntimeError": RuntimeError,
        }
        raise error_types[name](message)
    raise RuntimeError(f"isolated grammar compiler raised {module}.{name}: {message}")


class _IsolatedCompiler:
    """Reuse one killable spawn worker without retaining per-request state."""

    def __init__(self) -> None:
        self._context = multiprocessing.get_context("spawn")
        self._process = None
        self._connection = None

    def _start(self) -> None:
        parent, child = self._context.Pipe(duplex=True)
        process = self._context.Process(
            target=_isolated_entry, args=(child,), daemon=True
        )
        try:
            process.start()
        except BaseException:
            child.close()
            parent.close()
            raise
        child.close()
        self._process = process
        self._connection = parent

    def _stop(self, graceful: bool) -> None:
        process, connection = self._process, self._connection
        self._process = self._connection = None
        if process is None:
            return
        if graceful and process.is_alive():
            try:
                connection.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
        process.join(timeout=5)
        connection.close()
        if not process.is_alive():
            process.close()

    def run(self, function, args: tuple, timeout_s: float):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("isolated compilation timeout must be finite and positive")
        if self._process is None:
            self._start()
        process, connection = self._process, self._connection
        try:
            connection.send((function, args))
            if connection.poll(timeout_s):
                message = connection.recv()
                if message[0] == "result":
                    return message[1]
                if message[0] == "error":
                    _raise_isolated_error(*message[1:])
                self._stop(graceful=False)
                raise RuntimeError("isolated grammar compiler returned an invalid response")
            if not process.is_alive():
                exitcode = process.exitcode
                self._stop(graceful=False)
                raise RuntimeError(
                    "isolated grammar compiler exited without a result "
                    f"({exitcode})"
                )
            raise GrammarCompilationTimeoutError(
                f"trusted grammar compilation exceeded {timeout_s:.3f} seconds"
            )
        except GrammarCompilationTimeoutError:
            self._stop(graceful=False)
            raise
        except (BrokenPipeError, EOFError, OSError) as error:
            self._stop(graceful=False)
            raise RuntimeError("isolated grammar compiler pipe failed") from error

    def close(self) -> None:
        self._stop(graceful=True)


def _run_isolated(function, args: tuple, timeout_s: float):
    """Run a standalone call for tests and non-factory users."""
    worker = _IsolatedCompiler()
    try:
        return worker.run(function, args, timeout_s)
    finally:
        worker.close()


@dataclass(frozen=True)
class GrammarSpec:
    kind: str
    source: str | dict | list
    frontend_options: dict | None = None
    semantics: str | None = None


@dataclass(frozen=True)
class CompilationRoute:
    """Per-request compilation route; never stored as a global backend lock."""

    backend: str | None = None
    target: str | None = None


def response_format_spec(response_format: Any) -> GrammarSpec | None:
    """Match vLLM's native response_format-to-structured-outputs precedence."""
    if response_format is None:
        return None
    from pydantic import TypeAdapter
    from vllm.entrypoints.generate.base.protocol import (
        AnyResponseFormat,
        structured_outputs_from_response_format,
    )

    parsed = TypeAdapter(AnyResponseFormat).validate_python(response_format)
    if parsed.type == "json_schema" and (
        parsed.json_schema is None or parsed.json_schema.json_schema is None
    ):
        raise ValueError("json_schema response_format requires a schema")
    params = structured_outputs_from_response_format(None, parsed)
    if params is None:
        return None
    if params.json_object:
        return GrammarSpec("json_object", {})
    if params.json is not None:
        return GrammarSpec("json_schema", params.json)
    if params.structural_tag is not None:
        return GrammarSpec("structural_tag", params.structural_tag)
    return None


def tools_spec(
    tools: list[dict] | None,
    tool_choice: str | dict | None,
    *,
    model: str = "qwen_3",
    parallel_tool_calls: bool | None = None,
) -> GrammarSpec | None:
    """Use the native Qwen tool-tag builder for none/auto/required/named."""
    from pydantic import TypeAdapter
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionNamedToolChoiceParam,
        ChatCompletionToolsParam,
    )
    from vllm.tool_parsers.structural_tag_registry import (
        get_model_structural_tag,
        limit_to_single_tool_call,
    )
    from vllm.tool_parsers.tool_strict_level import ToolStrictLevel

    parsed_tools = TypeAdapter(list[ChatCompletionToolsParam]).validate_python(tools or [])
    if tool_choice is None or isinstance(tool_choice, str):
        if tool_choice not in (None, "none", "auto", "required"):
            raise ValueError("unsupported tool_choice")
        parsed_choice = tool_choice
    else:
        parsed_choice = TypeAdapter(ChatCompletionNamedToolChoiceParam).validate_python(
            tool_choice
        )
    tag = get_model_structural_tag(
        model,
        parsed_tools,
        parsed_choice,
        False,
        strict_level=ToolStrictLevel.AUTO,
    )
    if tag is None:
        return None
    if parallel_tool_calls is False:
        tag = limit_to_single_tool_call(tag)
    source = tag.model_dump(mode="json", by_alias=True, exclude_none=True)
    named = not isinstance(parsed_choice, str) and parsed_choice is not None
    if parsed_choice == "required" and source["format"].get("type") == "triggered_tags":
        # OpenAI required means that a call is mandatory. Remove the optional
        # free-text prefix so a random tiny model cannot fill the token budget
        # without ever making the required call. Keep native per-tool tags and
        # parallel-call behavior intact.
        triggered = source["format"]
        if triggered.get("stop_after_first", False):
            tags = triggered["tags"]
            source["format"] = (
                tags[0]
                if len(tags) == 1
                else {"type": "or", "elements": tags}
            )
        else:
            source["format"] = {
                "type": "tags_with_separator",
                "tags": triggered["tags"],
                "separator": "",
                "at_least_one": True,
                "stop_after_first": False,
            }
    if parsed_choice == "required" or named:
        # Forced required/named tags otherwise enter the known F14 CR-CR-LF language.
        # Cap only consecutive JSON whitespace; names and argument schemas stay
        # exactly those supplied by the trusted caller.
        def cap_whitespace(node):
            if isinstance(node, dict):
                if node.get("type") == "json_schema":
                    # Qwen XML's two-byte optional whitespace still admits the
                    # F14 CR-CR-LF language on the native XGrammar frontend.
                    # Keep other reviewed native model families unchanged.
                    node["max_whitespace_cnt"] = (
                        1 if model == "qwen_3_coder" else 2
                    )
                for value in node.values():
                    cap_whitespace(value)
            elif isinstance(node, list):
                for value in node:
                    cap_whitespace(value)

        cap_whitespace(source)
    return GrammarSpec("structural_tag", source)


def _build_candidate_process(
    spec: GrammarSpec,
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    profile: Path,
    output_dir: Path,
    backend: str,
    semantics: str,
    model_profile,
    native_options,
    auto_select: bool,
    context_cache: dict | None = None,
) -> dict:
    if context_cache is None:
        context_cache = _PROCESS_CONTEXT_CACHE
    key = digest_json(
        {
            "source_dir": str(Path(source_dir).resolve()),
            "artifact": str(Path(artifact).resolve()),
            "trusted_map": str(Path(trusted_map).resolve()),
            "model_profile": _model_profile_identity(model_profile),
            "native_options": _model_profile_identity(native_options),
        }
    )
    context = context_cache.get(key)
    if context is None:
        context = TrustedBuildContext(
            source_dir, artifact, trusted_map, model_profile, native_options=native_options
        )
        context_cache[key] = context
    return build_grammar(
        context.source_dir,
        context.artifact,
        context.trusted_map,
        profile,
        spec.kind,
        spec.source,
        output_dir,
        frontend_options=spec.frontend_options,
        backend=backend,
        guidance_semantics=semantics,
        auto_select=auto_select,
        model_profile=model_profile,
        _context=context,
    )


_PROCESS_CONTEXT_CACHE = {}


class TrustedGrammarFactory:
    """Compile constraints with a factory-local model context and result LRU.

    Cached artifacts and the trusted deployment are immutable for this factory's
    lifetime. Matchers and every other request execution state remain outside it.
    """

    _CACHE_LIMIT = 256

    def __init__(
        self,
        *,
        source_dir: Path,
        artifact: Path,
        trusted_map: Path,
        profile: Path,
        output_dir: Path,
        backend: str = "xgrammar",
        model_profile=None,
        native_options=None,
        compile_timeout_s: float | None = None,
    ):
        self.source_dir = Path(source_dir)
        self.artifact = Path(artifact)
        self.trusted_map = Path(trusted_map)
        self.profile = Path(profile)
        self.output_dir = Path(output_dir)
        self.backend = backend
        self.model_profile = model_profile
        self.native_options = native_options
        self.compile_timeout_s = compile_timeout_s
        self._pid = os.getpid()
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._isolated_compiler: _IsolatedCompiler | None = None
        self._context: TrustedBuildContext | None = None
        self._context_identity: str | None = None

    def close(self) -> None:
        with self._build_lock:
            compiler, self._isolated_compiler = self._isolated_compiler, None
        if compiler is not None:
            compiler.close()

    def _current_context(self, identity: str) -> TrustedBuildContext:
        context = self._context
        if context is None or self._context_identity != identity:
            with self._build_lock:
                if self._context is None or self._context_identity != identity:
                    # Publish only a fully initialized context after every trusted
                    # input has passed its existing validation.
                    context = TrustedBuildContext(
                        self.source_dir, self.artifact, self.trusted_map,
                        self.model_profile, native_options=self.native_options,
                    )
                    self._context = context
                    self._context_identity = identity
        return self._context

    def _lookup(self, key: str, started: float) -> dict | None:
        with self._cache_lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
        if cached is None:
            return None
        result = copy.deepcopy(cached)
        result["prepare_and_export_seconds"] = time.perf_counter() - started
        return result

    @staticmethod
    def _candidates(backend: str, semantics: str | None) -> list[tuple[str, str, str]]:
        if backend not in {"xgrammar", "guidance", "auto"}:
            raise ValueError("backend must be xgrammar, guidance, or auto")
        if semantics == "exact":
            semantics = EXACT_GUIDANCE_SEMANTICS
        elif semantics == "relaxed":
            semantics = RELAXED_GUIDANCE_SEMANTICS
        if semantics not in {None, EXACT_GUIDANCE_SEMANTICS, RELAXED_GUIDANCE_SEMANTICS}:
            raise ValueError("unknown Guidance grammar semantics")
        if backend == "xgrammar":
            if semantics == RELAXED_GUIDANCE_SEMANTICS:
                raise ValueError("XGrammar supports exact semantics only")
            return [("xgrammar", EXACT_GUIDANCE_SEMANTICS, "explicit")]
        if backend == "guidance":
            effective = semantics or EXACT_GUIDANCE_SEMANTICS
            return [("guidance", effective, "explicit")]
        if semantics == RELAXED_GUIDANCE_SEMANTICS:
            return [("guidance", RELAXED_GUIDANCE_SEMANTICS, "auto")]
        fallback = semantics or EXACT_GUIDANCE_SEMANTICS
        return [
            ("xgrammar", EXACT_GUIDANCE_SEMANTICS, "auto"),
            ("guidance", fallback, "auto_fallback"),
        ]

    def _compile_candidate(
        self,
        spec: GrammarSpec,
        *,
        backend: str,
        semantics: str,
        target: str | None,
        options: dict,
        context: TrustedBuildContext,
        output_dir: Path,
        profile: Path,
        started: float,
    ) -> dict:
        direct_tail = {
            name: os.environ.get(name)
            for name in (
                "MIXED_LLG_DIRECT_TAIL_MAX_STATES",
                "MIXED_LLG_DIRECT_TAIL_MAX_DEPTH",
            )
        } if backend == "guidance" else None
        key = digest_json({
            "cache_version": "trusted-edge-backend-route-v2",
            "binding": context.identity,
            "profile": str(profile.resolve()),
            "backend": backend,
            "semantics": semantics,
            "target": target,
            "output_dir": str(output_dir.resolve()),
            "kind": spec.kind,
            "source": spec.source,
            "effective_frontend_options": options,
            "direct_tail_environment": direct_tail,
            "gzip_diagnostics": os.environ.get(
                "MIXED_GRAMMAR_GZIP_DIAGNOSTICS", "0"
            ),
        })
        cached = self._lookup(key, started)
        if cached is not None:
            if cached.get("backend") != backend or cached.get("semantics") != semantics:
                raise RuntimeError("cached grammar backend or semantics mismatch")
            return cached
        auto_select = backend == "xgrammar" and self.backend == "auto"
        with self._build_lock:
            cached = self._lookup(key, started)
            if cached is not None:
                if cached.get("backend") != backend or cached.get("semantics") != semantics:
                    raise RuntimeError("cached grammar backend or semantics mismatch")
                return cached
            if self.compile_timeout_s is None:
                built = build_grammar(
                    context.source_dir,
                    context.artifact,
                    context.trusted_map,
                    profile,
                    spec.kind,
                    spec.source,
                    output_dir,
                    frontend_options=spec.frontend_options,
                    backend=backend,
                    guidance_semantics=semantics,
                    auto_select=auto_select,
                    model_profile=self.model_profile,
                    _context=context,
                )
            else:
                remaining = self.compile_timeout_s - (time.perf_counter() - started)
                if remaining <= 0:
                    raise GrammarCompilationTimeoutError(
                        f"trusted grammar compilation exceeded "
                        f"{self.compile_timeout_s:.3f} seconds"
                    )
                if self._isolated_compiler is None:
                    self._isolated_compiler = _IsolatedCompiler()
                built = self._isolated_compiler.run(
                    _build_candidate_process,
                    (
                        spec,
                        context.source_dir,
                        context.artifact,
                        context.trusted_map,
                        profile,
                        output_dir,
                        backend,
                        semantics,
                        self.model_profile,
                        self.native_options,
                        auto_select,
                    ),
                    remaining,
                )
            if built.get("backend") != backend:
                raise RuntimeError("compiled grammar backend differs from its route")
            result = {
                "kind": spec.kind,
                **built,
                "backend": backend,
                "semantics": semantics,
            }
            with self._cache_lock:
                self._cache[key] = copy.deepcopy(result)
                self._cache.move_to_end(key)
                while len(self._cache) > self._CACHE_LIMIT:
                    self._cache.popitem(last=False)
            return result

    def compile(
        self,
        spec: GrammarSpec | None,
        *,
        route: CompilationRoute | None = None,
    ) -> dict | None:
        """Compile one independently routed request without a global backend lock."""
        if spec is None:
            return None
        if os.getpid() != self._pid:
            raise RuntimeError("TrustedGrammarFactory cannot be reused after fork")
        if route is None:
            route = CompilationRoute()
        if not isinstance(route, CompilationRoute):
            raise TypeError("route must be a CompilationRoute or None")
        backend = self.backend if route.backend is None else route.backend
        if route.target is not None and (
            not isinstance(route.target, str) or not route.target
        ):
            raise ValueError("route target must be a nonempty string or None")
        candidates = self._candidates(backend, spec.semantics)
        started = time.perf_counter()
        output_dir = Path(self.output_dir)
        profile = Path(self.profile)
        options = normalize_frontend_options(spec.kind, spec.frontend_options)
        identity = digest_json({
            "source_dir": str(self.source_dir.resolve()),
            "artifact": str(self.artifact.resolve()),
            "trusted_map": str(self.trusted_map.resolve()),
            "profile": str(profile.resolve()),
            "model_profile": _model_profile_identity(self.model_profile),
            "native_options": _model_profile_identity(self.native_options),
        })
        context = self._current_context(identity)
        fallback_reason = None
        for index, (candidate, semantics, selection) in enumerate(candidates):
            try:
                result = self._compile_candidate(
                    spec,
                    backend=candidate,
                    semantics=semantics,
                    target=route.target,
                    options=options,
                    context=context,
                    output_dir=output_dir,
                    profile=profile,
                    started=started,
                )
            except XGrammarCapabilityError as error:
                if candidate != "xgrammar" or index + 1 >= len(candidates):
                    raise
                fallback_reason = error.reason
                continue
            result = copy.deepcopy(result)
            result["selection"] = selection
            if selection == "auto_fallback":
                result["fallback_reason"] = fallback_reason
            else:
                result.pop("fallback_reason", None)
            if route.target is not None:
                result["target"] = route.target
            return result
        raise AssertionError("unreachable backend candidate sequence")

    def compile_relaxed(
        self,
        spec: GrammarSpec | None,
        *,
        route: CompilationRoute | None = None,
    ) -> dict | None:
        """Compile this request as relaxed through the normal routed lifecycle."""
        if spec is None:
            return None
        return self.compile(
            replace(spec, semantics=RELAXED_GUIDANCE_SEMANTICS), route=route
        )

    def response_format(
        self,
        response_format: Any,
        *,
        semantics: str | None = None,
        route: CompilationRoute | None = None,
    ) -> dict | None:
        spec = response_format_spec(response_format)
        if spec is not None and semantics is not None:
            spec = replace(spec, semantics=semantics)
        return self.compile(spec, route=route)

    def tools(
        self,
        tools: list[dict] | None,
        tool_choice: str | dict | None,
        *,
        model: str = "qwen_3",
        parallel_tool_calls: bool | None = None,
        semantics: str | None = None,
        route: CompilationRoute | None = None,
    ) -> dict | None:
        spec = tools_spec(
            tools,
            tool_choice,
            model=model,
            parallel_tool_calls=parallel_tool_calls,
        )
        if spec is not None and semantics is not None:
            spec = replace(spec, semantics=semantics)
        return self.compile(spec, route=route)
