"""Trusted translation of OpenAI-style constraints into Scheme-3 handles.

This module runs only with the original tokenizer and private permutation. The
cloud request receives the resulting opaque handle, never these source objects.
"""

from __future__ import annotations

import copy
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .codec import digest_json
from .grammar_build import TrustedBuildContext, _model_profile_identity, build_grammar
from .grammar_options import normalize_frontend_options


@dataclass(frozen=True)
class GrammarSpec:
    kind: str
    source: str | dict | list
    frontend_options: dict | None = None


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
    ):
        self.source_dir = Path(source_dir)
        self.artifact = Path(artifact)
        self.trusted_map = Path(trusted_map)
        self.profile = Path(profile)
        self.output_dir = Path(output_dir)
        self.backend = backend
        self.model_profile = model_profile
        self._pid = os.getpid()
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._build_lock = threading.Lock()
        self._context: TrustedBuildContext | None = None
        self._context_identity: str | None = None

    def _current_context(self, identity: str) -> TrustedBuildContext:
        context = self._context
        if context is None or self._context_identity != identity:
            with self._build_lock:
                if self._context is None or self._context_identity != identity:
                    # Publish only a fully initialized context after every trusted
                    # input has passed its existing validation.
                    context = TrustedBuildContext(
                        self.source_dir, self.artifact, self.trusted_map,
                        self.model_profile,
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

    def compile(self, spec: GrammarSpec | None) -> dict | None:
        if spec is None:
            return None
        if os.getpid() != self._pid:
            raise RuntimeError("TrustedGrammarFactory cannot be reused after fork")
        started = time.perf_counter()
        backend = self.backend
        if backend not in {"xgrammar", "guidance", "auto"}:
            raise ValueError("backend must be xgrammar, guidance, or auto")
        output_dir = Path(self.output_dir)
        profile = Path(self.profile)
        options = normalize_frontend_options(spec.kind, spec.frontend_options)
        identity = digest_json({
            "source_dir": str(self.source_dir.resolve()),
            "artifact": str(self.artifact.resolve()),
            "trusted_map": str(self.trusted_map.resolve()),
            "profile": str(profile.resolve()),
            "model_profile": _model_profile_identity(self.model_profile),
        })
        context = self._current_context(identity)
        direct_tail = {
            name: os.environ.get(name)
            for name in (
                "MIXED_LLG_DIRECT_TAIL_MAX_STATES",
                "MIXED_LLG_DIRECT_TAIL_MAX_DEPTH",
            )
        } if backend in {"guidance", "auto"} else None
        key = digest_json({
            "cache_version": "trusted-xgrammar-edge-v1",
            "binding": context.identity,
            "profile": str(profile.resolve()),
            "backend": backend,
            "output_dir": str(output_dir.resolve()),
            "kind": spec.kind,
            "source": spec.source,
            "effective_frontend_options": options,
            "direct_tail_environment": direct_tail,
            "gzip_diagnostics": os.environ.get(
                "MIXED_GRAMMAR_GZIP_DIAGNOSTICS", "0"
            ) if backend in {"xgrammar", "auto"} else None,
        })
        cached = self._lookup(key, started)
        if cached is not None:
            return cached
        with self._build_lock:
            cached = self._lookup(key, started)
            if cached is not None:
                return cached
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
                model_profile=self.model_profile,
                _context=context,
            )
            result = {"kind": spec.kind, **built}
            with self._cache_lock:
                self._cache[key] = copy.deepcopy(result)
                self._cache.move_to_end(key)
                while len(self._cache) > self._CACHE_LIMIT:
                    self._cache.popitem(last=False)
            return result

    def response_format(self, response_format: Any) -> dict | None:
        return self.compile(response_format_spec(response_format))

    def tools(
        self,
        tools: list[dict] | None,
        tool_choice: str | dict | None,
        *,
        model: str = "qwen_3",
        parallel_tool_calls: bool | None = None,
    ) -> dict | None:
        return self.compile(
            tools_spec(
                tools,
                tool_choice,
                model=model,
                parallel_tool_calls=parallel_tool_calls,
            )
        )