"""Trusted profile-driven thinking grammar with an optional character budget."""
from __future__ import annotations

import copy
import json
from dataclasses import replace

from .trusted_constraints import GrammarSpec, response_format_spec

THINK_END = "</think>"


def _validate_thinking_max_chars(value: int | None) -> int | None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("thinking_max_chars must be a non-negative integer or None")
    return value


def _markers(
    thinking_end: str,
    response_open: str,
    response_close: str,
    *,
    allow_response_close_only: bool = False,
) -> None:
    for name, value in (
        ("thinking_end", thinking_end),
        ("response_open", response_open),
        ("response_close", response_close),
    ):
        if not isinstance(value, str) or (name == "thinking_end" and not value):
            raise ValueError(f"{name} must be a {'nonempty ' if name == 'thinking_end' else ''}string")
    if type(allow_response_close_only) is not bool:
        raise TypeError("allow_response_close_only must be bool")
    close_only_for_already_open_response = (
        allow_response_close_only and not response_open and bool(response_close)
    )
    if (
        bool(response_open) != bool(response_close)
        and not close_only_for_already_open_response
    ):
        raise ValueError("response_open and response_close must be supplied together")


def _thinking_end(thinking_end_token_id: int | None, thinking_end: str) -> str | dict:
    if thinking_end_token_id is not None and (
        type(thinking_end_token_id) is not int
        or not 0 <= thinking_end_token_id <= 2_147_483_647
    ):
        raise ValueError("thinking_end_token_id must be a non-negative integer or None")
    return (
        {"type": "token", "token": thinking_end_token_id}
        if thinking_end_token_id is not None
        else thinking_end
    )


def _thinking_content(thinking_max_chars: int | None, thinking_end: str) -> dict:
    content = {"type": "any_text", "excludes": [thinking_end, "\r"]}
    if thinking_max_chars is not None:
        content["max_chars"] = thinking_max_chars
    return content


def _response_node(
    body: dict, *, response_open: str, response_close: str, prompt_open: bool = False
) -> dict:
    """Wrap a whole-output Kimi XTML response, or close an already-open one."""
    if response_open:
        return {
            "type": "tag",
            "begin": response_open,
            "content": copy.deepcopy(body),
            "end": response_close,
        }
    if prompt_open and response_close:
        return {
            "type": "tag",
            "begin": "",
            "content": copy.deepcopy(body),
            "end": response_close,
        }
    return copy.deepcopy(body)


def _thinking_format(
    body: dict,
    thinking_max_chars: int | None,
    thinking_end_token_id: int | None,
    *,
    thinking_end: str = THINK_END,
    response_open: str = "",
    response_close: str = "",
) -> dict:
    _markers(thinking_end, response_open, response_close)
    return {
        "type": "sequence",
        "elements": [
            {
                "type": "tag",
                "begin": "",
                "content": _thinking_content(thinking_max_chars, thinking_end),
                "end": _thinking_end(thinking_end_token_id, thinking_end),
            },
            _response_node(
                body, response_open=response_open, response_close=response_close
            ),
        ],
    }


def _with_token_markers(
    spec: GrammarSpec, token_marker_ids: dict[str, tuple[int, ...]] | None
) -> GrammarSpec:
    """Bind control literals to explicit IDs for backends without jump decoding."""
    if token_marker_ids is None:
        return spec
    if not isinstance(token_marker_ids, dict):
        raise TypeError("token_marker_ids must be a dictionary or None")
    bound = {}
    for literal, ids in token_marker_ids.items():
        if not isinstance(literal, str) or not literal:
            raise ValueError("token marker literals must be nonempty strings")
        if (
            not isinstance(ids, (list, tuple))
            or not ids
            or any(type(token) is not int or not 0 <= token <= 2_147_483_647 for token in ids)
        ):
            raise ValueError("token marker IDs must be nonempty exact integer sequences")
        bound[literal] = tuple(ids)
    if spec.kind != "structural_tag":
        return spec
    source = copy.deepcopy(spec.source)
    if isinstance(source, str):
        source = json.loads(source)

    def tokens(literal):
        return [{"type": "token", "token": token} for token in bound[literal]]

    def bind(node):
        if isinstance(node, list):
            for child in node:
                bind(child)
            return
        if not isinstance(node, dict):
            return
        if node.get("type") == "tag":
            begin, end = node.get("begin"), node.get("end")
            begin_bound = isinstance(begin, str) and begin in bound
            end_bound = isinstance(end, str) and end in bound
            if begin_bound or end_bound:
                if not (begin_bound or begin == "") or not (end_bound or end == ""):
                    raise ValueError("partially bound non-empty tag markers are unsupported")
                content = node.get("content")
                bind(content)
                node.clear()
                node.update({
                    "type": "sequence",
                    "elements": [
                        *(tokens(begin) if begin_bound else []),
                        content,
                        *(tokens(end) if end_bound else []),
                    ],
                })
                return
        for value in node.values():
            bind(value)

    bind(source)
    return replace(spec, source=source)


def thinking_json_spec(
    schema: dict,
    *,
    prompt_state: str,
    thinking_max_chars: int | None = None,
    thinking_end_token_id: int | None = None,
    thinking_end: str = THINK_END,
    response_open: str = "",
    response_close: str = "",
    token_marker_ids: dict[str, tuple[int, ...]] | None = None,
) -> GrammarSpec:
    """Compile JSON after an open/closed profile-specific reasoning channel."""
    thinking_max_chars = _validate_thinking_max_chars(thinking_max_chars)
    if prompt_state not in {"open", "closed"}:
        raise ValueError("prompt_state must be 'open' or 'closed'")
    # A closed prompt already contains response_open. Only its closing marker
    # belongs to generated output; open prompts still require the complete pair.
    _markers(
        thinking_end,
        response_open,
        response_close,
        allow_response_close_only=prompt_state == "closed",
    )
    body = {
        "type": "json_schema",
        "json_schema": schema,
        "max_whitespace_cnt": 2,
    }
    if prompt_state == "closed":
        if not response_close:
            return GrammarSpec("json_schema", schema)
        return _with_token_markers(
            GrammarSpec(
                "structural_tag",
                {
                    "type": "structural_tag",
                    "format": _response_node(
                        body,
                        response_open="",
                        response_close=response_close,
                        prompt_open=True,
                    ),
                },
            ),
            token_marker_ids,
        )
    return _with_token_markers(
        GrammarSpec(
            "structural_tag",
            {
                "type": "structural_tag",
                "format": _thinking_format(
                    body,
                    thinking_max_chars,
                    thinking_end_token_id,
                    thinking_end=thinking_end,
                    response_open=response_open,
                    response_close=response_close,
                ),
            },
        ),
        token_marker_ids,
    )


def native_thinking_response_spec(
    response_format: dict,
    *,
    prompt_state: str,
    enable_in_reasoning: bool,
    thinking_max_chars: int | None = None,
    thinking_end_token_id: int | None = None,
    thinking_end: str = THINK_END,
    response_open: str = "",
    response_close: str = "",
    token_marker_ids: dict[str, tuple[int, ...]] | None = None,
) -> GrammarSpec:
    """Apply body grammar after reasoning, or to whole raw output when enabled."""
    thinking_max_chars = _validate_thinking_max_chars(thinking_max_chars)
    _markers(thinking_end, response_open, response_close)
    body = response_format_spec(response_format)
    if body is None:
        raise ValueError("native thinking requires a structured response format")
    if prompt_state not in {"open", "closed"}:
        raise ValueError("prompt_state must be 'open' or 'closed'")
    if body.kind not in {"json_schema", "structural_tag"}:
        raise ValueError("native thinking supports json_schema and structural_tag")
    if not enable_in_reasoning:
        if not response_close:
            return body
        if body.kind == "json_schema":
            body_node = {
                "type": "json_schema",
                "json_schema": body.source,
                "max_whitespace_cnt": 2,
            }
        else:
            body_source = (
                json.loads(body.source) if isinstance(body.source, str) else body.source
            )
            if (
                not isinstance(body_source, dict)
                or body_source.get("type") != "structural_tag"
            ):
                raise ValueError("invalid native structural_tag source")
            body_node = body_source["format"]
        return _with_token_markers(
            GrammarSpec(
                "structural_tag",
                {
                    "type": "structural_tag",
                    "format": _response_node(
                        body_node,
                        response_open=response_open if prompt_state == "open" else "",
                        response_close=response_close,
                        prompt_open=prompt_state == "closed",
                    ),
                },
                frontend_options=(
                    body.frontend_options if body.kind == "structural_tag" else None
                ),
                semantics=body.semantics,
            ),
            token_marker_ids,
        )
    if body.kind == "json_schema":
        wrapped = thinking_json_spec(
            body.source,
            prompt_state=prompt_state,
            thinking_max_chars=thinking_max_chars,
            thinking_end_token_id=thinking_end_token_id,
            thinking_end=thinking_end,
            response_open=response_open if prompt_state == "open" else "",
            response_close=response_close,
            token_marker_ids=token_marker_ids,
        )
        return replace(
            wrapped,
            semantics=body.semantics,
            frontend_options=(
                body.frontend_options
                if wrapped.kind == body.kind
                else wrapped.frontend_options
            ),
        )
    if body.kind != "structural_tag":
        raise ValueError("native thinking supports json_schema and structural_tag")
    body_source = json.loads(body.source) if isinstance(body.source, str) else body.source
    if not isinstance(body_source, dict) or body_source.get("type") != "structural_tag":
        raise ValueError("invalid native structural_tag source")
    if prompt_state == "closed":
        if not response_close:
            return body
        format_node = _response_node(
            body_source["format"],
            response_open="",
            response_close=response_close,
            prompt_open=True,
        )
    else:
        format_node = _thinking_format(
            body_source["format"],
            thinking_max_chars,
            thinking_end_token_id,
            thinking_end=thinking_end,
            response_open=response_open,
            response_close=response_close,
        )
    return _with_token_markers(
        GrammarSpec(
            "structural_tag",
            {"type": "structural_tag", "format": format_node},
            frontend_options=body.frontend_options,
            semantics=body.semantics,
        ),
        token_marker_ids,
    )
