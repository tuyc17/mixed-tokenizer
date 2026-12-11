"""P4-only lossless OpenAI response capture and stock native display replay.

Transport text is retained for independent carrier/inverse-byte audits.  Native
semantic display is derived only from original token IDs, real prompt IDs and
request sampling metadata.  Parsed chat content is never overwritten by raw
markup; parser suppression or tool/reasoning side channels fail closed here.
"""
from __future__ import annotations

import copy

from mixed_tokenizer.frontend import TrustedNativeOutputDecoder


def _token_ids(value, label: str, *, nonempty: bool = False) -> list[int]:
    if not isinstance(value, list) or any(
        type(token_id) is not int or token_id < 0 for token_id in value
    ):
        raise AssertionError(f"missing or invalid {label}")
    if nonempty and not value:
        raise AssertionError(f"empty required {label}")
    return list(value)


def _sampling_params(payload: dict, *, stream: bool):
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    max_tokens = payload.get("max_tokens")
    if type(max_tokens) is not int or max_tokens <= 0:
        raise AssertionError("P4 native replay requires a positive max_tokens")
    stop_token_ids = payload.get("stop_token_ids")
    if stop_token_ids is not None:
        stop_token_ids = _token_ids(stop_token_ids, "stop_token_ids")
    for field, default in (
        ("ignore_eos", False),
        ("skip_special_tokens", True),
        ("spaces_between_special_tokens", True),
        ("include_stop_str_in_output", False),
    ):
        if type(payload.get(field, default)) is not bool:
            raise AssertionError(f"invalid {field}")
    return SamplingParams(
        max_tokens=max_tokens,
        temperature=payload.get("temperature", 1.0),
        seed=payload.get("seed"),
        stop=payload.get("stop"),
        stop_token_ids=stop_token_ids,
        min_tokens=payload.get("min_tokens", 0),
        ignore_eos=payload.get("ignore_eos", False),
        skip_special_tokens=payload.get("skip_special_tokens", True),
        spaces_between_special_tokens=payload.get(
            "spaces_between_special_tokens", True
        ),
        include_stop_str_in_output=payload.get(
            "include_stop_str_in_output", False
        ),
        output_kind=(
            RequestOutputKind.DELTA if stream else RequestOutputKind.FINAL_ONLY
        ),
    )


def _native_chat_container(choice: dict, *, stream: bool) -> dict:
    key = "delta" if stream else "message"
    container = choice.get(key)
    if container is None:
        return {}
    if not isinstance(container, dict):
        raise AssertionError(f"native chat choice is missing an object {key}")
    return container


def _choice_text(mode: str, choice: dict, *, stream: bool) -> str:
    if mode == "native":
        content = _native_chat_container(choice, stream=stream).get("content")
        if content is None:
            return ""
        if type(content) is not str:
            raise AssertionError("native chat content is not text")
        return content
    if mode != "mixed":
        raise ValueError(f"unknown P4 mode: {mode}")
    if "text" not in choice or type(choice["text"]) is not str:
        raise AssertionError("mixed completion choice is missing text")
    return choice["text"]


def _guard_native_parser(mode: str, payload: dict, choice: dict, *, stream: bool):
    if mode != "native":
        return
    if payload.get("include_reasoning") is False:
        raise RuntimeError(
            "P4 native-ID display fails closed for include_reasoning=False; "
            "parser-aware ID suppression is required"
        )
    container = _native_chat_container(choice, stream=stream)
    for field in ("reasoning_content", "tool_calls"):
        if container.get(field):
            raise RuntimeError(
                f"P4 raw display is separate from parsed {field}; "
                "an explicit native parser replay is required before parity"
            )


def _replay_native_openai_impl(
    tokenizer,
    payload: dict,
    *,
    mode: str,
    stream: bool,
    response: dict | None = None,
    events: list[dict] | None = None,
    request_id: str = "p4-native-output",
) -> dict:
    """Retain raw JSON/SSE records and derive display from original IDs only."""
    if (response is None) == (events is None):
        raise ValueError("supply exactly one of response or events")
    if stream != (events is not None) or payload.get("stream") is not stream:
        raise AssertionError("stream response and request metadata disagree")
    source_events = events if stream else [response]
    if not isinstance(source_events, list) or not source_events:
        raise AssertionError("P4 response has no events")
    records = []
    prompt_ids = None
    finished = False
    finish_reason = None
    stop_reason = None
    for event_index, event in enumerate(source_events):
        if not isinstance(event, dict) or not isinstance(event.get("choices"), list):
            raise AssertionError("P4 response event is missing choices")
        for choice in event["choices"]:
            if finished:
                raise AssertionError("P4 response emitted a choice after its final event")
            if len(event["choices"]) != 1 or choice.get("index") != 0:
                raise AssertionError("P4 native replay requires exactly choice zero")
            _guard_native_parser(mode, payload, choice, stream=stream)
            current_prompt = choice.get("prompt_token_ids")
            if current_prompt is None:
                current_prompt = event.get("prompt_token_ids")
            if current_prompt is None and not records:
                raise AssertionError("first P4 choice event is missing prompt_token_ids")
            if current_prompt is not None:
                current_prompt = _token_ids(
                    current_prompt, "prompt_token_ids", nonempty=True
                )
                if prompt_ids not in (None, current_prompt):
                    raise AssertionError("P4 prompt_token_ids changed within a response")
                prompt_ids = current_prompt
            current_finish = choice.get("finish_reason")
            if current_finish is not None and type(current_finish) is not str:
                raise AssertionError("invalid P4 finish_reason")
            delta = _native_chat_container(choice, stream=True) if stream else {}
            token_ids_present = "token_ids" in choice
            # vLLM chat_completion/serving.py emits exactly one initial role-
            # only chunk before RequestOutput deltas. It has event-level prompt
            # IDs and no choice token_ids field; this is not an output-ID delta.
            role_only = (
                mode == "native" and stream and event_index == 0 and not records
                and current_finish is None and not token_ids_present
                and choice.get("prompt_token_ids") is None
                and event.get("prompt_token_ids") is not None
                and delta.get("role") == "assistant" and delta.get("content") == ""
                and not delta.get("reasoning_content") and not delta.get("tool_calls")
                and set(delta) <= {"role", "content"}
            )
            token_ids = [] if role_only else _token_ids(
                choice.get("token_ids"), "choice token_ids"
            )
            text = _choice_text(mode, choice, stream=stream)
            records.append(
                {
                    "event_index": event_index,
                    "index": 0,
                    "text": text,
                    "token_ids": token_ids,
                    "prompt_token_ids": current_prompt,
                    "finish_reason": current_finish,
                    "stop_reason": choice.get("stop_reason"),
                    "role_only": role_only,
                    "token_ids_present": token_ids_present,
                    "raw_event": copy.deepcopy(event),
                }
            )
            if current_finish is not None:
                finished = True
                finish_reason = current_finish
                stop_reason = choice.get("stop_reason")
    if not records or prompt_ids is None or not finished:
        raise AssertionError("P4 response is missing prompt IDs or its final choice")
    output_ids = [
        token_id for record in records for token_id in record["token_ids"]
    ]
    if not output_ids:
        raise AssertionError("P4 response has empty original output token IDs")

    decoder = TrustedNativeOutputDecoder(
        tokenizer,
        request_id=request_id,
        prompt_token_ids=prompt_ids,
        sampling_params=_sampling_params(payload, stream=stream),
    )
    final_empty_stop = bool(
        stream and records[-1]["finish_reason"] == "stop"
        and not records[-1]["token_ids"]
    )
    last_token_event = next(
        (
            index for index in range(len(records) - 1, -1, -1)
            if records[index]["token_ids"]
        ),
        None,
    )
    native_frames = []
    for index, record in enumerate(records):
        if record["role_only"]:
            assert index == 0 and not record["token_ids"]
            native_frames.append("")
            continue
        event_finished = record["finish_reason"] is not None
        if final_empty_stop and index == last_token_event:
            native_frames.append(
                decoder.feed_token_ids(
                    record["token_ids"],
                    finished=True,
                    stop_terminated=True,
                    delta=True,
                )
            )
            continue
        if decoder.finished:
            assert final_empty_stop and not record["token_ids"]
            native_frames.append("")
            continue
        native_frames.append(
            decoder.feed_token_ids(
                record["token_ids"],
                finished=event_finished,
                stop_terminated=event_finished and record["finish_reason"] == "stop",
                delta=stream,
            )
        )
    return {
        "native_text": "".join(native_frames) if stream else native_frames[-1],
        "native_frames": native_frames,
        "native_display_contract": "stock_vllm_incremental_from_original_token_ids",
        "output_ids": output_ids,
        "prompt_token_ids": prompt_ids,
        "response_text": "".join(record["text"] for record in records),
        "finish_reason": finish_reason,
        "stop_reason": stop_reason,
        "events": records,
    }

def replay_native_openai(
    tokenizer, payload: dict, *, mode: str, stream: bool,
    response: dict | None = None, events: list[dict] | None = None,
    request_id: str = "p4-native-output",
) -> dict:
    """Preserve raw transport events on failure without changing error types."""
    try:
        return _replay_native_openai_impl(
            tokenizer, payload, mode=mode, stream=stream, response=response,
            events=events, request_id=request_id,
        )
    except Exception as error:
        raw_events = [response] if response is not None else events
        if raw_events is not None:
            error.p4_raw_events = copy.deepcopy(raw_events)
            error.p4_replay_mode = mode
            error.p4_replay_stream = stream
            error.p4_request_id = request_id
        raise
