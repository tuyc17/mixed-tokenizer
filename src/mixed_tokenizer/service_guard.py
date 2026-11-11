"""Request capability gate installed through vLLM's --middleware interface."""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from .transport import INPUT_PREFIX, MAX_INPUT_BYTES


def validate_completion_request(body: object) -> None:
    """Reject features whose original string semantics are not adapted yet."""
    if not isinstance(body, dict):
        raise ValueError("request must be a JSON object")  # noqa: TRY004 -- malformed HTTP payload
    supported = {
        "model",
        "prompt",
        "max_tokens",
        "min_tokens",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stream",
        "stream_options",
        "return_token_ids",
        "stop_token_ids",
        "ignore_eos",
        "skip_special_tokens",
        "spaces_between_special_tokens",
        "include_stop_str_in_output",
        "n",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "stop",
        "echo",
        "logprobs",
        "allowed_token_ids",
        "structured_outputs",
    }
    if body.keys() - supported:
        raise ValueError("request contains options outside the demo capability set")
    structured = body.get("structured_outputs")
    if structured is not None:
        # T03 adds only an opaque prepared-artifact handle. Parsing a raw schema
        # here would bypass the reviewed byte-IR path. The backend subsequently
        # verifies the file digest/profile/capability and builds a fresh Matcher.
        if not isinstance(structured, dict) or set(structured) != {
            "serialized_grammar_handle"
        }:
            raise ValueError("mixed constraints require one prepared Grammar handle")
        handle = structured["serialized_grammar_handle"]
        if (
            not isinstance(handle, str)
            or len(handle) != 70
            or not handle.startswith("mgram_")
            or any(char not in "0123456789abcdef" for char in handle[6:])
        ):
            raise ValueError("invalid prepared Grammar handle")
    prompts = body.get("prompt")
    prompts = prompts if isinstance(prompts, list) else [prompts]
    if not prompts or any(
        not isinstance(p, str) or not p.startswith(INPUT_PREFIX) for p in prompts
    ):
        raise ValueError(
            "prompt must contain mixed envelopes, not raw text or token IDs"
        )
    if body.get("stop") not in (None, [], ""):
        # Byte search and original Unicode replacement decoding differ for
        # malformed model output. Do not silently claim native text-stop parity.
        raise ValueError("T02 supports stop_token_ids; text stop is not yet supported")
    if body.get("echo"):
        raise ValueError("echo of the transport envelope is unsupported")
    if body.get("logprobs") is not None:
        raise ValueError("logprob text rendering is not yet adapted")


class MixedRequestGuard(BaseHTTPMiddleware):
    """Leave successful requests to the unmodified native completion handler."""

    async def dispatch(self, request, call_next):
        if request.method != "POST":
            return await call_next(request)
        if request.url.path not in {"/v1/completions", "/tokenize"}:
            return JSONResponse(
                {"error": {"message": "endpoint is outside T02 capabilities"}},
                status_code=400,
            )
        try:
            raw = await request.body()
            if len(raw) > 2 * MAX_INPUT_BYTES:
                raise ValueError("request body exceeds the demo size limit")
            body = await request.json()
            if request.url.path == "/v1/completions":
                validate_completion_request(body)
            else:
                if (
                    not isinstance(body, dict)
                    or body.keys()
                    - {"model", "prompt", "add_special_tokens", "return_token_strs"}
                    or not isinstance(body.get("prompt"), str)
                    or not body["prompt"].startswith(INPUT_PREFIX)
                ):
                    raise ValueError("tokenize endpoint requires an envelope prompt")
        except (ValueError, TypeError):
            # Never echo a rejected plaintext body into errors or logs.
            return JSONResponse(
                {"error": {"message": "invalid or unsupported mixed-mode request"}},
                status_code=400,
            )
        return await call_next(request)
