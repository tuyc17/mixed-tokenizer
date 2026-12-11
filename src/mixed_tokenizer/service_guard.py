"""Request capability gate installed through vLLM's --middleware interface."""

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from .media import MEDIA_INPUT_PREFIX
from .policy import MixedServicePolicy
from .transport import INPUT_PREFIX, carrier_to_bytes

# Backward-compatible local fixture constants; runtime policy comes from policy.py.
DEFAULT_SERVICE_POLICY = MixedServicePolicy()
MAX_MIXED_COMPLETION_TOKENS = DEFAULT_SERVICE_POLICY.max_completion_tokens
MAX_MIXED_COMPLETION_PROMPTS = DEFAULT_SERVICE_POLICY.max_completion_prompts
MAX_MIXED_COMPLETION_N = DEFAULT_SERVICE_POLICY.max_completion_n
MAX_MIXED_COMPLETION_SEQUENCES = DEFAULT_SERVICE_POLICY.max_completion_sequences
MAX_MIXED_COMPLETION_WORK_TOKENS = DEFAULT_SERVICE_POLICY.max_completion_work_tokens
MAX_MIXED_REQUEST_BODY_BYTES = DEFAULT_SERVICE_POLICY.max_request_body_bytes
MAX_MIXED_STOP_STRINGS = DEFAULT_SERVICE_POLICY.max_stop_strings
MAX_MIXED_STOP_BYTES = DEFAULT_SERVICE_POLICY.max_stop_bytes
MAX_MIXED_ABORT_REQUEST_IDS = DEFAULT_SERVICE_POLICY.max_abort_request_ids


async def _bounded_request_body(request, maximum: int | None = None) -> bytes:
    """Buffer an accepted body once, rejecting oversized streams mid-flight."""
    limit = MAX_MIXED_REQUEST_BODY_BYTES if maximum is None else maximum
    if type(limit) is not int or limit <= 0:
        raise ValueError("request body limit must be a positive integer")
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            declared_size = int(declared, 10)
        except ValueError:
            raise ValueError("invalid request content length") from None
        if declared_size < 0 or declared_size > limit:
            raise ValueError("request body exceeds the demo size limit")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise ValueError("request body exceeds the demo size limit")
        body.extend(chunk)
    raw = bytes(body)
    # BaseHTTPMiddleware's cached-request contract replays _body downstream.
    # Set it only after complete validation; stream() alone would replay empty.
    request._body = raw
    return raw


def _request_integer(
    body: dict, key: str, default: int, maximum: int, *, minimum: int = 0
) -> int:
    value = body.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{key} exceeds the mixed-service integer policy")
    return value


def validate_completion_request(
    body: object, *, policy: MixedServicePolicy | None = None
) -> None:
    """Reject unsupported features and enforce operator-controlled resources."""
    policy = MixedServicePolicy.from_env() if policy is None else policy
    if not isinstance(policy, MixedServicePolicy):
        raise TypeError("policy must be a MixedServicePolicy")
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
            or not handle.startswith(("mgram_", "lgram_"))
            or any(char not in "0123456789abcdef" for char in handle[6:])
        ):
            raise ValueError("invalid prepared Grammar handle")
    prompts = body.get("prompt")
    prompts = prompts if isinstance(prompts, list) else [prompts]
    if not prompts or any(
        not isinstance(p, str) or not p.startswith((INPUT_PREFIX, MEDIA_INPUT_PREFIX))
        for p in prompts
    ):
        raise ValueError(
            "prompt must contain mixed envelopes, not raw text or token IDs"
        )
    max_tokens = _request_integer(
        body, "max_tokens", 16, policy.max_completion_tokens, minimum=1
    )
    min_tokens = _request_integer(body, "min_tokens", 0, policy.max_completion_tokens)
    completions = _request_integer(body, "n", 1, policy.max_completion_n, minimum=1)
    sequences = len(prompts) * completions
    if structured is not None:
        from .process_runtime import process_isolation_enabled

        if process_isolation_enabled() and (min_tokens > 0 or body.get("ignore_eos")):
            # The failure domain finishes a failed request; it does not guarantee
            # pre-model descheduling that could keep sampling under these flags.
            raise ValueError(
                "isolated Scheme-3 does not support ignore_eos or min_tokens"
            )
    if (
        min_tokens > max_tokens
        or len(prompts) > policy.max_completion_prompts
        or sequences > policy.max_completion_sequences
        or sequences * max_tokens > policy.max_completion_work_tokens
    ):
        raise ValueError("request exceeds the mixed-service generation work limit")
    stop = body.get("stop")
    if stop is not None:
        stops = [stop] if isinstance(stop, str) else stop
        if not isinstance(stops, list) or len(stops) > policy.max_stop_strings:
            raise ValueError("invalid mixed stop string list")
        for value in stops:
            if not isinstance(value, str) or not value:
                raise ValueError("mixed stop strings must be non-empty carriers")
            # One carrier code point is one mixed byte. This validates both the
            # alphabet and the bound without exposing or decoding plaintext.
            if len(carrier_to_bytes(value)) > policy.max_stop_bytes:
                raise ValueError("mixed stop string exceeds the demo size limit")
    if body.get("echo"):
        raise ValueError("echo of the transport envelope is unsupported")
    if body.get("logprobs") is not None:
        raise ValueError("logprob text rendering is not yet adapted")


def validate_abort_request(
    body: dict, *, policy: MixedServicePolicy | None = None
) -> None:
    """Adapt the existing native abort route without accepting prompt content."""
    policy = MixedServicePolicy.from_env() if policy is None else policy
    if not isinstance(policy, MixedServicePolicy):
        raise TypeError("policy must be a MixedServicePolicy")
    if not isinstance(body, dict) or set(body) != {"request_ids"}:
        raise ValueError("abort requires exactly request_ids")
    request_ids = body["request_ids"]
    if (
        not isinstance(request_ids, list)
        or not 1 <= len(request_ids) <= policy.max_abort_request_ids
    ):
        raise ValueError("invalid abort request ID list")
    for value in request_ids:
        if (
            not isinstance(value, str)
            or not 1 <= len(value) <= 256
            or not value.isascii()
            or any(not (char.isalnum() or char in "-_.:") for char in value)
        ):
            raise ValueError("invalid abort request ID")


class MixedRequestGuard(BaseHTTPMiddleware):
    """Leave successful requests to the unmodified native completion handler."""

    def __init__(self, app, *, policy: MixedServicePolicy | None = None):
        super().__init__(app)
        self.policy = MixedServicePolicy.from_env() if policy is None else policy
        if not isinstance(self.policy, MixedServicePolicy):
            raise TypeError("policy must be a MixedServicePolicy")

    async def dispatch(self, request, call_next):
        if request.method != "POST":
            return await call_next(request)
        if request.url.path not in {
            "/v1/completions",
            "/tokenize",
            "/inference/v1/abort_requests",
        }:
            return JSONResponse(
                {"error": {"message": "endpoint is outside T02 capabilities"}},
                status_code=400,
            )
        try:
            await _bounded_request_body(request, self.policy.max_request_body_bytes)
            body = await request.json()
            if request.url.path == "/v1/completions":
                validate_completion_request(body, policy=self.policy)
            elif request.url.path == "/inference/v1/abort_requests":
                validate_abort_request(body, policy=self.policy)
            else:
                if (
                    not isinstance(body, dict)
                    or body.keys()
                    - {"model", "prompt", "add_special_tokens", "return_token_strs"}
                    or not isinstance(body.get("prompt"), str)
                    or not body["prompt"].startswith((INPUT_PREFIX, MEDIA_INPUT_PREFIX))
                ):
                    raise ValueError("tokenize endpoint requires an envelope prompt")
        except (ValueError, TypeError):
            # Never echo a rejected plaintext body into errors or logs.
            return JSONResponse(
                {"error": {"message": "invalid or unsupported mixed-mode request"}},
                status_code=400,
            )
        return await call_next(request)
