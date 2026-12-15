"""Parent-side Scheme-3 native process supervision.

Only opaque prepared handles and a verified mixed deployment directory cross
into a spawned worker. No native tokenizer bytes, schemas, permutations, or
native matcher objects cross the process boundary.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import multiprocessing
import os
import threading
import time
import uuid
import weakref
from dataclasses import dataclass
from multiprocessing.connection import wait
from pathlib import Path
from typing import Any

import torch

from .native_worker import MAX_FRAME_BYTES, PROTOCOL_VERSION, _worker_main

_PROCESS_ENV = "MIXED_GRAMMAR_PROCESS_ISOLATION"
_STARTUP_ENV = "MIXED_GRAMMAR_WORKER_STARTUP_DEADLINE_S"
_CALL_ENV = "MIXED_GRAMMAR_WORKER_CALL_DEADLINE_S"
_PROCESS_CAP_ENV = "MIXED_GRAMMAR_WORKER_MAX_PROCESSES"
_AS_ENV = "MIXED_GRAMMAR_WORKER_ADDRESS_SPACE_BYTES"
_CPU_ENV = "MIXED_GRAMMAR_WORKER_CPU_SECONDS"
_MAX_CALL_ENV = "MIXED_GRAMMAR_WORKER_MAX_CALL_TOKENS"
_MAX_WORK_ENV = "MIXED_GRAMMAR_WORKER_MAX_WORK_TOKENS"


class NativeProcessError(RuntimeError):
    """A native generation failed and can never be reused."""


def process_isolation_enabled() -> bool:
    value = os.environ.get(_PROCESS_ENV, "0")
    if value not in {"0", "1"}:
        raise ValueError(f"{_PROCESS_ENV} must be 0 or 1")
    return value == "1"


def _seconds(name: str, default: str, maximum: float) -> float:
    raw = os.environ.get(name, default)
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number") from None
    if not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(f"{name} must be finite and in (0, {maximum}]")
    return value


def _integer(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if str(value) != raw or not minimum <= value <= maximum:
        raise ValueError(
            f"{name} must be a canonical integer in [{minimum}, {maximum}]"
        )
    return value


@dataclass(frozen=True)
class _Settings:
    startup_seconds: float
    call_seconds: float
    process_cap: int
    address_space_bytes: int
    cpu_seconds: int
    max_call_tokens: int
    max_work_tokens: int


def _settings() -> _Settings:
    max_call = _integer(_MAX_CALL_ENV, 4096, 1, 4096)
    return _Settings(
        startup_seconds=_seconds(_STARTUP_ENV, "30", 300),
        call_seconds=_seconds(_CALL_ENV, "5", 60),
        process_cap=_integer(_PROCESS_CAP_ENV, 16, 1, 16),
        address_space_bytes=_integer(_AS_ENV, 8 << 30, 256 << 20, 16 << 30),
        cpu_seconds=_integer(_CPU_ENV, 120, 1, 3600),
        max_call_tokens=max_call,
        max_work_tokens=_integer(_MAX_WORK_ENV, 8192, max_call, 65536),
    )


class _Supervisor:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending_live = 0
        self._proxies: weakref.WeakSet[NativeProcessGrammar] = weakref.WeakSet()

    def acquire(
        self, proxy: NativeProcessGrammar, deadline: float, capacity: int, cap: int
    ) -> None:
        with self._condition:
            limit = min(capacity, cap)
            while self._pending_live >= limit:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("native worker admission deadline expired")
                self._condition.wait(remaining)
            self._pending_live += 1
            self._proxies.add(proxy)

    def release(self, proxy: NativeProcessGrammar) -> None:
        with self._condition:
            if proxy in self._proxies:
                self._proxies.discard(proxy)
                self._pending_live -= 1
                self._condition.notify_all()

    def close_all(self) -> None:
        with self._condition:
            proxies = list(self._proxies)
        for proxy in proxies:
            proxy.close()

    def counts(self) -> tuple[int, int]:
        with self._condition:
            return self._pending_live, sum(
                not proxy._released for proxy in self._proxies
            )


_SUPERVISOR = _Supervisor()


def _reset_supervisor() -> None:
    global _SUPERVISOR
    _SUPERVISOR = _Supervisor()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_supervisor)


def _validate_tokens(tokens: list[int], vocab_size: int, maximum: int) -> None:
    if not isinstance(tokens, list) or len(tokens) > maximum:
        raise ValueError("native token call exceeds its budget")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
        raise ValueError("invalid native token id")


class NativeProcessGrammar:
    """One request-local matcher generation owned by one spawned process."""

    def __init__(
        self,
        *,
        tokenizer: Any,
        backend: str,
        handle: str,
        vocab_size: int,
        stop_token_ids: set[int] | frozenset[int] | None,
        scheduler_capacity: int,
        max_rollback_tokens: int = -1,
    ) -> None:
        if not sys_platform_supported():
            raise NativeProcessError("Scheme-3 process isolation requires Linux")
        if backend not in {"xgrammar", "guidance"}:
            raise ValueError("cloud worker backend must be xgrammar or guidance")
        expected_prefix = "mgram_" if backend == "xgrammar" else "lgram_"
        if not handle.startswith(expected_prefix):
            raise ValueError("opaque handle does not match the isolated backend")
        deployment = Path(getattr(tokenizer, "deployment_directory", "")).resolve(
            strict=True
        )
        if not deployment.is_dir():
            raise ValueError("mixed deployment directory is invalid")
        mixed = getattr(tokenizer, "mixed", None)
        generation_eos = set(mixed.control_ids["generation_eos"])
        if backend == "guidance":
            # Failure masks follow the selected stock-HF matcher policy, not the
            # request's outer generation-EOS stop set.
            stops = set(mixed.control_ids["tokenizer_eos"])
        else:
            stops = generation_eos | set(stop_token_ids or ())
        if any(
            type(token) is not int or not 0 <= token < vocab_size for token in stops
        ):
            raise ValueError("invalid native stop token")
        if not stops:
            raise ValueError("native failure mask requires at least one stop token")

        self._settings = _settings()
        if (
            type(max_rollback_tokens) is not int
            or max_rollback_tokens < -1
            or max_rollback_tokens > self._settings.max_call_tokens
        ):
            raise ValueError("invalid native matcher rollback budget")
        self._backend = backend
        self._handle = handle
        self._vocab_size = vocab_size
        self._stop_token_ids = frozenset(stops)
        self._startup_deadline = time.monotonic() + self._settings.startup_seconds
        self._epoch = uuid.uuid4().hex
        self._sequence = 0
        self._ready = False
        self.worker_resources: dict[str, int] = {}
        self._terminated = False
        self._closed = False
        self._released = False
        self._failed = False
        self._failure: Exception | None = None
        self.cleanup_complete = False
        self._call_lock = threading.Lock()
        self._terminate_lock = threading.Lock()
        self._process: multiprocessing.Process | None = None
        self._command: Any = None
        self._death_sender: Any = None
        config = {
            "parent_pid": os.getpid(),
            "epoch": self._epoch,
            "backend": backend,
            "handle": handle,
            "tokenizer_directory": str(deployment),
            "vocab_size": vocab_size,
            "stop_token_ids": sorted(stops),
            "address_space_bytes": self._settings.address_space_bytes,
            "cpu_seconds": self._settings.cpu_seconds,
            "max_call_tokens": self._settings.max_call_tokens,
            "max_work_tokens": self._settings.max_work_tokens,
            "max_rollback_tokens": max_rollback_tokens,
        }
        _SUPERVISOR.acquire(
            self, self._startup_deadline, scheduler_capacity, self._settings.process_cap
        )
        try:
            context = multiprocessing.get_context("spawn")
            self._command, child_command = context.Pipe(duplex=True)
            death_receiver, self._death_sender = context.Pipe(duplex=False)
            self._process = context.Process(
                target=_worker_main,
                args=(
                    child_command,
                    death_receiver,
                    self._command,
                    self._death_sender,
                    config,
                ),
                name=f"scheme3-{backend}-native",
                daemon=True,
            )
            self._process.start()
            child_command.close()
            death_receiver.close()
        except Exception:
            self._terminate()
            raise

    @property
    def process_id(self) -> int | None:
        return self._process.pid if self._process is not None else None

    @property
    def worker_exitcode(self) -> int | None:
        return self._process.exitcode if self._process is not None else None

    def _raise_failure(self) -> None:
        if self._failure is not None:
            raise self._failure
        if self._closed:
            raise NativeProcessError("native grammar generation is closed")

    def _poison(self, message: str, *, timeout: bool = False) -> None:
        if self._failure is None:
            self._failure = (
                TimeoutError(message) if timeout else NativeProcessError(message)
            )
        self._failed = True
        self._terminate()
        raise self._failure

    def _response(
        self, sequence: int, operation: str, deadline: float, *, poll: bool = False
    ) -> dict | None:
        process = self._process
        command = self._command
        if process is None or command is None:
            self._poison("native worker transport is unavailable")
        remaining = deadline - time.monotonic()
        if remaining < 0 or (poll and remaining <= 0):
            if poll:
                return None
            self._poison("native worker deadline expired", timeout=True)
        readers = wait(
            [command, process.sentinel],
            timeout=0 if poll else max(0, remaining),
        )
        if not readers:
            if poll:
                return None
            self._poison("native worker deadline expired", timeout=True)
        if command not in readers:
            self._poison("native worker exited without a response")
        try:
            raw = command.recv_bytes(MAX_FRAME_BYTES + 1)
            response = json.loads(raw)
        except Exception:  # noqa: BLE001 - malformed/native failures poison
            self._poison("native worker returned a malformed frame")
        if not isinstance(response, dict) or set(response) != {
            "protocol",
            "epoch",
            "sequence",
            "operation",
            "status",
            "payload",
        }:
            self._poison("native worker response envelope is invalid")
        if (
            response["protocol"] != PROTOCOL_VERSION
            or response["epoch"] != self._epoch
            or response["sequence"] != sequence
            or response["operation"] != operation
            or not isinstance(response["payload"], dict)
        ):
            self._poison("native worker response fencing mismatch")
        if response["status"] == "error":
            error_type = response["payload"].get("error_type", "Error")
            self._poison(f"native worker operation failed: {error_type}")
        if response["status"] != "ok":
            self._poison("native worker response status is invalid")
        return response["payload"]

    def _mark_ready(self, payload: dict) -> None:
        resources = payload.get("resources", {})
        if isinstance(resources, dict):
            self.worker_resources = {
                key: value
                for key, value in resources.items()
                if isinstance(key, str) and type(value) is int and value >= 0
            }
        self._ready = True

    def poll_ready(self) -> bool:
        with self._call_lock:
            self._raise_failure()
            if self._ready:
                return True
            payload = self._response(0, "create", self._startup_deadline, poll=True)
            if payload is None:
                if time.monotonic() >= self._startup_deadline:
                    self._poison("native worker startup deadline expired", timeout=True)
                return False
            self._mark_ready(payload)
            return True

    def _call(self, operation: str, payload: dict) -> dict:
        deadline = time.monotonic() + self._settings.call_seconds
        with self._call_lock:
            self._raise_failure()
            if not self._ready:
                original_deadline = self._startup_deadline
                self._startup_deadline = min(original_deadline, deadline)
                try:
                    payload = self._response(0, "create", self._startup_deadline)
                    self._mark_ready(payload)
                finally:
                    self._startup_deadline = original_deadline
            self._sequence += 1
            sequence = self._sequence
            envelope = {
                "protocol": PROTOCOL_VERSION,
                "epoch": self._epoch,
                "sequence": sequence,
                "operation": operation,
                "payload": payload,
            }
            raw = json.dumps(envelope, separators=(",", ":"), allow_nan=False).encode()
            if len(raw) > MAX_FRAME_BYTES:
                self._poison("native worker request exceeds the frame budget")
            try:
                self._command.send_bytes(raw)
            except OSError:
                self._poison("native worker request could not be sent")
            return self._response(sequence, operation, deadline)

    def accept_tokens(self, request_id: str, tokens: list[int]) -> bool:
        _validate_tokens(tokens, self._vocab_size, self._settings.max_call_tokens)
        result = self._call("accept", {"tokens": tokens})
        self._terminated = result["terminated"] is True
        return result["accepted"] is True

    def validate_tokens(self, tokens: list[int]) -> list[int]:
        _validate_tokens(tokens, self._vocab_size, self._settings.max_call_tokens)
        result = self._call("validate", {"tokens": tokens})
        accepted = result["tokens"]
        _validate_tokens(accepted, self._vocab_size, self._settings.max_call_tokens)
        return accepted

    def rollback(self, num_tokens: int) -> None:
        if (
            type(num_tokens) is not int
            or not 0 <= num_tokens <= self._settings.max_call_tokens
        ):
            raise ValueError("invalid native rollback budget")
        result = self._call("rollback", {"count": num_tokens})
        self._terminated = result["terminated"] is True

    def _stop_only_mask(self, row: torch.Tensor) -> None:
        row.zero_()
        for token in self._stop_token_ids:
            row[token // 32] |= 1 << (token % 32)

    def fill_bitmask(self, bitmask: torch.Tensor, batch_index: int) -> None:
        row = bitmask[batch_index]
        try:
            if row.dtype != torch.int32 or row.device.type != "cpu":
                raise ValueError("native proxy requires a CPU int32 bitmask")
            expected = (self._vocab_size + 31) // 32
            if row.numel() != expected or not row.is_contiguous():
                raise ValueError("native proxy bitmask shape mismatch")
            encoded = base64.b64encode(row.numpy().tobytes()).decode("ascii")
            result = self._call("fill", {"mask": encoded})
            raw = base64.b64decode(result["mask"], validate=True)
            if len(raw) != row.numel() * 4:
                raise ValueError("native proxy bitmask response length mismatch")
            updated = torch.frombuffer(bytearray(raw), dtype=torch.int32)
            row.copy_(updated.reshape(row.shape))
            self._terminated = result["terminated"] is True
        except Exception:  # noqa: BLE001 - every native failure is contained
            if not self._failed:
                self._failure = NativeProcessError("native bitmask operation failed")
                self._failed = True
                with contextlib.suppress(Exception):
                    self._terminate()
            self._stop_only_mask(row)

    def is_terminated(self) -> bool:
        return self._terminated and not self._failed

    def reset(self) -> None:
        result = self._call("reset", {})
        self._terminated = result["terminated"] is True

    def _terminate(self) -> None:
        with self._terminate_lock:
            if self._released:
                return
            self._closed = True
            process = self._process
            try:
                if (
                    process is not None
                    and process.pid is not None
                    and process.is_alive()
                ):
                    process.kill()
                if process is not None and process.pid is not None:
                    process.join(timeout=5)
                self.cleanup_complete = process is None or not process.is_alive()
            finally:
                if self._command is not None:
                    self._command.close()
                if self._death_sender is not None:
                    self._death_sender.close()
                _SUPERVISOR.release(self)
                self._released = True

    def close(self) -> None:
        self._terminate()

    def __del__(self) -> None:
        with contextlib.suppress(Exception):
            self._terminate()


def sys_platform_supported() -> bool:
    import sys

    return sys.platform.startswith("linux")


def create_process_grammar(**kwargs: Any) -> NativeProcessGrammar:
    return NativeProcessGrammar(**kwargs)


def close_all_process_grammars() -> None:
    _SUPERVISOR.close_all()


def process_worker_counts() -> tuple[int, int]:
    """Diagnostic only: pending+live admissions and unreleased process owners."""
    return _SUPERVISOR.counts()
