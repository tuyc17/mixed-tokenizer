"""Spawned Scheme-3 native failure domain.

This module deliberately imports only the Python standard library at module
load. Native/tokenizer/torch imports happen after resource limits and the
parent-death watchdog are installed in the child.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import signal
import sys
import threading
from typing import Any

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 1 << 20
_MASK_OPS = {"accept", "validate", "rollback", "fill", "reset", "close"}


def _send(
    connection: Any,
    epoch: str,
    sequence: int,
    operation: str,
    status: str,
    payload: dict,
) -> None:
    envelope = {
        "protocol": PROTOCOL_VERSION,
        "epoch": epoch,
        "sequence": sequence,
        "operation": operation,
        "status": status,
        "payload": payload,
    }
    raw = json.dumps(envelope, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > MAX_FRAME_BYTES:
        raise ValueError("native worker response exceeds the frame budget")
    connection.send_bytes(raw)


def _install_parent_death_watch(death_connection: Any, parent_pid: int) -> None:
    if sys.platform.startswith("linux"):
        import ctypes

        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
            raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
        if os.getppid() != parent_pid:
            os._exit(1)

    def watch() -> None:
        try:
            death_connection.recv_bytes(1)
        except (EOFError, OSError):
            pass
        finally:
            # Native code may be stuck on the main thread. This is process-wide
            # termination, never an attempt to cancel a Python/native thread.
            os._exit(0)

    threading.Thread(target=watch, name="scheme3-parent-death", daemon=True).start()


def _apply_limits(config: dict[str, Any]) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    address_space = config["address_space_bytes"]
    resource.setrlimit(resource.RLIMIT_AS, (address_space, address_space))
    cpu_seconds = config["cpu_seconds"]
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))


def _build_grammar(config: dict[str, Any]) -> Any:
    from pathlib import Path

    from mixed_tokenizer.grammar_runtime import validate_mixed_handle
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    os.environ["MIXED_GRAMMAR_MAX_THREADS"] = "1"
    os.environ["MIXED_GRAMMAR_RULE_CACHE"] = "0"
    os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = "0"
    tokenizer = MixedVllmTokenizer(Path(config["tokenizer_directory"]))
    vocab_size = config["vocab_size"]
    stop_token_ids = frozenset(config["stop_token_ids"])
    validate_mixed_handle(
        tokenizer, config["handle"], expected_backend=config["backend"]
    )
    if config["backend"] == "xgrammar":
        import xgrammar as xgr
        from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

        from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler

        context = MixedGrammarCompiler(tokenizer, vocab_size).compile_handle(
            config["handle"]
        )
        matcher = xgr.GrammarMatcher(
            context,
            override_stop_tokens=list(stop_token_ids),
            max_rollback_tokens=config["max_rollback_tokens"],
        )
        return XgrammarGrammar(vocab_size, matcher, context)
    if config["backend"] == "guidance":
        from vllm.v1.structured_output.backend_guidance import Scheme3GuidanceGrammar

        from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler

        compiler = MixedLLGuidanceCompiler(tokenizer, vocab_size)
        matcher = compiler.create_deployed_matcher(config["handle"])
        return Scheme3GuidanceGrammar(
            matcher,
            vocab_size,
            compiler.eos_token_ids,
            outer_stop_token_ids=compiler.request_stop_token_ids,
        )
    raise ValueError("unsupported Scheme-3 worker backend")


def _tokens(payload: dict, vocab_size: int, max_call_tokens: int) -> list[int]:
    values = payload.get("tokens")
    if not isinstance(values, list) or len(values) > max_call_tokens:
        raise ValueError("invalid token-call budget")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in values):
        raise ValueError("invalid token id")
    return values


def _check_native_error(grammar: Any) -> None:
    check = getattr(grammar, "_check_error", None)
    if check is not None and check():
        raise RuntimeError("native matcher entered an error state")


def _serve_operations(connection: Any, config: dict[str, Any], grammar: Any) -> None:
    epoch = config["epoch"]
    sequence = 0
    work_tokens = 0
    vocab_size = config["vocab_size"]
    max_call_tokens = config["max_call_tokens"]
    max_work_tokens = config["max_work_tokens"]
    mask_bytes = ((vocab_size + 31) // 32) * 4
    resources: dict[str, int] = {}
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            fields = {
                line.split(":", 1)[0]: line.split(":", 1)[1].strip()
                for line in status
                if ":" in line
            }
        for source, target in (
            ("VmPeak", "vm_peak_bytes"),
            ("VmSize", "vm_size_bytes"),
            ("VmRSS", "vm_rss_bytes"),
        ):
            resources[target] = int(fields[source].split()[0]) * 1024
        import resource

        resources["max_rss_bytes"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        )
        resources["address_space_limit_bytes"] = resource.getrlimit(resource.RLIMIT_AS)[
            0
        ]
        resources["core_limit_bytes"] = resource.getrlimit(resource.RLIMIT_CORE)[0]
        resources["cpu_soft_seconds"] = resource.getrlimit(resource.RLIMIT_CPU)[0]
    except (OSError, KeyError, ValueError):
        pass
    _send(
        connection,
        epoch,
        sequence,
        "create",
        "ok",
        {"pid": os.getpid(), "resources": resources},
    )

    while True:
        raw = connection.recv_bytes(MAX_FRAME_BYTES + 1)
        request = json.loads(raw)
        if not isinstance(request, dict) or set(request) != {
            "protocol",
            "epoch",
            "sequence",
            "operation",
            "payload",
        }:
            raise ValueError("malformed native worker request")
        sequence += 1
        operation = request["operation"]
        if (
            request["protocol"] != PROTOCOL_VERSION
            or request["epoch"] != epoch
            or request["sequence"] != sequence
            or operation not in _MASK_OPS
            or not isinstance(request["payload"], dict)
        ):
            raise ValueError("native worker request fencing mismatch")
        payload = request["payload"]
        try:
            if operation == "accept":
                tokens = _tokens(payload, vocab_size, max_call_tokens)
                work_tokens += len(tokens)
                if work_tokens > max_work_tokens:
                    raise ValueError("native worker lifetime work budget exceeded")
                accepted = grammar.accept_tokens("scheme3-native-worker", tokens)
                _check_native_error(grammar)
                result = {"accepted": accepted, "terminated": grammar.is_terminated()}
            elif operation == "validate":
                tokens = _tokens(payload, vocab_size, max_call_tokens)
                work_tokens += len(tokens)
                if work_tokens > max_work_tokens:
                    raise ValueError("native worker lifetime work budget exceeded")
                accepted = grammar.validate_tokens(tokens)
                _check_native_error(grammar)
                result = {"tokens": accepted}
            elif operation == "fill":
                encoded = payload.get("mask")
                if not isinstance(encoded, str):
                    raise ValueError("missing bitmask frame")
                mask = base64.b64decode(encoded, validate=True)
                if len(mask) != mask_bytes:
                    raise ValueError("bitmask frame length mismatch")
                work_tokens += 1
                if work_tokens > max_work_tokens:
                    raise ValueError("native worker lifetime work budget exceeded")
                import torch

                tensor = torch.frombuffer(bytearray(mask), dtype=torch.int32).reshape(
                    1, -1
                )
                grammar.fill_bitmask(tensor, 0)
                _check_native_error(grammar)
                result = {
                    "mask": base64.b64encode(tensor.numpy().tobytes()).decode("ascii"),
                    "terminated": grammar.is_terminated(),
                }
            elif operation == "rollback":
                count = payload.get("count")
                if type(count) is not int or not 0 <= count <= max_call_tokens:
                    raise ValueError("invalid rollback budget")
                grammar.rollback(count)
                _check_native_error(grammar)
                result = {"terminated": grammar.is_terminated()}
            elif operation == "reset":
                grammar.reset()
                _check_native_error(grammar)
                result = {"terminated": grammar.is_terminated()}
            else:
                result = {}
            _send(connection, epoch, sequence, operation, "ok", result)
            if operation == "close":
                return
        except Exception as exc:  # noqa: BLE001
            _send(
                connection,
                epoch,
                sequence,
                operation,
                "error",
                {"error_type": type(exc).__name__},
            )
            # Any native exception poisons this generation. No retry/reset or
            # backend fallback is allowed after native state becomes uncertain.
            return


def _worker_main(
    command_connection: Any,
    death_connection: Any,
    parent_connection: Any,
    parent_death_sender: Any,
    config: dict[str, Any],
) -> None:
    parent_connection.close()
    parent_death_sender.close()
    try:
        _install_parent_death_watch(death_connection, config["parent_pid"])
        _apply_limits(config)
        grammar = _build_grammar(config)
        _serve_operations(command_connection, config, grammar)
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:  # noqa: BLE001
        with contextlib.suppress(Exception):
            _send(
                command_connection,
                config["epoch"],
                0,
                "create",
                "error",
                {"error_type": type(exc).__name__},
            )
    finally:
        command_connection.close()
        death_connection.close()
