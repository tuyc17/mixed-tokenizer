"""Executable Stage-4 resource-control subset with explicit open native gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import psutil
from run_stage4_service import PROBES, Stage4Driver
from run_task02_e2e import completion, server
from vllm.exceptions import VLLMValidationError

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.grammar_build import validate_source_schema
from mixed_tokenizer.llguidance_build import validate_source_nesting
from mixed_tokenizer.service_guard import (
    MAX_MIXED_COMPLETION_N,
    MAX_MIXED_COMPLETION_PROMPTS,
    MAX_MIXED_COMPLETION_SEQUENCES,
    MAX_MIXED_COMPLETION_TOKENS,
    MAX_MIXED_COMPLETION_WORK_TOKENS,
)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cleanup_counts(path):
    counts = {"semaphore": 0, "shared_memory": 0}
    content = path.read_bytes()
    for match in re.finditer(
        rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects",
        content,
    ):
        counts[match.group(2).decode()] += int(match.group(1))
    return counts


def tree_stopped(tree):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        surviving = set()
        for pid in tree:
            try:
                if (
                    psutil.pid_exists(pid)
                    and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
                ):
                    surviving.add(pid)
            except psutil.NoSuchProcess:
                pass
        if not surviving:
            return True, []
        time.sleep(0.05)
    return False, sorted(surviving)


def request_payload(base, prompt, handle, **overrides):
    payload = {
        "model": "mixed-tiny",
        "prompt": prompt,
        "max_tokens": 8,
        "temperature": 0,
        "seed": 19,
        "ignore_eos": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream": False,
        "structured_outputs": {"serialized_grammar_handle": handle},
    }
    payload.update(overrides)
    return urllib.request.Request(
        base + "/v1/completions",
        data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )


def nesting_records(output):
    records = []
    for kind, limit in (("json_schema", 64), ("structural_tag", 80)):
        for name, validator in (
            ("xgrammar", validate_source_schema),
            ("llguidance", validate_source_nesting),
        ):
            for depth in (limit - 1, limit):
                validator(kind, _nested(depth))
                records.append(
                    {"backend": name, "kind": kind, "depth": depth, "accepted": True}
                )
            try:
                validator(kind, _nested(limit + 1))
            except (ValueError, VLLMValidationError):
                records.append(
                    {
                        "backend": name,
                        "kind": kind,
                        "depth": limit + 1,
                        "accepted": False,
                    }
                )
            else:
                raise AssertionError("over-deep source was admitted")
    assert not list(output.glob("invalid-*/*.json"))
    return records


def _nested(depth):
    value = 0
    for _ in range(depth):
        value = {"x": value}
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("resource evidence requires non-optimized Python")
    output = args.output.resolve()
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    driver = Stage4Driver(output / "driver-state")
    built = driver.build("unbounded_regex", "regex", "a{8,}", backend="xgrammar")
    report = {
        "task": "SCHEME3_STAGE4_RESOURCE_CONTROL_SUBSET",
        "status": "RUNNING",
        "scope": "deterministic admission, real generation cap behavior, disconnect and cleanup",
        "native_hard_wall_clock_gate_open": True,
        "native_fault_isolation_gate_open": True,
        "native_cancellation_api": {
            "llguidance_python_handle_exposed": False,
            "xgrammar_compile_match_cancellation": False,
            "future_cancel_interrupts_running_native": False,
        },
        "request_policy": {
            "max_tokens": MAX_MIXED_COMPLETION_TOKENS,
            "max_prompts": MAX_MIXED_COMPLETION_PROMPTS,
            "max_n": MAX_MIXED_COMPLETION_N,
            "max_sequences": MAX_MIXED_COMPLETION_SEQUENCES,
            "max_work_tokens": MAX_MIXED_COMPLETION_WORK_TOKENS,
        },
        "nesting": nesting_records(output),
        "http": {},
        "driver_sha256": sha256(Path(__file__)),
        "model_sha256": sha256(driver.deployment / "model/model.safetensors"),
    }

    def save():
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")

    save()
    log = logs / "resource-controls.log"
    tree = set()
    try:
        with server(driver.command("xgrammar"), driver.environment, log) as (base, pid):
            parent = psutil.Process(pid)
            tree = {pid, *(child.pid for child in parent.children(recursive=True))}
            try:
                result = completion(
                    base,
                    driver.prompt,
                    max_tokens=8,
                    ignore_eos=False,
                    structured_outputs={"serialized_grammar_handle": built["handle"]},
                )
            except urllib.error.HTTPError as exc:
                diagnostic = exc.read(4096)
                raise RuntimeError(
                    f"initial constrained request failed ({exc.code}): {diagnostic!r}"
                ) from exc
            assert len(result["ids"]) == 8
            assert result["finish_reason"] == "length"
            checked = driver.validate(built, result["ids"])
            assert checked["valid_prefix"] and checked["accepting"]
            report["http"]["below_cap_generation"] = {
                "requested_max_tokens": 8,
                "generated_tokens": 8,
                "finish_reason": "length",
            }
            save()
            over_cap = request_payload(
                base,
                driver.prompt,
                built["handle"],
                max_tokens=MAX_MIXED_COMPLETION_TOKENS + 1,
            )
            try:
                urllib.request.urlopen(over_cap, timeout=30)
            except urllib.error.HTTPError as exc:
                body = exc.read(4096)
                assert exc.code == 400
                assert b"a{8,}" not in body and driver.prompt.encode() not in body
                report["http"]["above_cap_rejection"] = {
                    "status": 400,
                    "body_sha256": hashlib.sha256(body).hexdigest(),
                    "privacy_probe_hits": [],
                }
            else:
                raise AssertionError("over-cap request was admitted")
            aggregate = request_payload(
                base,
                [driver.prompt, driver.prompt],
                built["handle"],
                n=8,
                max_tokens=MAX_MIXED_COMPLETION_TOKENS,
            )
            try:
                urllib.request.urlopen(aggregate, timeout=30)
            except urllib.error.HTTPError as exc:
                assert exc.code == 400
                report["http"]["aggregate_work_rejection"] = {"status": 400}
            else:
                raise AssertionError("aggregate over-cap request was admitted")
            streaming = request_payload(
                base,
                driver.prompt,
                built["handle"],
                max_tokens=64,
                stream=True,
            )
            frames = 0
            pre_close = None
            with urllib.request.urlopen(streaming, timeout=30) as response:
                for line in response:
                    if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                        continue
                    frame = json.loads(line.split(b":", 1)[1])
                    choice = frame["choices"][0]
                    token_ids = choice.get("token_ids") or []
                    text = choice.get("text") or ""
                    if not token_ids:
                        continue
                    checked = driver.validate(built, token_ids)
                    assert checked["valid_prefix"]
                    frames += 1
                    pre_close = {
                        "token_count": len(token_ids),
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "valid_grammar_prefix": True,
                    }
                    break
            assert frames == 1 and pre_close is not None
            report["http"]["client_disconnect"] = {
                "stream_frames_before_close": frames,
                "pre_close_generation": pre_close,
                "closed_early": True,
                "native_interruption_claimed": False,
            }
            time.sleep(0.2)
            healthy = completion(
                base,
                driver.prompt,
                max_tokens=4,
                ignore_eos=False,
                structured_outputs={"serialized_grammar_handle": built["handle"]},
            )
            assert len(healthy["ids"]) == 4
            report["http"]["healthy_after_disconnect"] = {
                "generated_tokens": 4,
                "finish_reason": healthy["finish_reason"],
            }
            save()
    except Exception as exc:
        report["status"] = "FAIL"
        report["error_type"] = type(exc).__name__
        save()
        raise
    stopped, surviving = tree_stopped(tree)
    counts = cleanup_counts(log)
    content = log.read_bytes()
    assert not any(probe in content for probe in PROBES)
    report["service"] = {
        "log": str(log),
        "log_sha256": sha256(log),
        "tree_stopped_or_zombie": stopped,
        "surviving_pids": surviving,
        "resource_tracker_leaked_objects": counts,
        "resource_cleanup_clean": not any(counts.values()),
        "privacy_probe_hits": [],
    }
    report["resource_cleanup_gate_open"] = any(counts.values()) or not stopped
    report["status"] = "PASS_SUBSET_WITH_OPEN_GATES"
    report["open_gates"] = [
        "native hard wall-clock interruption and fatal-fault process isolation",
        "pretrained instruction-following StructTag evidence is outside this fixture",
    ]
    save()
    print(
        json.dumps({"status": report["status"], "report": str(output / "results.json")})
    )


if __name__ == "__main__":
    main()
