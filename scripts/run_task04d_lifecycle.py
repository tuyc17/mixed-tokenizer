"""Real CPU vLLM lifecycle, safe-error, process-restart and native regressions.

Runs after T04-C, never concurrently with performance measurements. Socket
disconnects are verified by the real AsyncLLM request-abort log; this API class
does not mean asynchronous inference scheduling is enabled on CPU. Individual
Scheduler/OutputProcessor internal states are covered by isolated tests, not
inferred from HTTP connection closure alone.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import signal
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import run_task03_e2e as legacy
from benchmark_task03_rule_cache import actual_native_library
from run_task02_e2e import completion, free_port, request_json, server

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scan_probes(value: str, probes: list[str]) -> list[str]:
    """Only report which trusted probe matched, never print the entire payload."""
    return [probe for probe in probes if probe in value]


def gauges(base):
    with urllib.request.urlopen(base + "/metrics", timeout=5) as response:
        text = response.read().decode()
    result = {}
    for field in ("num_requests_running", "num_requests_waiting"):
        samples = re.findall(
            r"^vllm:" + field + r"(?:\{[^\n]*\})?\s+([0-9.eE+-]+)$", text, re.MULTILINE
        )
        if not samples:
            raise AssertionError(("required idle gauge missing", field))
        result[field] = sum(float(value) for value in samples)
    return result


def wait_idle(base):
    deadline = time.monotonic() + 20
    while True:
        values = gauges(base)
        if all(v == 0 for v in values.values()):
            return values
        if time.monotonic() > deadline:
            raise AssertionError(("requests did not return to idle", values))
        time.sleep(0.05)


def disconnected_stream(base, prompt, marker, *, consume_token):
    payload = {
        "model": "mixed-tiny",
        "prompt": prompt,
        "max_tokens": 1000,
        "temperature": 0,
        "ignore_eos": True,
        "skip_special_tokens": False,
        "stream": True,
        "return_token_ids": True,
    }
    request = urllib.request.Request(
        base + "/v1/completions",
        data=canonical_json(payload),
        headers={"Content-Type": "application/json", "X-Request-Id": marker},
    )
    observed = []
    with urllib.request.urlopen(request, timeout=120) as response:
        if consume_token:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                event = json.loads(line[6:])
                for choice in event.get("choices", []):
                    observed.extend(choice.get("token_ids") or [])
                if observed:
                    break
            if not observed:
                raise AssertionError("no actual token before stream disconnect")
        # Closing the real response triggers ASGI cancellation; do not replace
        # AsyncLLM.abort or manufacture a finish event in this HTTP test.
    return {
        "request_marker": marker,
        "first_token_observed": bool(observed),
        "observed_output_ids": observed,
    }


def wait_abort(log_path, marker):
    deadline = time.monotonic() + 20
    while True:
        lines = [
            line
            for line in log_path.read_text(errors="replace").splitlines()
            if marker in line and "aborted" in line.lower()
        ]
        if lines:
            return lines
        if time.monotonic() > deadline:
            raise AssertionError("disconnect has no matching native abort evidence")
        time.sleep(0.05)


def run(args):
    import psutil
    import xgrammar  # noqa: F401 -- load actual library for evidence

    if not __debug__ or sys.platform != "darwin":
        raise RuntimeError("requires assertions and macOS actual-loader checks")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = json.loads((ROOT / "artifacts/t04a/e2e-run2/inputs.json").read_text())
    config = base["profiles"]["P4"]
    deployment = Path(config["deployment"])
    grammar_dir = output / "grammars"
    grammar_dir.mkdir()
    for path in Path(config["grammar_directory"]).glob("mgram_*.json"):
        shutil.copyfile(path, grammar_dir / path.name)
    runtime = MixedTokenizer.from_file(deployment / "tokenizer/mixed_tokenizer.json")
    mapping = load_trusted_mapping(
        Path(config["trusted_map"]),
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        Path(base["source_dir"]),
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    cases = [case for case in base["cases"] if case["fixture"] in ("F01", "F05", "F07")]
    by_fixture = {c["fixture"]: c for c in cases}
    fresh_source = 'root ::= "recovered" | "ready"'
    built = build_grammar(
        Path(base["source_dir"]),
        deployment / "tokenizer/mixed_tokenizer.json",
        Path(config["trusted_map"]),
        deployment / "tokenizer/grammar_profile.json",
        "ebnf",
        fresh_source,
        grammar_dir,
    )
    cases.append(
        {
            "fixture": "D_FRESH",
            "source_kind": "ebnf",
            "source": fresh_source,
            "handles": {"P4": built["handle"]},
        }
    )
    by_fixture["D_FRESH"] = cases[-1]
    bad = copy.deepcopy(
        json.loads(
            (grammar_dir / (by_fixture["F05"]["handles"]["P4"] + ".json")).read_text()
        )
    )
    bad["payload"]["profile_id"] = "00000000-0000-4000-8000-000000000000"
    bad["sha256"] = digest_json(bad["payload"])
    bad_handle = "mgram_" + bad["sha256"]
    (grammar_dir / (bad_handle + ".json")).write_bytes(canonical_json(bad))
    legacy._XGRAMMAR_PATCH |= {
        "cpp/grammar_functor.cc",
        "cpp/grammar_functor.h",
        "cpp/support/container.h",
    }
    library = actual_native_library()
    frozen = {
        str(path): sha(path)
        for path in [
            Path(__file__),
            *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
            *sorted((deployment / "tokenizer").glob("*.json")),
        ]
    }
    report = {
        "status": "RUNNING",
        "engine": legacy.engine_evidence(),
        "actual_native_library": library,
        "source_sha256": frozen,
        "cpu_async_inference": False,
        "model_mocked": False,
        "HTTP_lifecycle": [],
        "native_regression": [],
        "recovery": [],
        "privacy_checks": [],
        "services": [],
    }

    def save():
        (output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        )

    env = service_environment()
    env.update(
        MIXED_GRAMMAR_DIRECTORY=str(grammar_dir),
        MIXED_GRAMMAR_DEBUG_VALIDATION="0",
        MIXED_GRAMMAR_RULE_CACHE="0",
        MIXED_GRAMMAR_MAX_THREADS="8",
        MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
        DYLD_PRINT_LIBRARIES="1",
    )
    os.environ.update(
        {key: value for key, value in env.items() if key.startswith("MIXED_GRAMMAR_")}
    )
    compiler = MixedGrammarCompiler(
        MixedVllmTokenizer(deployment / "tokenizer"), 248320
    )
    compiled = {
        key: compiler.compile_handle(case["handles"]["P4"])
        for key, case in by_fixture.items()
    }
    oracle = legacy.ReplayOracle(Path(base["source_dir"]), cases, 248320)
    probes = ["T04D_CONFIDENTIAL_PROMPT_4f2a8b", "私密输入探针九三七"]
    original_prompt = " ".join(probes) + " Return a result."
    prompt = serialize_envelope(frontend.prepare_text(original_prompt))
    assert not scan_probes(prompt, probes)
    assert scan_probes("control " + probes[0], probes) == [probes[0]]
    report["privacy_checks"].append(
        {"surface": "trusted positive calibration", "expected_detected": True}
    )

    def check_result(result, fixture, *, mixed=True):
        assert result["prompt_ids"] == oracle.prompt_ids(original_prompt)
        result["request_payload"] = {"ignore_eos": fixture is None}
        restored = legacy._restoration(result, runtime, mapping, oracle, mixed=mixed)
        value = {
            "output_ids": result["ids"],
            "finish_reason": result["finish_reason"],
            "restoration": restored,
        }
        if fixture:
            value["replay"] = oracle.replay(
                fixture,
                result["ids"],
                compiled[fixture],
                runtime.control_ids["generation_eos"],
            )
        if mixed:
            assert not scan_probes(result["text"], probes)
        return value

    def good(base_url, fixture="F01"):
        result = completion(
            base_url,
            prompt,
            max_tokens=32,
            ignore_eos=False,
            structured_outputs={
                "serialized_grammar_handle": by_fixture[fixture]["handles"]["P4"]
            },
        )
        return check_result(result, fixture)

    def command_for(mode):
        port = free_port()
        if mode == "native":
            command = legacy._native_command(base["native_model"], port)
            command[command.index("--max-model-len") + 1] = "8192"
        else:
            command = service_command(
                deployment,
                port,
                max_model_len=8192,
                max_num_batched_tokens=512,
                max_num_seqs=4,
            )
        return legacy._structured_config(command) + ["--enable-log-requests"]

    try:
        log = output / "mixed-server.log"
        command = command_for("mixed")
        report["services"].append(
            {"mode": "mixed", "command": command, "log": str(log)}
        )
        with server(command, env, log) as (url, pid):
            report["recovery"].append({"kind": "warm_old_handle", **good(url)})
            for number in range(32):
                mode = (
                    "disconnect_before_token",
                    "disconnect_after_token",
                    "normal_completion",
                    "invalid_handle",
                )[number % 4]
                row = {"round": number, "mode": mode}
                if mode.startswith("disconnect"):
                    marker = "t04d_" + uuid.uuid4().hex
                    row.update(
                        disconnected_stream(
                            url,
                            prompt,
                            marker,
                            consume_token=mode.endswith("after_token"),
                        )
                    )
                    row["abort_log_lines"] = wait_abort(log, marker)
                elif mode == "normal_completion":
                    row["result"] = good(url, "F07")
                else:
                    try:
                        completion(
                            url,
                            prompt,
                            max_tokens=8,
                            ignore_eos=False,
                            structured_outputs={
                                "serialized_grammar_handle": bad_handle
                            },
                        )
                    except urllib.error.HTTPError as error:
                        body = error.read().decode()
                        assert error.code == 400
                        assert not scan_probes(body, probes)
                        row.update(expected_status=400, error_body=body)
                    else:
                        raise AssertionError(
                            "invalid profile must not fall back to unconstrained output"
                        )
                row["after_idle_metrics"] = wait_idle(url)
                # A successful independent request after each lifecycle event
                # proves the service remains usable, not just that a socket shut.
                row["recovery"] = good(url)
                report["HTTP_lifecycle"].append(row)
                save()
            # Invalid raw plaintext input must be rejected without echoing it.
            try:
                completion(url, original_prompt, max_tokens=1)
            except urllib.error.HTTPError as error:
                body = error.read().decode()
                assert error.code == 400 and not scan_probes(body, probes)
                report["privacy_checks"].append(
                    {
                        "surface": "invalid raw prompt error",
                        "status": 400,
                        "original_probe_present": False,
                    }
                )
            else:
                raise AssertionError("plaintext bypass unexpectedly accepted")
            # Kill only the EngineCore descendant of this exact test service.
            children = psutil.Process(pid).children(recursive=True)
            victims = [
                p
                for p in children
                if "EngineCore" in p.name() + " " + " ".join(p.cmdline())
            ]
            if len(victims) != 1:
                raise AssertionError(
                    (
                        "cannot uniquely identify owned EngineCore",
                        [(p.pid, p.name()) for p in children],
                    )
                )
            victim = victims[0]
            report["engine_fault"] = {
                "pid": victim.pid,
                "name": victim.name(),
                "parent_service_pid": pid,
                "signal": "SIGKILL",
                "scope": "explicit owned local test service",
            }
            os.kill(victim.pid, signal.SIGKILL)
            try:
                completion(url, prompt, max_tokens=1)
            except (urllib.error.URLError, OSError, RuntimeError) as error:
                report["engine_fault"]["service_request_failed"] = type(error).__name__
            else:
                raise AssertionError(
                    "killed EngineCore unexpectedly served next request"
                )
        mixed_log = log.read_text(errors="replace")
        assert not scan_probes(mixed_log, probes)
        report["privacy_checks"].append(
            {
                "surface": "mixed API and engine request logs",
                "logging_enabled": True,
                "original_probe_present": False,
            }
        )
        command = command_for("restart")
        log = output / "restart-server.log"
        report["services"].append(
            {"mode": "restart", "command": command, "log": str(log)}
        )
        with server(command, env, log) as (url, _):
            report["recovery"].append(
                {"kind": "post_process_fault_old_handle", **good(url)}
            )
            report["recovery"].append(
                {"kind": "post_process_fault_new_handle", **good(url, "D_FRESH")}
            )
        assert not scan_probes(log.read_text(errors="replace"), probes)
        command = command_for("native")
        log = output / "native-server.log"
        native_env = dict(env, MIXED_GRAMMAR_REFERENCE="1")
        report["services"].append(
            {"mode": "native", "command": command, "log": str(log)}
        )
        with server(command, native_env, log) as (url, _):
            for index in range(12):
                fixture = (None, "F01", "F05", "F07")[index % 4]
                options = {
                    "stream": bool(index % 2),
                    "max_tokens": 32,
                    "ignore_eos": fixture is None,
                }
                if fixture:
                    options["structured_outputs"] = legacy._constraint(
                        by_fixture[fixture], None
                    )
                result = completion(url, original_prompt, **options)
                report["native_regression"].append(
                    {
                        "case": index,
                        "fixture": fixture,
                        "stream": options["stream"],
                        **check_result(result, fixture, mixed=False),
                    }
                )
                save()
            # Native request logs may contain only IDs in this pinned version.
            # Use an actual native echo response for a deterministic positive
            # plaintext control instead of assuming those logs print prompts.
            control = request_json(
                url,
                "/v1/completions",
                {
                    "model": "mixed-tiny",
                    "prompt": original_prompt,
                    "echo": True,
                    "return_token_ids": False,
                    "max_tokens": 1,
                    "temperature": 0,
                    "ignore_eos": True,
                    "skip_special_tokens": False,
                },
            )
            assert scan_probes(control["choices"][0]["text"], probes) == probes
            report["privacy_checks"].append(
                {
                    "surface": "separate native echo response",
                    "expected_original_probe_present": True,
                }
            )
        for service in report["services"]:
            text = Path(service["log"]).read_text(errors="replace")
            loads = [
                line
                for line in text.splitlines()
                if re.search(
                    r"dyld\[\d+\]: <[A-Fa-f0-9-]+> .+libxgrammar_bindings\.dylib\s*$",
                    line,
                )
            ]
            assert loads and all(library["path"] in line for line in loads)
            service["actual_library_verified"] = True
        for path, digest in frozen.items():
            assert sha(path) == digest
        report["status"] = "PASS"
        report["full_mask_comparisons"] = sum(
            r.get("replay", {}).get("full_mask_comparisons", 0)
            for r in report["native_regression"] + report["recovery"]
        ) + sum(
            r["recovery"]["replay"]["full_mask_comparisons"]
            + r.get("result", {}).get("replay", {}).get("full_mask_comparisons", 0)
            for r in report["HTTP_lifecycle"]
        )
    except Exception as error:
        report.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        save()
    print(
        json.dumps(
            {
                "status": report["status"],
                "lifecycle_rounds": len(report["HTTP_lifecycle"]),
                "native_regressions": len(report["native_regression"]),
                "full_mask_comparisons": report["full_mask_comparisons"],
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
