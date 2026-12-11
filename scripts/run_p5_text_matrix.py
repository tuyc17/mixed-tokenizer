"""Resumable serial real-HTTP Scheme-3 P5 text/general matrix (F1-F8).

No command is executed and no output directory is created under --dry-run.
The 144 cells are evidence cells, not 144 independent backend algorithms: F1/F4
(and F7) explicitly remain backend-independent runtime repetitions.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import signal
import stat
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from mixed_tokenizer.p5_text import (
    P5_BACKENDS,
    P5_FEATURES,
    P5InputError,
    load_p5_text_manifest,
    sha256_file,
)

MATRIX_SCHEMA = "scheme3-nine-model-p5-text-matrix-v1"
CELL_SCHEMA = "scheme3-nine-model-p5-text-cell-v1"
SOURCE_FILES = (
    "scripts/run_features_e2e.py",
    "scripts/run_p5_nine_preflight.py",
    "scripts/run_p5_text_matrix.py",
    "src/mixed_tokenizer/p5_text.py",
    "src/mixed_tokenizer/p5_inputs.py",
    "src/mixed_tokenizer/runtime.py",
    "src/mixed_tokenizer/lgram_runtime.py",
    "src/mixed_tokenizer/frontend.py",
    "src/mixed_tokenizer/client.py",
    "../vllm/vllm/v1/structured_output/backend_xgrammar.py",
    "../vllm/vllm/v1/structured_output/backend_guidance.py",
    "../vllm/vllm/sampling_params.py",
    "../vllm/vllm/outputs.py",
    "../vllm/vllm/tokenizers/detokenizer_utils.py",
    "../vllm/vllm/v1/engine/__init__.py",
    "../vllm/vllm/v1/engine/detokenizer.py",
    "../vllm/vllm/v1/engine/output_processor.py",
    "../vllm/vllm/entrypoints/openai/completion/protocol.py",
    "../vllm/vllm/entrypoints/generate/base/protocol.py",
    "../vllm/vllm/entrypoints/openai/completion/serving.py",
    "src/mixed_tokenizer/trusted_thinking.py",
    "src/mixed_tokenizer/trusted_constraints.py",
    "src/mixed_tokenizer/grammar_build.py",
    "src/mixed_tokenizer/llguidance_build.py",
    "../llguidance/parser/src/scheme3.rs",
    "../llguidance/parser/src/api.rs",
    "../llguidance/parser/src/grammar_builder.rs",
    "../llguidance/parser/src/earley/parser.rs",
    "../llguidance/parser/src/earley/parser/out_of_band.rs",
    "../llguidance/parser/src/earley/lexerspec.rs",
    "../llguidance/parser/src/tokenparser.rs",
    "../llguidance/parser/src/scheme3/wire.rs",
    "../llguidance/Cargo.lock",
    "../llguidance/rust-toolchain.toml",
    "../llguidance/parser/Cargo.toml",
    "../llguidance/python/llguidance/_lib.abi3.so",
    "src/mixed_tokenizer/parser_bindings.py",
    "src/mixed_tokenizer/legacy_bindings.py",
    "src/mixed_tokenizer/service.py",
    "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json",
    "../vllm/vllm/tokenizers/kimi_tiktoken.py",
    "../vllm/vllm/tokenizers/registry.py",
    "../vllm/vllm/config/reasoning.py",
    "../vllm/vllm/parser/engine/adapters.py",
    "src/mixed_tokenizer/vllm_plugin.py",
    "src/mixed_tokenizer/vllm_reasoning.py",
    "src/mixed_tokenizer/vllm_kimi_k3.py",
    "src/mixed_tokenizer/vllm_minimax_m3.py",
    "verification/reports/nine-model-p5/minimax-tools-v1.json",
    "../vllm/vllm/tool_parsers/structural_tag_registry.py",
    "../vllm/vllm/v1/structured_output/minimax_m3_structural_tag.py",
    "../vllm/vllm/v1/structured_output/structural_tag.py",
    "../vllm/vllm/parser/engine/registered_adapters.py",
    "../vllm/vllm/tool_parsers/minimax_m3_tool_parser.py",
    "src/mixed_tokenizer/vllm_minimax_m3_tools.py",
    "tests/test_p5_minimax_tools.py",
    "tests/test_p5_minimax_frontend.py",
    "tests/test_p5_qwen36_v10.py",
    "tests/test_p5_kimi_native_v10.py",
    "tests/test_native_output_decoder.py",
    "tests/test_native_output_migration.py",
    "tests/test_s4_async.py",
)


def _json_write_new(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite immutable JSON: {path}")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(
            json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        )


def _load_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def source_hashes() -> dict[str, str]:
    return {name: sha256_file(ROOT / name) for name in SOURCE_FILES}


def _validated_interpreter(path: Path) -> Path:
    """Return an executable absolute path without dereferencing a venv symlink."""
    python = Path(os.path.abspath(os.fspath(path)))
    try:
        metadata = python.stat()
    except OSError as error:
        raise ValueError(f"Python interpreter is not accessible: {python}") from error
    if not stat.S_ISREG(metadata.st_mode):
        raise ValueError(f"Python interpreter is not a regular file: {python}")
    if not os.access(python, os.X_OK):
        raise ValueError(f"Python interpreter is not executable: {python}")
    return python


def matrix_keys(manifest, aliases=None, backends=None, features=None):
    aliases = list(aliases or manifest.profiles)
    backends = list(backends or P5_BACKENDS)
    features = list(features or P5_FEATURES)
    keys = [(alias, backend, feature) for alias in aliases for backend in backends for feature in features]
    if len(keys) != len(set(keys)) or not keys:
        raise ValueError("matrix selection must be nonempty and unique")
    unknown = set(aliases) - set(manifest.profiles)
    if unknown or set(backends) - set(P5_BACKENDS) or set(features) - set(P5_FEATURES):
        raise ValueError("matrix selection contains an unknown profile/backend/feature")
    return keys


def feature_driver(manifest, feature: str) -> list[str]:
    config = manifest.features[feature]
    command = ["--feature", str(config["driver"])]
    if config.get("native_reasoner"):
        command.append("--native-reasoner")
    if config.get("generic_parser_bindings"):
        command.append("--generic-parser-bindings")
    return command


def cell_command(
    manifest,
    profile,
    backend: str,
    feature: str,
    *,
    output: Path,
    input_root: Path,
    python: Path,
) -> list[str]:
    prepared = input_root / profile.alias
    return [
        str(python),
        str(ROOT / "scripts/run_features_e2e.py"),
        *feature_driver(manifest, feature),
        "--profile",
        profile.canonical_profile,
        "--p5-manifest",
        str(manifest.path),
        "--grammar-backend",
        backend,
        "--deployment",
        str(prepared / "base-service"),
        "--source-dir",
        str(profile.source_dir),
        "--trusted-map",
        str(profile.trusted_map),
        "--native-model",
        str(prepared / "native-model"),
        "--output",
        str(output),
    ]


def _attempt_number(path: Path) -> int:
    try:
        value = int(path.name)
    except ValueError as error:
        raise ValueError(f"invalid attempt directory: {path}") from error
    if value < 1 or path.name != f"{value:04d}":
        raise ValueError(f"noncanonical attempt directory: {path}")
    return value


def collect_latest_results(output: Path) -> dict[tuple[str, str, str], dict]:
    """Read attempts strictly, reject duplicate/corrupt cells, select latest."""
    latest = {}
    cells = output / "cells"
    if not cells.exists():
        return latest
    for result_path in sorted(cells.glob("*/*/*/attempts/*/cell.json")):
        attempt = result_path.parent
        number = _attempt_number(attempt)
        result = _load_json(result_path)
        if result.get("schema") != CELL_SCHEMA:
            raise ValueError(f"cell schema mismatch: {result_path}")
        key = (result.get("profile_alias"), result.get("backend"), result.get("feature"))
        expected = attempt.parent.parent
        if expected != cells / key[0] / key[1] / key[2]:
            raise ValueError(f"cell key/path mismatch: {result_path}")
        if result.get("attempt") != number or result.get("status") not in {"PASS", "FAILED"}:
            raise ValueError(f"invalid attempt/result status: {result_path}")
        if key in latest and latest[key]["attempt"] >= number:
            raise ValueError(f"out-of-order or duplicate attempts for {key}")
        for name, expected_sha in result.get("files_sha256", {}).items():
            path = attempt / name
            if not path.is_file() or sha256_file(path) != expected_sha:
                raise ValueError(f"cell evidence checksum mismatch: {result_path}: {name}")
        command = _load_json(attempt / "command.json")
        if command.get("argv") != result.get("argv"):
            raise ValueError(f"command/result argv mismatch: {result_path}")
        if result["status"] == "PASS":
            report = _load_json(attempt / "work/report.json")
            if (
                report.get("status") != "PASS"
                or report.get("profile") != result.get("canonical_profile")
                or report.get("p5_feature") != key[2]
                or report.get("grammar_backend") != key[1]
            ):
                raise ValueError(f"PASS cell lacks matching real driver report: {result_path}")
        latest[key] = result
    return latest


def aggregate_matrix(results, expected_keys) -> dict:
    expected = set(expected_keys)
    if set(results) - expected:
        raise ValueError("aggregation contains unselected or unknown cells")
    missing = sorted(expected - set(results))
    failed = sorted(key for key, result in results.items() if result["status"] != "PASS")
    selected_pass = len(results) == len(expected) and not missing and not failed
    # Overall PASS is deliberately restricted to the complete 9*2*8 matrix.
    full = len(expected) == 144 and len(expected) == len(set(expected))
    status = "PASS" if selected_pass and full else "FAILED" if failed else "INCOMPLETE"
    return {
        "schema": MATRIX_SCHEMA,
        "status": status,
        "selected_pass": selected_pass,
        "expected_cells": len(expected),
        "observed_cells": len(results),
        "passed_cells": sum(r["status"] == "PASS" for r in results.values()),
        "failed_cells": [list(key) for key in failed],
        "missing_cells": [list(key) for key in missing],
        "inventory_complete": not missing and len(expected) == len(set(expected)),
        "execution_failed_cells": [list(key) for key in sorted(expected) if "EXECUTION_FAIL" in results.get(key, {}).get("failure_reasons", [])],
        "missing_report_cells": [list(key) for key in sorted(expected) if "MISSING_REPORT" in results.get(key, {}).get("failure_reasons", [])],
        "error_cells": [list(key) for key in sorted(expected) if results.get(key, {}).get("outcome") == "ERROR"],
        "f1_f4_backend_independent_runtime_repetitions": True,
        "native_architecture_or_model_quality_claims": False,
        "f9_in_scope": False,
    }


def _next_aggregate_path(output: Path) -> Path:
    aggregates = output / "aggregates"
    aggregates.mkdir(parents=True, exist_ok=True)
    used = []
    for path in aggregates.glob("aggregate-*.json"):
        suffix = path.stem.removeprefix("aggregate-")
        if not suffix.isdigit() or len(suffix) != 4:
            raise ValueError(f"noncanonical aggregate path: {path}")
        used.append(int(suffix))
    return aggregates / f"aggregate-{(max(used, default=0) + 1):04d}.json"


def _next_attempt(cell: Path) -> Path:
    attempts = cell / "attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    numbers = [_attempt_number(path) for path in attempts.iterdir() if path.is_dir()]
    return attempts / f"{max(numbers, default=0) + 1:04d}"


def _terminate_process(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(timeout=20)


def _command_document(manifest, profile, key, argv, attempt: Path, hashes: dict) -> dict:
    alias, backend, feature = key
    started = datetime.datetime.now(datetime.UTC).isoformat()
    document = {
        "schema": "scheme3-p5-immutable-command-v1",
        "profile_alias": alias,
        "canonical_profile": profile.canonical_profile,
        "backend": backend,
        "feature": feature,
        "argv": argv,
        "source_sha256": hashes,
        "manifest_sha256": manifest.source_sha256,
        "inventory_sha256": manifest.inventory_sha256,
        "grammar_backend_effect": manifest.features[feature]["grammar_backend_effect"],
        "shared_http_lock": "/tmp/scheme3-p4-http.lock",
        "started_utc": started,
    }
    _json_write_new(attempt / "command.json", document)
    return document


def _descendant_service_groups(process_pid: int) -> set[int]:
    """Return only non-driver PGIDs observed on descendants of this cell."""
    if os.name != "posix":
        return set()
    import psutil

    groups = set()
    try:
        children = psutil.Process(process_pid).children(recursive=True)
    except (psutil.NoSuchProcess, ProcessLookupError):
        return groups
    for child in children:
        try:
            if child.status() == psutil.STATUS_ZOMBIE:
                continue
            pgid = os.getpgid(child.pid)
            if pgid != process_pid:
                groups.add(pgid)
        except (psutil.NoSuchProcess, ProcessLookupError, PermissionError):
            continue
    return groups


def _cleanup_service_groups(groups: set[int], driver_pid: int, wall_start: float) -> list[dict]:
    """Tear down only service groups previously descended from this driver."""
    if os.name != "posix":
        return []
    import psutil

    records = []
    for pgid in sorted(groups - {driver_pid}):
        def members():
            found = []
            for item in psutil.process_iter(("pid", "status", "create_time")):
                try:
                    if (
                        item.status() != psutil.STATUS_ZOMBIE
                        and item.create_time() >= wall_start - 1
                        and os.getpgid(item.pid) == pgid
                    ):
                        found.append(item.pid)
                except (psutil.NoSuchProcess, ProcessLookupError, PermissionError):
                    continue
            return found

        pids = members()
        record = {"pgid": pgid, "observed_survivor_pids": pids, "action": "NONE"}
        if pids:
            try:
                os.killpg(pgid, signal.SIGTERM)
                record["action"] = "TERM"
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + 20
            while members() and time.monotonic() < deadline:
                time.sleep(0.05)
            survivors = members()
            if survivors:
                os.killpg(pgid, signal.SIGKILL)
                record["action"] = "TERM_THEN_KILL"
                deadline = time.monotonic() + 10
                while members() and time.monotonic() < deadline:
                    time.sleep(0.05)
            record["remaining_survivor_pids"] = members()
            if record["remaining_survivor_pids"]:
                raise RuntimeError(f"owned cell service group did not terminate: {pgid}")
        records.append(record)
    return records


def _resource_sample(driver_pid: int, owned_groups: set[int]) -> dict:
    values = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, raw = line.split(":", 1)
        parts = raw.split()
        if parts and parts[0].isdigit():
            values[name] = int(parts[0])
    import psutil

    groups = {driver_pid, *owned_groups}
    rss = 0
    members = []
    for process in psutil.process_iter(("pid", "name", "status")):
        try:
            if process.info["status"] == psutil.STATUS_ZOMBIE:
                continue
            pgid = os.getpgid(process.pid)
            if pgid in groups:
                process_rss = process.memory_info().rss
                rss += process_rss
                members.append({"pid": process.pid, "pgid": pgid, "name": process.info["name"], "rss_bytes": process_rss})
        except (ProcessLookupError, PermissionError, psutil.NoSuchProcess):
            continue
    return {
        "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "mem_available_kib": values.get("MemAvailable"),
        "swap_free_kib": values.get("SwapFree"),
        "swap_total_kib": values.get("SwapTotal"),
        "owned_cell_rss_kib": rss // 1024,
        "owned_cell_members": sorted(members, key=lambda item: item["pid"]),
    }


def _attempt_result(
    manifest, profile, key, argv, attempt, started, start, returncode,
    timed_out, report, files, *, report_error=None, operational_error=None,
    cleanup_records=None, resource_aborted=None,
) -> dict:
    alias, backend, feature = key
    execution_status = (
        "NOT_RUN" if returncode is None
        else "FAIL" if returncode != 0 or timed_out
        else "PASS"
    )
    identity_match = bool(
        report is not None
        and report.get("profile") == profile.canonical_profile
        and report.get("p5_feature") == feature
        and report.get("grammar_backend") == backend
    )
    status = (
        "PASS" if execution_status == "PASS" and report is not None
        and report.get("status") == "PASS" and identity_match
        else "FAILED"
    )
    reasons = []
    if resource_aborted is not None:
        reasons.append("RESOURCE_ABORT")
    if operational_error is not None:
        reasons.append("EXECUTION_ERROR")
    if execution_status == "FAIL":
        reasons.append("EXECUTION_FAIL")
    if report_error is not None:
        reasons.append("INVALID_REPORT")
    elif report is None:
        reasons.append("MISSING_REPORT")
    elif report.get("status") != "PASS":
        reasons.append("REPORT_FAIL")
    if report is not None and not identity_match:
        reasons.append("REPORT_IDENTITY_MISMATCH")
    outcome = "ERROR" if resource_aborted is not None or operational_error is not None or report_error is not None else "PASS" if status == "PASS" else "FAIL"
    result = {
        "schema": CELL_SCHEMA,
        "profile_alias": alias,
        "canonical_profile": profile.canonical_profile,
        "backend": backend,
        "feature": feature,
        "attempt": _attempt_number(attempt),
        "status": status,
        "outcome": outcome,
        "execution_status": execution_status,
        "report_status": "ERROR" if report_error is not None else "MISSING" if report is None else report.get("status", "MISSING"),
        "failure_reasons": reasons,
        "argv": argv,
        "returncode": returncode,
        "timed_out": timed_out,
        "seconds": time.monotonic() - start,
        "started_utc": started,
        "finished_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "files_sha256": files,
        "grammar_backend_effect": manifest.features[feature]["grammar_backend_effect"],
        "shared_http_lock": "/tmp/scheme3-p4-http.lock",
        "owned_service_cleanup": cleanup_records or [],
        "resource_aborted": resource_aborted is not None,
        "resource_abort": resource_aborted,
        "native_architecture_or_model_quality_claims": False,
        "real_mtp_head": False if feature == "F8" else None,
    }
    if resource_aborted is not None:
        result["error"] = "RESOURCE_ABORT: owned cell driver/service groups terminated; no matrix-wide kill"
    elif operational_error is not None:
        result["error"] = operational_error
    elif report_error is not None:
        result["error"] = report_error
    elif report is not None and report.get("error"):
        result["error"] = report["error"]
    elif status == "FAILED":
        result["error"] = "driver/report FAIL; inspect execution_status, report_status, failure_reasons and immutable driver.log"
    return result


def _operational_attempt(manifest, profile, key, argv, attempt: Path, hashes: dict, error: Exception) -> dict:
    started = datetime.datetime.now(datetime.UTC).isoformat()
    start = time.monotonic()
    command = _command_document(manifest, profile, key, argv, attempt, hashes)
    message = f"{type(error).__name__}: {error}"
    with (attempt / "driver.log").open("x", encoding="utf-8") as log:
        log.write(json.dumps(command, sort_keys=True) + "\n")
        log.write("CELL_EXECUTION_ERROR " + message + "\n")
    files = {"command.json": sha256_file(attempt / "command.json"), "driver.log": sha256_file(attempt / "driver.log")}
    result = _attempt_result(
        manifest, profile, key, argv, attempt, started, start, None, False, None,
        files, operational_error=message,
    )
    _json_write_new(attempt / "cell.json", result)
    return result


def _execute_attempt(
    manifest,
    profile,
    key,
    argv,
    attempt: Path,
    hashes: dict,
    timeout_seconds: int,
    complete_inventory: bool = False,
) -> dict:
    command_document = _command_document(manifest, profile, key, argv, attempt, hashes)
    started = command_document["started_utc"]
    wall_start = time.time()
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHONDONTWRITEBYTECODE": "1",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "VLLM_TARGET_DEVICE": "cpu",
            "MIXED_GRAMMAR_WORKER_MAX_PROCESSES": "1",
            "MIXED_GRAMMAR_MAX_THREADS": "1",
            "MIXED_GRAMMAR_RULE_CACHE": "0",
            "RAYON_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TOKIO_WORKER_THREADS": "1",
        }
    )
    start = time.monotonic()
    timed_out = False
    returncode = None
    operational_error = None
    report_error = None
    resource_aborted = None
    owned_groups = set()
    cleanup_records = []
    resource_count = 0
    max_owned_rss = 0
    min_mem_available = None
    min_swap_free = None
    max_swap_used = 0
    resource_context = (
        (attempt / "resource-monitor.jsonl").open("x", encoding="utf-8", buffering=1)
        if complete_inventory else nullcontext()
    )
    with (attempt / "driver.log").open("x", encoding="utf-8") as log, resource_context as resource_log:
        log.write(json.dumps(command_document, sort_keys=True) + "\n")
        log.flush()
        process = None
        try:
            try:
                process = subprocess.Popen(
                    argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, env=environment,
                    start_new_session=os.name == "posix",
                )
            except Exception as error:
                if not complete_inventory:
                    raise
                operational_error = f"{type(error).__name__}: {error}"
                log.write("CELL_EXECUTION_ERROR " + operational_error + "\n")
            if process is not None:
                if not complete_inventory:
                    try:
                        returncode = process.wait(timeout=timeout_seconds)
                    except subprocess.TimeoutExpired:
                        timed_out = True
                        _terminate_process(process)
                        returncode = process.returncode
                else:
                    deadline = time.monotonic() + timeout_seconds
                    while True:
                        owned_groups.update(_descendant_service_groups(process.pid))
                        sample = _resource_sample(process.pid, owned_groups)
                        resource_count += 1
                        max_owned_rss = max(max_owned_rss, sample["owned_cell_rss_kib"])
                        min_mem_available = sample["mem_available_kib"] if min_mem_available is None else min(min_mem_available, sample["mem_available_kib"])
                        min_swap_free = sample["swap_free_kib"] if min_swap_free is None else min(min_swap_free, sample["swap_free_kib"])
                        max_swap_used = max(max_swap_used, sample["swap_total_kib"] - sample["swap_free_kib"])
                        resource_log.write(json.dumps(sample, sort_keys=True) + "\n")
                        low_memory_and_swap = (
                            sample["mem_available_kib"] < 2 * 1024 * 1024
                            and sample["swap_free_kib"] < 2 * 1024 * 1024
                        )
                        swap_imminent = sample["swap_free_kib"] < 2 * 1024 * 1024
                        if (low_memory_and_swap or swap_imminent) and process.poll() is None:
                            resource_aborted = {
                                "reason": "MEM_AND_SWAP_LOW" if low_memory_and_swap else "SWAP_IMMINENT_EXHAUSTION",
                                "sample": sample,
                                "matrix_wide_kill": False,
                            }
                            owned_groups.update(_descendant_service_groups(process.pid))
                            cleanup_records.extend(_cleanup_service_groups(owned_groups, process.pid, wall_start))
                            _terminate_process(process)
                            returncode = process.returncode
                            break
                        remaining = deadline - time.monotonic()
                        try:
                            returncode = process.wait(timeout=max(0.001, min(1.0, remaining)))
                            owned_groups.update(_descendant_service_groups(process.pid))
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                timed_out = True
                                owned_groups.update(_descendant_service_groups(process.pid))
                                _terminate_process(process)
                                returncode = process.returncode
                                break
        except BaseException:
            if process is not None:
                if complete_inventory:
                    owned_groups.update(_descendant_service_groups(process.pid))
                _terminate_process(process)
            raise
        finally:
            if complete_inventory:
                cleanup_records.extend(_cleanup_service_groups(owned_groups, process.pid if process is not None else -1, wall_start))
    if complete_inventory:
        _json_write_new(attempt / "resource-summary.json", {
            "schema": "scheme3-p5-cell-resource-summary-v1",
            "sample_count": resource_count,
            "interval_seconds_max": 1.0,
            "max_owned_cell_rss_kib": max_owned_rss,
            "min_mem_available_kib": min_mem_available,
            "min_swap_free_kib": min_swap_free,
            "max_swap_used_kib": max_swap_used,
            "resource_aborted": resource_aborted is not None,
            "abort_condition": "(MemAvailable<2GiB AND SwapFree<2GiB) OR SwapFree<2GiB",
            "owned_cell_groups_only": True,
            "matrix_wide_kill": False,
        })
    report_path = attempt / "work/report.json"
    try:
        report = _load_json(report_path) if report_path.is_file() else None
    except Exception as error:
        if not complete_inventory:
            raise
        report = None
        report_error = f"{type(error).__name__}: {error}"
    files = {"command.json": sha256_file(attempt / "command.json"), "driver.log": sha256_file(attempt / "driver.log")}
    if complete_inventory:
        files["resource-monitor.jsonl"] = sha256_file(attempt / "resource-monitor.jsonl")
        files["resource-summary.json"] = sha256_file(attempt / "resource-summary.json")
    if report_path.is_file():
        files["work/report.json"] = sha256_file(report_path)
    result = _attempt_result(
        manifest, profile, key, argv, attempt, started, start, returncode,
        timed_out, report, files, report_error=report_error,
        operational_error=operational_error, cleanup_records=cleanup_records,
        resource_aborted=resource_aborted,
    )
    _json_write_new(attempt / "cell.json", result)
    return result


def _run_complete_inventory(args, manifest, keys, output: Path, input_root: Path, python: Path) -> dict:
    if args.profile is not None or args.backend is not None or args.feature is not None:
        raise ValueError("complete-inventory mode forbids profile/backend/feature selection")
    if len(keys) != 144 or len(set(keys)) != 144:
        raise ValueError("complete-inventory mode requires exactly 9*2*8 cells")
    if output.exists() and any(output.iterdir()):
        raise ValueError("complete-inventory mode requires a new or empty output root")
    output.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    results = {}
    prepared = set()
    preparation_errors = {}
    for key in keys:
        alias, backend, feature = key
        profile = manifest.by_alias(alias)
        cell = output / "cells" / alias / backend / feature
        attempt = cell / "attempts" / "0001"
        attempt.mkdir(parents=True, exist_ok=False)
        argv = cell_command(
            manifest, profile, backend, feature, output=attempt / "work",
            input_root=input_root, python=python,
        )
        if alias not in prepared and alias not in preparation_errors:
            try:
                prepare_profile_inputs(profile, input_root / alias)
                prepared.add(alias)
            except Exception as error:
                preparation_errors[alias] = error
        if alias in preparation_errors:
            result = _operational_attempt(
                manifest, profile, key, argv, attempt, hashes, preparation_errors[alias]
            )
        else:
            with _shared_http_lock():
                result = _execute_attempt(
                    manifest, profile, key, argv, attempt, hashes,
                    args.cell_timeout_seconds, complete_inventory=True,
                )
        results[key] = result
        print("COMPLETE_INVENTORY_CELL", key, result["status"], result["outcome"], flush=True)
    if set(results) != set(keys):
        raise RuntimeError("complete-inventory internal cell coverage mismatch")
    for key in keys:
        attempts = output / "cells" / key[0] / key[1] / key[2] / "attempts"
        if [path.name for path in attempts.iterdir() if path.is_dir()] != ["0001"]:
            raise RuntimeError(f"complete-inventory attempt0001 exclusivity mismatch: {key}")
    if source_hashes() != hashes:
        raise RuntimeError("source inventory changed during complete-inventory run")
    aggregate = aggregate_matrix(results, keys)
    aggregate.update({
        "manifest": str(manifest.path),
        "manifest_sha256": manifest.source_sha256,
        "inventory_sha256": manifest.inventory_sha256,
        "source_sha256": hashes,
        "source_sha256_after": source_hashes(),
        "source_unchanged": True,
        "serial_execution": True,
        "complete_inventory": True,
        "continue_on_cell_failure": True,
        "attempt0001_exactly_once_per_cell": True,
        "cell_assertions_relaxed": False,
        "resource_sampling_per_cell": True,
        "resource_abort_continues_after_owned_cell_cleanup": True,
        "matrix_wide_resource_kill": False,
        "resume_or_retry_used": False,
        "shared_http_lock": "/tmp/scheme3-p4-http.lock",
        "new_http_routes": False,
    })
    aggregate_path = _next_aggregate_path(output)
    _json_write_new(aggregate_path, aggregate)
    aggregate["aggregate_path"] = str(aggregate_path)
    return aggregate


@contextmanager
def _shared_http_lock():
    """Serialize every real HTTP cell with the existing P4 driver."""
    if os.name != "posix":
        raise RuntimeError("the shared P4/P5 HTTP lock requires the WSL POSIX runtime")
    import fcntl

    path = Path("/tmp/scheme3-p4-http.lock")
    with path.open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield path
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def run_matrix(args) -> dict:
    manifest = load_p5_text_manifest(args.manifest)
    aliases = args.profile or list(manifest.profiles)
    keys = matrix_keys(manifest, aliases, args.backend, args.feature)
    complete_inventory = getattr(args, "complete_inventory_continue_on_cell_failure", False)
    if complete_inventory and (args.profile is not None or args.backend is not None or args.feature is not None):
        raise ValueError("complete-inventory mode forbids all cell filters")
    output = args.output.resolve()
    input_root = args.input_root.resolve()
    python = _validated_interpreter(args.python)
    plans = []
    for alias, backend, feature in keys:
        profile = manifest.by_alias(alias)
        # Planning uses attempt 0001; real resume resolves the actual next attempt.
        work = output / "cells" / alias / backend / feature / "attempts/0001/work"
        argv = cell_command(
            manifest,
            profile,
            backend,
            feature,
            output=work,
            input_root=input_root,
            python=python,
        )
        plans.append(
            {
                "key": [alias, backend, feature],
                "argv": argv,
                "grammar_backend_effect": manifest.features[feature]["grammar_backend_effect"],
                "shared_http_lock": "/tmp/scheme3-p4-http.lock",
            }
        )
    if args.dry_run:
        return {
            "schema": MATRIX_SCHEMA,
            "status": "DRY_RUN",
            "selected_cells": len(keys),
            "full_matrix_cells": 144,
            "commands": plans,
            "writes_performed": False,
            "processes_started": False,
            "native_architecture_or_model_quality_claims": False,
            "f9_in_scope": False,
            "complete_inventory": complete_inventory,
            "continue_on_cell_failure": complete_inventory,
            "attempt0001_exactly_once_per_cell": complete_inventory,
            "cell_assertions_relaxed": False,
        }

    if complete_inventory:
        return _run_complete_inventory(args, manifest, keys, output, input_root, python)
    output.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    results = collect_latest_results(output)
    unexpected = set(results) - set(keys)
    if unexpected:
        raise ValueError(f"output contains cells outside this selection: {sorted(unexpected)}")
    prepared = set()
    for key in keys:
        alias, backend, feature = key
        profile = manifest.by_alias(alias)
        cell = output / "cells" / alias / backend / feature
        existing = results.get(key)
        planned_attempt = existing["attempt"] if existing is not None and existing["status"] == "PASS" else 1
        argv = cell_command(
            manifest,
            profile,
            backend,
            feature,
            output=cell / "attempts" / f"{planned_attempt:04d}" / "work",
            input_root=input_root,
            python=python,
        )
        if existing is not None and existing["status"] == "PASS":
            old_attempt = cell / "attempts" / f"{existing['attempt']:04d}"
            if existing["argv"] != argv or _load_json(old_attempt / "command.json").get("source_sha256") != hashes:
                raise ValueError(f"refusing to resume PASS with changed command/source: {key}")
            continue
        if alias not in prepared:
            prepare_profile_inputs(profile, input_root / alias)
            prepared.add(alias)
        attempt = _next_attempt(cell)
        attempt.mkdir(parents=False, exist_ok=False)
        argv = cell_command(
            manifest,
            profile,
            backend,
            feature,
            output=attempt / "work",
            input_root=input_root,
            python=python,
        )
        with _shared_http_lock():
            results[key] = _execute_attempt(
                manifest, profile, key, argv, attempt, hashes, args.cell_timeout_seconds
            )
    aggregate = aggregate_matrix(results, keys)
    aggregate.update(
        {
            "manifest": str(manifest.path),
            "manifest_sha256": manifest.source_sha256,
            "inventory_sha256": manifest.inventory_sha256,
            "source_sha256": hashes,
            "serial_execution": True,
            "shared_http_lock": "/tmp/scheme3-p4-http.lock",
            "new_http_routes": False,
        }
    )
    aggregate_path = _next_aggregate_path(output)
    _json_write_new(aggregate_path, aggregate)
    aggregate["aggregate_path"] = str(aggregate_path)
    return aggregate


DEFAULT_MANIFEST = ROOT / "verification/manifests/nine-model-p5-text-v1.json"


def _list(value: str) -> list[str]:
    result = [item for item in value.split(",") if item]
    if not result:
        raise argparse.ArgumentTypeError("expected a nonempty comma-separated list")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-root", type=Path, default=ROOT / "artifacts/p5-text-inputs-v1")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--profile", action="append", type=_list, help="alias or comma-separated aliases; repeatable")
    parser.add_argument("--backend", action="append", type=_list, choices=None)
    parser.add_argument("--feature", action="append", type=_list)
    parser.add_argument("--cell-timeout-seconds", type=int, default=10800)
    parser.add_argument(
        "--complete-inventory-continue-on-cell-failure", action="store_true",
        help="new full 144-cell root; exactly attempt 0001 per cell; record FAIL/ERROR and continue",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for name in ("profile", "backend", "feature"):
        value = getattr(args, name)
        setattr(args, name, [item for group in value or [] for item in group] or None)
    if args.cell_timeout_seconds <= 0:
        parser.error("--cell-timeout-seconds must be positive")
    result = run_matrix(args)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result["status"] in {"DRY_RUN", "PASS"} or result.get("selected_pass") else 1


# Imported late so --help and dry-run do not import tokenizer/vLLM bindings.
from mixed_tokenizer.p5_inputs import prepare_profile_inputs


if __name__ == "__main__":
    raise SystemExit(main())
