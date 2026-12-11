"""Run and independently aggregate the Scheme-3 local functional campaign.

The functional profile binds all evidence to the current dirty/untracked source
worktrees. It never grants production rollout or full Stage-4 performance,
model-quality, distributed-deployment, or production-activation approval.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parent
SCRIPT = Path(__file__).resolve()
PYTHON = Path(sys.executable)
VLLM = REPOSITORY / "vllm"
LLGUIDANCE = REPOSITORY / "llguidance"
XGRAMMAR = REPOSITORY / "xgrammar"
OFFLINE = REPOSITORY / ".offline-llguidance"
HF_HOME = OFFLINE / "huggingface"
SOURCE_DIR = ROOT / "artifacts/t03/source-qwen38-27b"
XGRAMMAR_LIBRARY = XGRAMMAR / "build/install/platlib/xgrammar"
PREPARED_PROFILES = OFFLINE / "scheme3-profiles-prepared-wire-v1"
TINY_BRIDGE = OFFLINE / "target/debug/examples/tiny_model_bridge"

REPOSITORIES = {
    "mixed-tokenizer": {
        "path": ROOT,
        "status_paths": ("src", "scripts", "tests", "requirements-task03.txt"),
    },
    "vllm": {"path": VLLM, "status_paths": ("vllm", "tests")},
    "llguidance": {
        "path": LLGUIDANCE,
        "status_paths": (
            "Cargo.lock",
            "Cargo.toml",
            "derivre",
            "parser",
            "python",
            "python_ext",
            "scheme3",
            "toktrie",
        ),
    },
    "xgrammar": {
        "path": XGRAMMAR,
        "status_paths": (
            "CMakeLists.txt",
            "cmake",
            "cpp",
            "examples",
            "include",
            "pyproject.toml",
            "python",
            "scripts",
            "tests",
        ),
    },
}
EXCLUDED_DIRECTORIES = {
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
}
EXPECTED_STEPS = (
    "static-checks",
    "mixed-full",
    "native-guidance-manager",
    "vllm-focused",
    "async-cancel",
    "native-process",
    "resource-matrix",
    "service-all",
    "unsigned-distribution",
    "signed-distribution",
    "enginecore",
)
MIXED_RUFF_FILES = frozenset(
    {
        "scripts/run_stage4_service.py",
        "scripts/run_stage4_resource_matrix.py",
        "scripts/run_stage4_authenticated_channel.py",
        "scripts/verify_stage4_distribution.py",
        "scripts/sign_stage4_distribution.py",
        "scripts/deploy_stage4_distribution.py",
        "scripts/verify_stage4_local.py",
        "scripts/stage4_fault_injection/sitecustomize.py",
        "tests/test_stage3_dual_backend.py",
        "tests/test_stage4_native_process_domain.py",
        "tests/test_stage4_local_verification.py",
        "tests/test_distribution_auth.py",
        "tests/test_service.py",
    }
)
ASYNC_CASES = ("parallel_cancel_n=1", "parallel_cancel_n=3", "repeated_cancel")
WARNING = b"There appear to be "
PRIVACY_PROBES = (
    b"multipleOf",
    b"byte_permutation",
    b"source-qwen38-27b",
    b"<tool>",
    b"STAGE4_PRIVATE_PLAINTEXT_7F31C9",
    b"Stage-4 private injected exception",
)
IMPLEMENTATION_SOURCES = {
    "service_guard": "mixed-tokenizer/src/mixed_tokenizer/service_guard.py",
    "grammar_build": "mixed-tokenizer/src/mixed_tokenizer/grammar_build.py",
    "llguidance_build": "mixed-tokenizer/src/mixed_tokenizer/llguidance_build.py",
    "engine_process_utils": "vllm/vllm/v1/engine/utils.py",
}


class EvidenceError(RuntimeError):
    """An evidence file or campaign invariant does not meet its contract."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise EvidenceError(message)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(document: object) -> str:
    raw = json.dumps(
        document, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def load_json(path: Path) -> dict:
    document = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(document, dict), f"expected JSON object: {path}")
    return document


def write_json(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")


def file_record(path: Path) -> dict:
    path = path.resolve(strict=True)
    try:
        reference = path.relative_to(REPOSITORY).as_posix()
    except ValueError:
        reference = str(path)
    return {"path": reference, "sha256": sha256(path)}


def source_path_included(relative: str) -> bool:
    path = Path(relative)
    return not (
        any(part in EXCLUDED_DIRECTORIES for part in path.parts)
        or path.suffix in {".pyc", ".pyo"}
    )


def source_manifest() -> dict:
    manifest = {"format": "scheme3-dirty-worktree-v1", "repositories": {}}
    for name, definition in REPOSITORIES.items():
        repository = definition["path"]
        command = [
            "git",
            "-C",
            str(repository),
            "rev-parse",
            "HEAD",
        ]
        head = subprocess.check_output(command, text=True).strip()
        entries = []
        status_paths = definition["status_paths"]
        if status_paths:
            command = [
                "git",
                "-C",
                str(repository),
                "status",
                "--porcelain=v1",
                "-z",
                "--untracked-files=all",
                "--",
                *status_paths,
            ]
            raw = subprocess.check_output(command)
            for item in raw.split(b"\0"):
                if not item:
                    continue
                decoded = item.decode("utf-8")
                require(len(decoded) >= 4, f"invalid git status entry: {decoded!r}")
                status = decoded[:2]
                relative = decoded[3:]
                require("R" not in status and "C" not in status, "renames unsupported")
                if not source_path_included(relative):
                    continue
                path = repository / relative
                require(path.is_file(), f"missing worktree source file: {path}")
                entries.append(
                    {
                        "path": relative,
                        "status": status,
                        "bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )
        entries.sort(key=lambda entry: entry["path"])
        manifest["repositories"][name] = {
            "head": head,
            "changed_or_untracked_files": entries,
        }
    manifest["sha256"] = canonical_hash(manifest)
    return manifest


def campaign_environment(campaign: Path) -> tuple[dict[str, str], dict]:
    reports = campaign / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    python_path = [
        ROOT / "src",
        ROOT / "tests",
        ROOT / "scripts",
        VLLM,
        XGRAMMAR / "python",
    ]
    environment = os.environ.copy()
    values = {
        "VLLM_TARGET_DEVICE": "cpu",
        "HF_HOME": str(HF_HOME),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "LD_LIBRARY_PATH": str(XGRAMMAR_LIBRARY),
        "PYTHONPATH": os.pathsep.join(str(path) for path in python_path),
        "MIXED_TOKENIZER_SOURCE_DIR": str(SOURCE_DIR),
        "SCHEME3_EXTRA_ARTIFACTS": str(PREPARED_PROFILES),
        "SCHEME3_TINY_BRIDGE": str(TINY_BRIDGE),
        "MIXED_GRAMMAR_RULE_CACHE_REPORT": str(reports / "rule-cache.json"),
        "MIXED_GRAMMAR_THREADS_REPORT": str(reports / "threading.json"),
        "MIXED_LIFECYCLE_REPORT": str(reports / "lifecycle.json"),
        "MIXED_GRAMMAR_EQUIVALENCE_REPORT": str(reports / "equivalence.json"),
        "MIXED_TINY_E2E_REPORT": str(reports / "tiny-e2e.json"),
    }
    environment.update(values)
    manifest = {key: environment[key] for key in sorted(values)}
    manifest["python"] = str(PYTHON)
    return environment, manifest


def preflight(environment: dict[str, str]) -> None:
    for path in (SOURCE_DIR, HF_HOME, PREPARED_PROFILES, XGRAMMAR_LIBRARY):
        require(path.is_dir(), f"required validation directory is absent: {path}")
    require(TINY_BRIDGE.is_file(), f"tiny bridge is absent: {TINY_BRIDGE}")
    require(os.access(TINY_BRIDGE, os.X_OK), "tiny bridge is not executable")
    for variable in ("HF_HOME", "MIXED_TOKENIZER_SOURCE_DIR", "PYTHONPATH"):
        require(bool(environment.get(variable)), f"missing environment: {variable}")


def shm_snapshot() -> dict[str, int]:
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return {}
    return {
        path.name: path.stat().st_size
        for path in shm.iterdir()
        if path.name.startswith("vllm_") and path.is_file()
    }


def process_group_members(process_group: int) -> list[dict]:
    members = []
    for process in psutil.process_iter(("pid", "status")):
        try:
            if os.getpgid(process.pid) == process_group:
                members.append({"pid": process.pid, "status": process.status()})
        except (OSError, psutil.Error):
            continue
    return sorted(members, key=lambda member: member["pid"])


def snapshot_process_tree(parent_pid: int, owned: dict[int, float]) -> None:
    """Remember descendants even if they later enter a new session or are orphaned."""
    try:
        parent = psutil.Process(parent_pid)
        descendants = parent.children(recursive=True)
    except (OSError, psutil.Error):
        return
    for process in descendants:
        try:
            owned[process.pid] = process.create_time()
        except (OSError, psutil.Error):
            continue


def owned_process_members(owned: dict[int, float]) -> list[dict]:
    members = []
    for pid, create_time in owned.items():
        try:
            process = psutil.Process(pid)
            if process.create_time() == create_time:
                members.append({"pid": pid, "status": process.status()})
        except (OSError, psutil.Error):
            continue
    return sorted(members, key=lambda member: member["pid"])


def combined_process_members(process_group: int, owned: dict[int, float]) -> list[dict]:
    members = {member["pid"]: member for member in process_group_members(process_group)}
    members.update({member["pid"]: member for member in owned_process_members(owned)})
    return sorted(members.values(), key=lambda member: member["pid"])


def terminate_process_group(
    process_group: int, owned: dict[int, float] | None = None
) -> None:
    owned = owned or {}
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process_group, signal.SIGTERM)
    for member in owned_process_members(owned):
        if member["status"] == psutil.STATUS_ZOMBIE:
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(member["pid"], signal.SIGTERM)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if not any(
            member["status"] != psutil.STATUS_ZOMBIE
            for member in combined_process_members(process_group, owned)
        ):
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process_group, signal.SIGKILL)
    for member in owned_process_members(owned):
        if member["status"] == psutil.STATUS_ZOMBIE:
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(member["pid"], signal.SIGKILL)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        if not any(
            member["status"] != psutil.STATUS_ZOMBIE
            for member in combined_process_members(process_group, owned)
        ):
            return
        time.sleep(0.05)


def run_step(
    name: str,
    command: list[str],
    *,
    cwd: Path,
    environment: dict[str, str],
    log: Path,
    timeout_seconds: int,
) -> dict:
    started = time.monotonic()
    record = {
        "name": name,
        "command": command,
        "cwd": str(cwd),
        "started_utc": utc_now(),
        "timeout_seconds": timeout_seconds,
    }
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[stage4-local] START {name}", flush=True)
    with log.open("wb") as output:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        owned = {}
        deadline = started + timeout_seconds
        try:
            while True:
                snapshot_process_tree(process.pid, owned)
                remaining = deadline - time.monotonic()
                try:
                    returncode = process.wait(timeout=max(0, min(0.1, remaining)))
                    break
                except subprocess.TimeoutExpired:
                    if remaining > 0:
                        continue
                    timed_out = True
                    snapshot_process_tree(process.pid, owned)
                    terminate_process_group(process.pid, owned)
                    returncode = process.wait()
                    break
        except BaseException:
            snapshot_process_tree(process.pid, owned)
            terminate_process_group(process.pid, owned)
            process.wait()
            raise
    members = combined_process_members(process.pid, owned)
    live = [member for member in members if member["status"] != psutil.STATUS_ZOMBIE]
    cleanup_attempted = bool(live)
    if live:
        terminate_process_group(process.pid, owned)
        members = combined_process_members(process.pid, owned)
        live = [
            member for member in members if member["status"] != psutil.STATUS_ZOMBIE
        ]
    record.update(
        {
            "ended_utc": utc_now(),
            "duration_seconds": round(time.monotonic() - started, 3),
            "returncode": returncode,
            "timed_out": timed_out,
            "log": str(log.resolve()),
            "log_sha256": sha256(log),
            "process_group": process.pid,
            "owned_processes_observed": len(owned),
            "live_processes_after": live,
            "zombie_processes_after": [
                member for member in members if member["status"] == psutil.STATUS_ZOMBIE
            ],
            "orphan_cleanup_attempted": cleanup_attempted,
            "status": "PASS"
            if returncode == 0 and not timed_out and not live and not cleanup_attempted
            else "FAIL",
        }
    )
    print(f"[stage4-local] END {name}: {record['status']}", flush=True)
    return record


def ruff_scope_includes(repository: str, relative: str) -> bool:
    if repository == "vllm":
        return True
    if repository == "mixed-tokenizer":
        return relative.startswith("src/") or relative in MIXED_RUFF_FILES
    if repository == "llguidance":
        return relative.startswith("python/llguidance/")
    return False


def static_checks(output: Path) -> int:
    manifest = source_manifest()
    files_by_repository = {name: [] for name in REPOSITORIES}
    for repository, definition in manifest["repositories"].items():
        for entry in definition["changed_or_untracked_files"]:
            relative = entry["path"]
            if relative.endswith(".py"):
                files_by_repository[repository].append(relative)
    python_files = sorted(
        str(REPOSITORIES[repository]["path"] / relative)
        for repository, files in files_by_repository.items()
        for relative in files
    )
    ruff_python_files = sorted(
        str(REPOSITORIES[repository]["path"] / relative)
        for repository, files in files_by_repository.items()
        for relative in files
        if ruff_scope_includes(repository, relative)
    )
    commands = []
    for repository, files in files_by_repository.items():
        files = sorted(set(files))
        if not files:
            continue
        cwd = REPOSITORIES[repository]["path"]
        ruff_files = [
            relative for relative in files if ruff_scope_includes(repository, relative)
        ]
        if ruff_files:
            commands.extend(
                (
                    (cwd, [str(PYTHON), "-B", "-m", "ruff", "check", *ruff_files]),
                    (
                        cwd,
                        [
                            str(PYTHON),
                            "-B",
                            "-m",
                            "ruff",
                            "format",
                            "--check",
                            *ruff_files,
                        ],
                    ),
                )
            )
        commands.append((cwd, [str(PYTHON), "-B", "-m", "py_compile", *files]))
    commands.extend(
        (ROOT, ["git", "-C", str(definition["path"]), "diff", "--check"])
        for definition in REPOSITORIES.values()
    )
    records = []
    for cwd, command in commands:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=campaign_environment(output.parent)[0],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=300,
            check=False,
        )
        records.append(
            {
                "cwd": str(cwd),
                "command": command,
                "returncode": completed.returncode,
                "output": completed.stdout,
            }
        )
    report = {
        "task": "SCHEME3_LOCAL_STATIC_CHECKS",
        "status": "PASS" if all(r["returncode"] == 0 for r in records) else "FAIL",
        "driver_sha256": sha256(SCRIPT),
        "checked_python_files": python_files,
        "ruff_python_files": ruff_python_files,
        "commands": records,
    }
    write_json(output, report)
    return 0 if report["status"] == "PASS" else 1


def async_cancel_checks(output: Path) -> int:
    sys.path.insert(0, str(VLLM / "tests/v1/engine"))
    from test_admission_control import (
        test_parallel_admission_cancellation_cleans_up_all_children,
        test_repeated_cancellation_cannot_interrupt_core_abort,
    )

    async def execute() -> list[str]:
        completed = []
        for n in (1, 3):
            await test_parallel_admission_cancellation_cleans_up_all_children(n)
            completed.append(f"parallel_cancel_n={n}")
        await test_repeated_cancellation_cannot_interrupt_core_abort()
        completed.append("repeated_cancel")
        return completed

    cases = asyncio.run(execute())
    require(tuple(cases) == ASYNC_CASES, "unexpected async cancellation cases")
    write_json(
        output,
        {
            "task": "SCHEME3_LOCAL_ASYNC_CANCEL",
            "status": "PASS",
            "driver_sha256": sha256(SCRIPT),
            "cases": cases,
        },
    )
    return 0


def campaign_commands(campaign: Path, environment: dict[str, str]) -> dict[str, dict]:
    evidence = campaign / "evidence"
    logs = campaign / "logs"
    python = str(PYTHON)
    pytest_arguments = {
        "mixed-full": (
            ROOT,
            [
                python,
                "-B",
                "-m",
                "pytest",
                "-q",
                "tests",
                f"--junitxml={evidence / 'mixed-full.xml'}",
            ],
            1800,
        ),
        "native-guidance-manager": (
            VLLM,
            [
                python,
                "-B",
                "-m",
                "pytest",
                "-q",
                "tests/v1/structured_output/test_backend_guidance.py",
                "tests/v1/structured_output/test_guidance_negative_draft_tokens.py",
                "tests/v1/structured_output/test_structured_output_manager.py",
                f"--junitxml={evidence / 'native-guidance-manager.xml'}",
            ],
            300,
        ),
        "vllm-focused": (
            VLLM,
            [
                python,
                "-B",
                "-m",
                "pytest",
                "-q",
                "tests/v1/structured_output/test_scheme3_bitmask_apply.py",
                "tests/v1/engine/test_input_processor_request_id.py",
                "tests/v1/engine/test_shm_cleanup_lease.py",
                "tests/v1/structured_output/test_request.py",
                f"--junitxml={evidence / 'vllm-focused.xml'}",
            ],
            300,
        ),
        "native-process": (
            ROOT,
            [
                python,
                "-B",
                "-m",
                "pytest",
                "-q",
                "tests/test_stage4_native_process_domain.py",
                f"--junitxml={evidence / 'native-process.xml'}",
            ],
            300,
        ),
    }
    commands = {
        "static-checks": (
            ROOT,
            [
                python,
                "-B",
                str(SCRIPT),
                "static-checks",
                "--output",
                str(evidence / "static-checks.json"),
            ],
            300,
        ),
        **pytest_arguments,
        "async-cancel": (
            VLLM,
            [
                python,
                "-B",
                str(SCRIPT),
                "async-cancel",
                "--output",
                str(evidence / "async-cancel.json"),
            ],
            120,
        ),
        "service-all": (
            ROOT,
            [
                python,
                "-B",
                "scripts/run_stage4_service.py",
                "--only",
                "all",
                "--output",
                str(evidence / "service-all"),
            ],
            1800,
        ),
        "enginecore": (
            ROOT,
            [
                python,
                "-B",
                "scripts/run_stage4_service.py",
                "--only",
                "enginecore",
                "--output",
                str(evidence / "enginecore"),
            ],
            600,
        ),
        "resource-matrix": (
            ROOT,
            [
                python,
                "-B",
                "scripts/run_stage4_resource_matrix.py",
                "--output",
                str(evidence / "resource-matrix"),
            ],
            600,
        ),
        "unsigned-distribution": (
            ROOT,
            [
                python,
                "-B",
                "scripts/verify_stage4_distribution.py",
                "--functional",
                str(evidence / "service-all/results.json"),
                "--output",
                str(evidence / "unsigned-distribution"),
            ],
            300,
        ),
        "signed-distribution": (
            ROOT,
            [
                python,
                "-B",
                "scripts/run_stage4_authenticated_channel.py",
                "--functional",
                str(evidence / "service-all/results.json"),
                "--unsigned-results",
                str(evidence / "unsigned-distribution/results.json"),
                "--output",
                str(evidence / "signed-distribution"),
            ],
            300,
        ),
    }
    return {
        name: {
            "command": command,
            "cwd": cwd,
            "environment": environment,
            "log": logs / f"{name}.log",
            "timeout_seconds": timeout,
        }
        for name, (cwd, command, timeout) in commands.items()
    }


def run_campaign(output: Path, selected_steps: list[str] | None) -> int:
    require(not output.exists(), f"campaign output already exists: {output}")
    output.mkdir(parents=True)
    (output / "evidence").mkdir()
    environment, environment_manifest = campaign_environment(output)
    preflight(environment)
    before = source_manifest()
    before_path = output / "source-before.json"
    write_json(before_path, before)
    state = {
        "task": "SCHEME3_LOCAL_FUNCTIONAL_CAMPAIGN",
        "format": "scheme3-local-campaign-v1",
        "status": "RUNNING",
        "profile": "functional",
        "started_utc": utc_now(),
        "campaign": str(output),
        "environment": environment_manifest,
        "source_before": file_record(before_path),
        "shm_before": shm_snapshot(),
        "steps": [],
    }
    state_path = output / "run-state.json"
    write_json(state_path, state)
    commands = campaign_commands(output, environment)
    steps = selected_steps or list(EXPECTED_STEPS)
    require(set(steps) <= set(EXPECTED_STEPS), "unknown campaign step")
    require(len(steps) == len(set(steps)), "duplicate campaign step")
    failure = None
    try:
        for name in EXPECTED_STEPS:
            if name not in steps:
                continue
            record = run_step(name=name, **commands[name])
            state["steps"].append(record)
            write_json(state_path, state)
            if record["status"] != "PASS":
                failure = f"step failed: {name}"
                break
    except Exception as error:  # noqa: BLE001 - campaign failures must be aggregated
        failure = f"runner error: {type(error).__name__}: {error}"
    finally:
        after = source_manifest()
        after_path = output / "source-after.json"
        write_json(after_path, after)
        state["source_after"] = file_record(after_path)
        state["source_unchanged"] = before == after
        state["shm_after"] = shm_snapshot()
        state["shm_new_after"] = sorted(
            set(state["shm_after"]) - set(state["shm_before"])
        )
        state["shm_missing_after"] = sorted(
            set(state["shm_before"]) - set(state["shm_after"])
        )
        state["shm_changed_after"] = {
            name: {
                "before": state["shm_before"][name],
                "after": state["shm_after"][name],
            }
            for name in state["shm_before"].keys() & state["shm_after"].keys()
            if state["shm_before"][name] != state["shm_after"][name]
        }
        state["shm_exactly_unchanged"] = state["shm_after"] == state["shm_before"]
        state["ended_utc"] = utc_now()
        state["error"] = failure
        state["status"] = (
            "PASS"
            if failure is None
            and len(state["steps"]) == len(steps)
            and all(step["status"] == "PASS" for step in state["steps"])
            and state["source_unchanged"]
            and state["shm_exactly_unchanged"]
            else "FAIL"
        )
        write_json(state_path, state)
    aggregate = aggregate_campaign(output)
    print(
        json.dumps(
            {
                "local_functional_acceptance": aggregate["local_functional_acceptance"],
                "aggregate": str(output / "aggregate.json"),
            }
        )
    )
    return 0 if aggregate["local_functional_acceptance"] == "PASSED" else 1


def validated_step(state: dict, name: str) -> dict:
    matches = [step for step in state["steps"] if step["name"] == name]
    require(len(matches) == 1, f"missing or duplicate campaign step: {name}")
    step = matches[0]
    require(step["status"] == "PASS", f"campaign step did not pass: {name}")
    require(step["returncode"] == 0, f"nonzero step return code: {name}")
    require(not step["timed_out"], f"step timed out: {name}")
    require(not step["live_processes_after"], f"live child remains after {name}")
    require(not step["orphan_cleanup_attempted"], f"orphan cleanup was needed: {name}")
    log = Path(step["log"])
    require(sha256(log) == step["log_sha256"], f"step log hash changed: {name}")
    return step


def junit_evidence(
    path: Path,
    *,
    expected_tests: int | None = None,
    expected_skips: int = 0,
    required_classes: tuple[str, ...] = (),
    required_tests: tuple[str, ...] = (),
    expected_class_counts: dict[str, int] | None = None,
    expected_xfails: tuple[tuple[str, str], ...] = (),
) -> dict:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    require(suites, f"no JUnit testsuite: {path}")
    tests = sum(int(suite.attrib["tests"]) for suite in suites)
    failures = sum(int(suite.attrib["failures"]) for suite in suites)
    errors = sum(int(suite.attrib["errors"]) for suite in suites)
    skipped = sum(int(suite.attrib["skipped"]) for suite in suites)
    cases = list(root.iter("testcase"))
    require(failures == 0 and errors == 0, f"JUnit is not green: {path}")
    require(skipped == expected_skips, f"unexpected JUnit skip count: {path}")
    require(tests > 0 and cases, f"empty JUnit evidence: {path}")
    if expected_tests is not None:
        require(tests == expected_tests, f"unexpected JUnit test count: {path}")
    classnames = {case.attrib.get("classname", "") for case in cases}
    for required in required_classes:
        require(
            any(classname.startswith(required) for classname in classnames),
            f"JUnit scope lacks {required}: {path}",
        )
    test_names = {case.attrib.get("name", "") for case in cases}
    for required in required_tests:
        require(required in test_names, f"JUnit scope lacks {required}: {path}")
    class_counts = {
        classname: sum(case.attrib.get("classname") == classname for case in cases)
        for classname in classnames
    }
    if expected_class_counts is not None:
        require(
            class_counts == expected_class_counts,
            f"unexpected JUnit class counts: {path}",
        )
    xfails = sorted(
        (case.attrib.get("classname", ""), case.attrib.get("name", ""))
        for case in cases
        if any(
            skipped_element.attrib.get("type") == "pytest.xfail"
            for skipped_element in case.findall("skipped")
        )
    )
    require(xfails == sorted(expected_xfails), f"unexpected JUnit xfail scope: {path}")
    return {
        **file_record(path),
        "tests": tests,
        "testcases": len(cases),
        "subtests": tests - len(cases),
        "failures": failures,
        "errors": errors,
        "skipped_or_xfailed": skipped,
        "class_counts": class_counts,
        "xfails": xfails,
    }


def validate_service_driver(report: dict) -> None:
    require(
        report["driver_sha256"] == sha256(ROOT / "scripts/run_stage4_service.py"),
        "service driver hash differs from current source",
    )
    expected = {
        key: sha256(REPOSITORY / relative)
        for key, relative in IMPLEMENTATION_SOURCES.items()
    }
    require(report["implementation_sha256"] == expected, "service implementation drift")


def warning_counts(path: Path) -> dict[str, int]:
    import re

    content = path.read_bytes()
    counts = {"semaphore": 0, "shared_memory": 0}
    for match in re.finditer(
        rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects",
        content,
    ):
        counts[match.group(2).decode()] += int(match.group(1))
    return counts


def validate_service(path: Path) -> dict:
    report = load_json(path)
    validate_service_driver(report)
    require(report["status"] == "PASS", "seven-service matrix is not PASS")
    require(report["validation_scope"] == "all", "service scope is not all")
    require(
        report["matrix_scope"] == "non-destructive-functional", "service matrix scope"
    )
    require(report["complete_non_destructive_matrix"] is True, "incomplete services")
    require(
        report["destructive_enginecore_included"] is False,
        "service matrix unexpectedly includes destructive kill",
    )
    require(report["resource_cleanup_gate_open"] is False, "service cleanup gate open")
    require(report["model_execution_mocked"] is False, "service model was mocked")
    require(report["sampler_mocked"] is False, "service sampler was mocked")
    require(report["model_quality_evidence"] is False, "unexpected model-quality claim")
    require(report["production_rollout_approval"] is False, "service rollout claim")
    deployment = (ROOT / "artifacts/t03/e2e/P6/service").resolve()
    require(Path(report["deployment"]).resolve() == deployment, "service is not P6")
    require(
        report["model_sha256"] == sha256(deployment / "model/model.safetensors"),
        "service model hash mismatch",
    )
    require(
        report["mixed_artifact_sha256"]
        == sha256(deployment / "tokenizer/mixed_tokenizer.json"),
        "service mixed artifact hash mismatch",
    )
    require(
        report["native_oracle_bridge_sha256"] == sha256(TINY_BRIDGE),
        "native oracle bridge hash mismatch",
    )
    grammar_directory = path.parent / "grammars"
    for case, backend in (
        ("mgram_regex", "xgrammar"),
        ("lgram_number", "guidance"),
        ("lgram_structural", "guidance"),
    ):
        built = report["builds"][case]
        require(built["backend"] == backend, f"service backend mismatch: {case}")
        built_path = Path(built["path"]).resolve(strict=True)
        require(built_path.parent == grammar_directory, f"foreign grammar: {case}")
        require(built_path.name == built["handle"] + ".json", f"handle path: {case}")
    require(len(report["services"]) == 7, "expected seven service records")
    logs = []
    for service in report["services"]:
        require(service["engine_core_dead"] is False, "unexpected EngineCore death")
        require(service["resource_cleanup_clean"] is True, "service resource leak")
        require(
            service["resource_tracker_leaked_objects"]
            == {"semaphore": 0, "shared_memory": 0},
            "service reported leaked objects",
        )
        require(not service["privacy_probe_hits"], "service privacy probe hit")
        log = Path(service["log"])
        require(log.parent == path.parent / "logs", "service log escaped its output")
        require(
            warning_counts(log) == {"semaphore": 0, "shared_memory": 0}, "leak warning"
        )
        logs.append(file_record(log))
    require(
        {Path(service["log"]).stem for service in report["services"]}
        == {
            "mgram",
            "lgram",
            "explicit-guidance",
            "explicit-xgrammar",
            "fault",
            "restart-0",
            "restart-1",
        },
        "seven-service identities are incomplete",
    )
    cases = {generation["case"] for generation in report["generations"]}
    require(
        {"mgram_regex", "lgram_number", "lgram_structural"} <= cases,
        "service generation scope incomplete",
    )
    failures = {failure["case"]: failure for failure in report["request_failures"]}
    for name in ("real_http_post_consume_false", "real_http_post_consume_exception"):
        require(name in failures, f"missing real fault request: {name}")
        require(failures[name]["status"] == 500, f"fault was not rejected: {name}")
    events = report["fault_events"]
    require(
        [event["mode"] for event in events] == ["false", "exception"], "fault scope"
    )
    require(
        all(
            event["accepted"] is True
            and event["grammar_type"] == "NativeProcessGrammar"
            for event in events
        ),
        "fault injection did not exercise isolated proxies",
    )
    require(report["negative_replays"], "negative replay evidence is empty")
    require(
        all(
            replay["error_or_stopped"] is True and replay["accepting"] is False
            for replay in report["negative_replays"]
        ),
        "negative replay unexpectedly accepted invalid tokens",
    )
    lifecycle = report["lifecycle"]
    require(len(lifecycle) == 2, "restart lifecycle incomplete")
    require(
        lifecycle[0]["parent_pid"] != lifecycle[1]["parent_pid"],
        "restart did not occur",
    )
    require(
        all(
            item["all_stopped_or_zombie"] and item["prepared_digest_unchanged"]
            for item in lifecycle
        ),
        "restart cleanup or prepared digest failure",
    )
    return {**file_record(path), "service_logs": logs, "services": 7}


def validate_enginecore(path: Path) -> dict:
    report = load_json(path)
    validate_service_driver(report)
    require(report["status"] == "PASS_SUBSET", "EngineCore subset did not pass")
    require(
        report["resource_cleanup_gate_open"] is False, "EngineCore cleanup gate open"
    )
    require(len(report["services"]) == 2, "EngineCore recovery service missing")
    for service in report["services"]:
        require(service["resource_cleanup_clean"] is True, "EngineCore resource leak")
        require(service["engine_core_dead"] is False, "unexpected EngineCore marker")
        require(not service["privacy_probe_hits"], "EngineCore privacy probe hit")
        require(
            service["resource_tracker_leaked_objects"]
            == {"semaphore": 0, "shared_memory": 0},
            "EngineCore reported leaked objects",
        )
        log = Path(service["log"])
        require(log.parent == path.parent / "logs", "EngineCore log escaped its output")
        require(
            warning_counts(log) == {"semaphore": 0, "shared_memory": 0},
            "leak warning",
        )
    failure = report["enginecore_failure"]
    for field in (
        "owned_engine_core_only_sigkill",
        "old_tree_stopped_or_zombie",
        "leased_shm_cleanup_clean",
        "recovery_leased_shm_cleanup_clean",
        "recovery_generation_accepting",
    ):
        require(failure[field] is True, f"EngineCore gate failed: {field}")
    require(failure["leased_shm_after_reap"] == [], "leased shared memory remains")
    require(
        failure["parent_pid"] != failure["recovery_parent_pid"], "no EngineCore restart"
    )
    require(
        failure["old_service_failure"]["status"] == 500,
        "missing expected kill HTTP 500",
    )
    require(
        failure["engine_dead_error_diagnostic"] is True, "missing EngineDead diagnostic"
    )
    require(
        [service["engine_dead_error_diagnostic"] for service in report["services"]]
        == [True, False],
        "EngineCore kill/recovery diagnostics differ from expectation",
    )
    return {**file_record(path), "leased_shm_cleanup_clean": True}


def validate_resource(path: Path) -> dict:
    report = load_json(path)
    require(
        report["driver_sha256"]
        == sha256(ROOT / "scripts/run_stage4_resource_matrix.py"),
        "resource driver hash differs from current source",
    )
    require(
        report["status"] == "PASS_SUBSET_WITH_OPEN_GATES",
        "resource subset did not retain its limited scope",
    )
    require(report["resource_cleanup_gate_open"] is False, "resource cleanup gate open")
    http = report["http"]
    require(http["above_cap_rejection"]["status"] == 400, "missing cap rejection")
    require(http["aggregate_work_rejection"]["status"] == 400, "missing work cap")
    require(
        http["client_disconnect"]["closed_early"] is True, "disconnect not exercised"
    )
    require(
        http["healthy_after_disconnect"]["generated_tokens"] == 4, "no healthy recovery"
    )
    require(
        report["service"]["resource_cleanup_clean"] is True, "resource service leak"
    )
    require(
        report["service"]["tree_stopped_or_zombie"] is True, "resource tree remains"
    )
    require(not report["service"]["privacy_probe_hits"], "resource privacy probe hit")
    require(report["service"]["surviving_pids"] == [], "resource surviving process")
    log = Path(report["service"]["log"])
    require(log.parent == path.parent / "logs", "resource log escaped its output")
    require(
        warning_counts(log) == {"semaphore": 0, "shared_memory": 0},
        "resource leak warning",
    )
    return {**file_record(path), "legacy_open_gates": report["open_gates"]}


def validate_release_manifest(release: Path) -> dict:
    manifest_path = release / "manifest.json"
    manifest = load_json(manifest_path)
    actual = {}
    for path in sorted(release.rglob("*")):
        require(not path.is_symlink(), f"distribution symlink: {path}")
        if not path.is_file() or path == manifest_path:
            continue
        relative = path.relative_to(release).as_posix()
        actual[relative] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    expected = {entry["path"]: entry for entry in manifest["files"]}
    for entry in expected.values():
        entry.pop("path", None)
    require(actual == expected, "distribution manifest content mismatch")
    return {
        "manifest": file_record(manifest_path),
        "selected_sha256": canonical_hash(manifest["selected"]),
        "files_sha256": {name: entry["sha256"] for name, entry in actual.items()},
    }


def validate_unsigned(path: Path, service_path: Path) -> dict:
    report = load_json(path)
    require(report["status"] == "PASS", "unsigned distribution failed")
    require(
        report["driver_sha256"]
        == sha256(ROOT / "scripts/verify_stage4_distribution.py"),
        "unsigned driver hash differs from current source",
    )
    require(
        Path(report["functional_source"]).resolve() == service_path.resolve(),
        "unsigned source drift",
    )
    require(
        report["functional_source_sha256"] == sha256(service_path),
        "unsigned source hash",
    )
    release = Path(report["release"]).resolve(strict=True)
    require(release == path.parent / "release", "unsigned release escaped its output")
    release_evidence = validate_release_manifest(release)
    manifest = load_json(release / "manifest.json")
    service = load_json(service_path)
    require(
        manifest["selected"] == report["selected"],
        "unsigned manifest selected mapping differs from results",
    )
    source_tokenizer = Path(service["deployment"]) / "tokenizer"
    release_tokenizer = release / "tokenizer"
    source_files = {
        item.relative_to(source_tokenizer).as_posix(): item
        for item in source_tokenizer.rglob("*")
        if item.is_file()
    }
    release_files = {
        item.relative_to(release_tokenizer).as_posix(): item
        for item in release_tokenizer.rglob("*")
        if item.is_file()
    }
    require(
        source_files.keys() == release_files.keys(), "release tokenizer scope drift"
    )
    require(
        all(
            sha256(source_files[name]) == sha256(release_files[name])
            for name in source_files
        ),
        "release tokenizer bytes differ from the tested P6 deployment",
    )
    require(
        set(report["selected"]) == {"mgram_regex", "lgram_number", "lgram_structural"},
        "unsigned selected scope",
    )
    for case, selected in report["selected"].items():
        built = service["builds"][case]
        prepared = service_path.parent / "grammars" / (built["handle"] + ".json")
        release_prepared = release / "grammars" / prepared.name
        require(selected["backend"] == built["backend"], f"selected backend: {case}")
        require(selected["handle"] == built["handle"], f"selected handle: {case}")
        require(
            selected["prepared_sha256"] == sha256(prepared), f"selected bytes: {case}"
        )
        require(
            selected["prepared_sha256"] == sha256(release_prepared),
            f"release grammar bytes differ from service: {case}",
        )
        require(
            selected["prepared_bytes"] == prepared.stat().st_size,
            f"selected size: {case}",
        )
        if case.startswith("lgram_"):
            require(
                selected["handle"] == "lgram_" + selected["prepared_sha256"],
                f"lgram handle/digest mismatch: {case}",
            )
    require(
        report["source_resource_cleanup_gate_open"] is False,
        "unsigned source not clean",
    )
    require(
        report["authenticated_channel_established_by_test"] is False,
        "unsigned auth claim",
    )
    require(report["production_rollout_approval"] is False, "unsigned rollout claim")
    require(not report["privacy_probe_hits"], "unsigned privacy probe hit")
    require(len(report["acceptance"]) == 3, "unsigned acceptance scope")
    require(
        all(item["accepting"] for item in report["acceptance"]), "unsigned rejection"
    )
    require(
        set(report["tampered_manifest_rejected"]) == set(report["selected"]),
        "unsigned manifest tamper scope",
    )
    require(
        report["tampered_prepared_rejected"] is True, "prepared tamper was accepted"
    )
    return {**file_record(path), "release": release_evidence}


def signed_manifest_record(group_name: str, record: dict) -> dict:
    return record["release"] if group_name == "signed_releases" else record


def validate_signed(path: Path, service_path: Path, unsigned_path: Path) -> dict:
    report = load_json(path)
    require(report["status"] == "PASS", "signed distribution failed")
    require(
        report["scope"] == "authenticated-distribution-channel-only", "signed scope"
    )
    require(report["overall_stage4_pass"] is False, "signed Stage-4 promotion claim")
    require(
        report["authenticated_channel_established_by_test"] is True, "no signed channel"
    )
    require(
        report["production_activation"] is False, "signed production activation claim"
    )
    require(report["production_rollout_approval"] is False, "signed rollout claim")
    require(report["http_servers_stopped"] is True, "signed HTTP server remains")
    require(report["ephemeral_private_keys_retained"] is False, "private key retained")
    bindings = report["source_bindings"]
    for key, source in (
        ("functional_results", service_path),
        ("unsigned_distribution_results", unsigned_path),
    ):
        require(
            Path(bindings[key]["path"]).resolve() == source.resolve(),
            f"signed {key} drift",
        )
        require(bindings[key]["sha256"] == sha256(source), f"signed {key} hash")
    for driver in bindings["drivers"].values():
        require(sha256(Path(driver["path"])) == driver["sha256"], "signed driver drift")
        if "declared_sha256" in driver:
            require(
                driver["declared_sha256"] == driver["sha256"], "signed declared hash"
            )
    functional_driver = bindings["drivers"]["functional_driver"]
    require(
        functional_driver["declared_sha256"]
        == functional_driver["sha256"]
        == load_json(service_path)["driver_sha256"],
        "signed functional driver does not match service evidence",
    )
    unsigned_binding = bindings["unsigned_release_manifest"]
    functional_source_sha256 = load_json(unsigned_path)["functional_source_sha256"]
    require(
        sha256(Path(unsigned_binding["path"])) == unsigned_binding["sha256"],
        "signed unsigned-manifest hash",
    )
    for group_name in ("signed_releases", "staged_releases"):
        for version in ("v1", "v2"):
            release_record = report[group_name][version]
            manifest_record = signed_manifest_record(group_name, release_record)
            release = Path(manifest_record["path"])
            release_evidence = validate_release_manifest(release)
            require(
                load_json(release / "manifest.json")["functional_source_sha256"]
                == functional_source_sha256,
                f"{group_name} functional source hash: {version}",
            )
            require(
                manifest_record["manifest_raw_sha256"]
                == release_evidence["manifest"]["sha256"],
                f"{group_name} raw manifest hash: {version}",
            )
            for field in ("selected_sha256", "files_sha256"):
                require(
                    manifest_record[field]
                    == release_evidence[field]
                    == unsigned_binding[field],
                    f"{group_name} {field}: {version}",
                )
            if group_name == "signed_releases":
                require(
                    sha256(Path(release_record["signing_results"]))
                    == release_record["signing_results_sha256"],
                    f"signing results hash: {version}",
                )
    require(
        [
            (item["case"], item["status"], item["version"])
            for item in report["positive_checks"]
        ]
        == [("fetch-v1", "PASS", 1), ("fetch-v2", "PASS", 2)],
        "signed positive fetch scope",
    )
    require(
        {item["case"] for item in report["negative_checks"]}
        == {"wrong-ca", "prepared-tamper", "nested-extra", "rollback-v1"},
        "signed negative scope",
    )
    require(
        all(
            item["status"] == "PASS"
            and item["output_removed"]
            and item["state_unchanged"]
            for item in report["negative_checks"]
        ),
        "signed negative check failed",
    )
    require(report["tls_requests"], "no TLS requests recorded")
    require(
        all(
            item["status"] == 200 and item["tls_protocol"] == "TLSv1.3"
            for item in report["tls_requests"]
        ),
        "signed TLS request failure",
    )
    state = Path(report["final_state"]["path"])
    require(report["final_state"]["version"] == 2, "signed final version is not v2")
    require(sha256(state) == report["final_state"]["sha256"], "signed state hash")
    require(
        report["privacy_scan"]["private_key_material_hits"] == [], "private key scan"
    )
    require(
        report["privacy_scan"]["native_forbidden_artifact_hits"] == [], "native privacy"
    )
    require(
        report["privacy_scan"]["signed_staged_external_and_results_bytes_included"]
        is True,
        "signed privacy scan did not cover all evidence bytes",
    )
    return {**file_record(path), "production_activation": False}


def aggregate_campaign(campaign: Path, output: Path | None = None) -> dict:
    campaign = campaign.resolve()
    state_path = campaign / "run-state.json"
    state = load_json(state_path)
    evidence = campaign / "evidence"
    service_path = evidence / "service-all/results.json"
    unsigned_path = evidence / "unsigned-distribution/results.json"
    gates = {}

    def gate(name, function):
        try:
            detail = function()
            gates[name] = {"passed": True, "evidence": detail}
        except Exception as error:  # noqa: BLE001 - every gate is reported independently
            gates[name] = {
                "passed": False,
                "error_type": type(error).__name__,
                "error": str(error),
            }

    gate("campaign", lambda: campaign_state_valid(state, campaign))
    gate("source_binding", lambda: validate_source_binding(state, campaign))
    gate("static_checks", lambda: validate_static(state, evidence))
    gate(
        "mixed_full",
        lambda: (
            validated_step(state, "mixed-full")
            and junit_evidence(
                evidence / "mixed-full.xml",
                expected_skips=0,
                required_classes=(
                    "tests.test_stage3_dual_backend",
                    "tests.test_stage4_native_process_domain",
                    "tests.test_distribution_auth",
                ),
            )
        ),
    )
    gate(
        "native_guidance_manager",
        lambda: (
            validated_step(state, "native-guidance-manager")
            and junit_evidence(
                evidence / "native-guidance-manager.xml",
                expected_tests=67,
                expected_skips=1,
                required_classes=("tests.v1.structured_output.test_backend_guidance",),
                expected_xfails=(
                    (
                        "tests.v1.structured_output.test_structured_output_manager",
                        "test_real_flow[active_first_token_terminates-guidance]",
                    ),
                ),
            )
        ),
    )
    gate(
        "vllm_focused",
        lambda: (
            validated_step(state, "vllm-focused")
            and junit_evidence(
                evidence / "vllm-focused.xml",
                expected_tests=33,
                required_classes=("tests.v1.structured_output.test_request",),
                expected_class_counts={
                    "tests.v1.engine.test_input_processor_request_id": 2,
                    "tests.v1.engine.test_shm_cleanup_lease": 5,
                    "tests.v1.structured_output.test_request": 7,
                    "tests.v1.structured_output.test_scheme3_bitmask_apply": 19,
                },
            )
        ),
    )
    gate("async_cancel", lambda: validate_async_cancel(state, evidence))
    gate(
        "native_process",
        lambda: (
            validated_step(state, "native-process")
            and junit_evidence(
                evidence / "native-process.xml",
                expected_tests=22,
                expected_skips=0,
                required_classes=("tests.test_stage4_native_process_domain",),
                required_tests=(
                    "test_xgrammar_and_llguidance_match_direct_native_traces",
                    "test_fatal_signals_kill_only_failed_generation_and_peer_survives",
                    "test_stopped_startup_is_killed_at_the_outer_deadline",
                    "test_stopped_worker_times_out_reaps_and_fill_is_stop_only",
                    "test_wrong_epoch_sequence_operation_status_and_eof_are_fatal",
                    "test_parent_death_kills_worker_without_python_finalizers",
                    "test_pending_plus_live_cap_admission_has_a_deadline",
                ),
            )
        ),
    )
    gate(
        "service_all",
        lambda: validated_step(state, "service-all") and validate_service(service_path),
    )
    gate(
        "enginecore",
        lambda: (
            validated_step(state, "enginecore")
            and validate_enginecore(evidence / "enginecore/results.json")
        ),
    )
    gate(
        "resource_matrix",
        lambda: (
            validated_step(state, "resource-matrix")
            and validate_resource(evidence / "resource-matrix/results.json")
        ),
    )
    gate(
        "unsigned_distribution",
        lambda: (
            validated_step(state, "unsigned-distribution")
            and validate_unsigned(unsigned_path, service_path)
        ),
    )
    gate(
        "signed_distribution",
        lambda: (
            validated_step(state, "signed-distribution")
            and validate_signed(
                evidence / "signed-distribution/results.json",
                service_path,
                unsigned_path,
            )
        ),
    )
    gate("runtime_cleanup", lambda: validate_runtime_cleanup(state, campaign))
    local_passed = all(item["passed"] for item in gates.values())
    report = {
        "task": "SCHEME3_LOCAL_FUNCTIONAL_AGGREGATE",
        "format": "scheme3-local-aggregate-v1",
        "created_utc": utc_now(),
        "scope": "local-functional-only",
        "local_functional_acceptance": "PASSED" if local_passed else "NOT_PASSED",
        "local_functional_pass": local_passed,
        "stage4_acceptance": "NOT_PASSED",
        "overall_stage4_pass": False,
        "production_rollout_approval": False,
        "campaign": file_record(state_path),
        "source_before": state.get("source_before"),
        "source_after": state.get("source_after"),
        "gates": gates,
        "open_stage4_gates": {
            "current_performance_evidence_open": True,
            "current_memory_stability_evidence_open": True,
            "pretrained_instruction_following_structtag_quality_open": True,
            "formal_final_independent_review_open": True,
            "distributed_edge_cloud_validation_open": True,
            "production_activation_open": True,
        },
        "notes": [
            "LOCAL_FUNCTIONAL_PASSED is not full Stage-4 or production approval.",
            "EngineCore SIGKILL and resource controls remain explicitly scoped subsets.",
            "Signed distribution is immutable staging evidence, not hot activation.",
            "AVX2, tensor arena, NPU capacity and model quality are not promoted by this campaign.",
        ],
    }
    destination = output or campaign / "aggregate.json"
    require(not destination.exists(), f"aggregate output already exists: {destination}")
    write_json(destination, report)
    return report


def campaign_state_valid(state: dict, campaign: Path) -> dict:
    require(state["format"] == "scheme3-local-campaign-v1", "unknown campaign format")
    require(
        Path(state["campaign"]).resolve() == campaign,
        "run-state belongs to a different campaign",
    )
    require(state["status"] == "PASS", "campaign run-state is not PASS")
    names = [step["name"] for step in state["steps"]]
    require(set(names) == set(EXPECTED_STEPS), "functional campaign steps incomplete")
    for step in state["steps"]:
        expected_log = campaign / "logs" / f"{step['name']}.log"
        require(
            Path(step["log"]).resolve() == expected_log,
            f"step log escapes campaign: {step['name']}",
        )
    require(state["source_unchanged"] is True, "source changed during campaign")
    require(
        state["shm_exactly_unchanged"] is True,
        "shared memory name/size snapshot changed during campaign",
    )
    return file_record(campaign / "run-state.json")


def validate_source_binding(state: dict, campaign: Path | None = None) -> dict:
    before_path = Path(state["source_before"]["path"])
    if not before_path.is_absolute():
        before_path = REPOSITORY / before_path
    after_path = Path(state["source_after"]["path"])
    if not after_path.is_absolute():
        after_path = REPOSITORY / after_path
    if campaign is not None:
        require(before_path == campaign / "source-before.json", "foreign source-before")
        require(after_path == campaign / "source-after.json", "foreign source-after")
    before = load_json(before_path)
    after = load_json(after_path)
    require(before == after, "before/after source manifests differ")
    require(
        state["source_before"]["sha256"] == sha256(before_path), "before source hash"
    )
    require(state["source_after"]["sha256"] == sha256(after_path), "after source hash")
    current = source_manifest()
    require(current == before, "current source differs from campaign source")
    return {
        "manifest_sha256": before["sha256"],
        "current_source_matches": True,
        "before": file_record(before_path),
        "after": file_record(after_path),
    }


def validate_static(state: dict, evidence: Path) -> dict:
    validated_step(state, "static-checks")
    path = evidence / "static-checks.json"
    report = load_json(path)
    require(report["status"] == "PASS", "static checks failed")
    require(report["driver_sha256"] == sha256(SCRIPT), "static driver drift")
    require(report["commands"], "no static commands executed")
    require(
        all(item["returncode"] == 0 for item in report["commands"]), "static failure"
    )
    return file_record(path)


def validate_async_cancel(state: dict, evidence: Path) -> dict:
    validated_step(state, "async-cancel")
    path = evidence / "async-cancel.json"
    report = load_json(path)
    require(report["status"] == "PASS", "async cancellation failed")
    require(report["driver_sha256"] == sha256(SCRIPT), "async driver drift")
    require(tuple(report["cases"]) == ASYNC_CASES, "async cancellation scope")
    return file_record(path)


def validate_runtime_cleanup(state: dict, campaign: Path) -> dict:
    logs = []
    for directory in (
        campaign / "evidence/service-all/logs",
        campaign / "evidence/enginecore/logs",
        campaign / "evidence/resource-matrix/logs",
    ):
        for path in sorted(directory.glob("*.log")):
            content = path.read_bytes()
            require(
                not any(probe in content for probe in PRIVACY_PROBES),
                f"privacy probe in {path}",
            )
            require(
                warning_counts(path) == {"semaphore": 0, "shared_memory": 0},
                f"leak in {path}",
            )
            logs.append(file_record(path))
    require(logs, "no runtime logs checked")
    for step in state["steps"]:
        require(not step["live_processes_after"], f"live process after {step['name']}")
        require(not step["orphan_cleanup_attempted"], f"orphans after {step['name']}")
    require(
        state["shm_exactly_unchanged"] is True,
        "shared memory name/size snapshot changed after campaign",
    )
    return {
        "logs": logs,
        "new_shared_memory": [],
        "missing_shared_memory": state["shm_missing_after"],
        "changed_shared_memory": state["shm_changed_after"],
        "live_processes": [],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    run_parser = subcommands.add_parser("run", help="run a fresh functional campaign")
    run_parser.add_argument("--output", type=Path, required=True)
    run_parser.add_argument(
        "--steps",
        help="optional comma-separated subset for diagnosis; aggregate remains NOT_PASSED",
    )
    aggregate_parser = subcommands.add_parser(
        "aggregate", help="independently revalidate an existing campaign"
    )
    aggregate_parser.add_argument("--campaign", type=Path, required=True)
    aggregate_parser.add_argument("--output", type=Path)
    static_parser = subcommands.add_parser("static-checks")
    static_parser.add_argument("--output", type=Path, required=True)
    async_parser = subcommands.add_parser("async-cancel")
    async_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        selected = args.steps.split(",") if args.steps else None
        return run_campaign(args.output.resolve(), selected)
    if args.command == "aggregate":
        report = aggregate_campaign(args.campaign, args.output)
        print(
            json.dumps(
                {
                    "local_functional_acceptance": report[
                        "local_functional_acceptance"
                    ],
                    "stage4_acceptance": report["stage4_acceptance"],
                }
            )
        )
        return 0 if report["local_functional_acceptance"] == "PASSED" else 1
    if args.command == "static-checks":
        return static_checks(args.output.resolve())
    if args.command == "async-cancel":
        return async_cancel_checks(args.output.resolve())
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
