#!/usr/bin/env python3
"""Run final DeepSeek HTTP shared regressions and freeze exact source hashes."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RUNS = ROOT / "verification/evidence/deepseek-http-v1"
PYTHON = ROOT / ".venv-t03/bin/python"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from mixed_tokenizer.codec import canonical_json
from run_p4_deepseek_http import http_source_hashes, sha256


def run_entry(name: str, argv: list[str], cwd: Path, log: Path, extra_env=None) -> dict:
    environment = dict(os.environ)
    environment.update({
        "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
    })
    if extra_env:
        environment.update(extra_env)
    with log.open("wb") as stream:
        stream.write(("COMMAND " + " ".join(argv) + "\nCWD " + str(cwd) + "\n").encode())
        stream.flush()
        completed = subprocess.run(argv, cwd=cwd, env=environment, stdout=stream, stderr=subprocess.STDOUT)
    content = log.read_text(errors="replace")
    match = re.search(r"Ran (\d+) tests?", content)
    summary = next((line for line in reversed(content.splitlines()) if "====" in line and re.search(r"(passed|skipped|failed|error)", line)), None)
    return {
        "name": name, "command": argv, "cwd": str(cwd), "exit_code": completed.returncode,
        "log_path": str(log), "log_sha256": sha256(log),
        "unittest_count": int(match.group(1)) if match else None,
        "pytest_summary": summary,
    }


def block_policy_smoke(log: Path) -> dict:
    # Use the existing vLLM test config helper so unrelated platform policies
    # keep their normal production setup; vary only block-policy inputs.
    sys.path.insert(0, str(WORKSPACE / "vllm"))
    from vllm.config import CacheConfig
    from tests.platforms.test_cpu import _cpu_config
    from vllm.platforms.cpu import CpuPlatform

    cases = []
    specifications = [
        ("generic_default", "qwen3_5", False, None, 128),
        ("generic_explicit", "qwen3_5", False, 64, 64),
        ("deepseek_v4", "deepseek_v4", True, None, 256),
        ("deepseek_v41", "deepseek_v41", True, None, 128),
    ]
    for name, model_type, use_mla, requested, expected in specifications:
        cache = CacheConfig() if requested is None else CacheConfig(block_size=requested)
        config = _cpu_config(cache, model_type=model_type, resolved_dtype="float32")
        config.model_config.max_model_len = 64
        config.model_config.use_mla = use_mla
        CpuPlatform.check_and_update_config(config)
        actual = cache.block_size
        assert actual == expected, (name, actual, expected)
        cases.append({"name": name, "model_type": model_type, "use_mla": use_mla, "requested": requested, "actual": actual, "expected": expected})
    # Generic reference CPU MLA retains its block-size-16 kernel requirement.
    cache = CacheConfig()
    config = _cpu_config(cache, model_type="deepseek_v3", resolved_dtype="float32")
    config.model_config.max_model_len = 64
    config.model_config.use_mla = True
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    config.attention_config.backend = AttentionBackendEnum.CPU_MLA
    CpuPlatform.check_and_update_config(config)
    assert cache.block_size == 16, cache.block_size
    cases.append({"name": "generic_reference_cpu_mla", "model_type": "deepseek_v3", "use_mla": True, "requested": None, "actual": cache.block_size, "expected": 16})
    log.write_bytes(canonical_json({"status": "PASS", "cases": cases}))
    return {"name": "cpu_block_policy_smoke", "exit_code": 0, "log_path": str(log), "log_sha256": sha256(log), "cases": cases}


def audit_v5() -> dict:
    report_path = ROOT / "verification/reports/nine-model-p4/deepseek-fixture-v5.json"
    report = json.loads(report_path.read_text())
    binding = report["source_binding"]["before_validation"]
    results = {}
    for relative, expected in binding["files"].items():
        path = WORKSPACE / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        results[relative] = {"expected": expected["sha256"], "actual": actual, "match": actual == expected["sha256"]}
    assert len(results) == binding["file_count"] == 25
    assert all(item["match"] for item in results.values())
    model_path = ROOT / "artifacts/p4-tiny/deepseek41/model.safetensors"
    model_hash = sha256(model_path)
    assert model_hash == report["artifact_files"]["model_safetensors_sha256"]
    return {
        "status": "PASS", "authoritative_v5": str(report_path),
        "authoritative_v5_sha256": sha256(report_path),
        "v5_source_file_count": len(results), "all_v5_source_hashes_match": True,
        "native_model_sha256": model_hash, "sources": results,
    }


def main() -> int:
    RUNS.mkdir(parents=True, exist_ok=True)
    entries = []
    entries.append(run_entry(
        "generic_cpu_platform_and_worker",
        [str(PYTHON), "-m", "pytest", "--noconftest", "-q", "tests/platforms/test_cpu.py", "tests/v1/worker/test_kv_block_zeroer.py", "tests/v1/worker/test_dsv4_packed_zeroer_geometry.py"],
        WORKSPACE / "vllm", RUNS / "final-generic-cpu.log",
    ))
    try:
        entries.append(block_policy_smoke(RUNS / "final-generic-block-policy.log"))
    except Exception as error:
        (RUNS / "final-generic-block-policy.log").write_text(repr(error) + "\n")
        entries.append({"name": "cpu_block_policy_smoke", "exit_code": 1, "error": repr(error), "log_path": str(RUNS / "final-generic-block-policy.log"), "log_sha256": sha256(RUNS / "final-generic-block-policy.log")})
    entries.append(run_entry(
        "shared_qwen_kimi_minimax_deepseek",
        [str(PYTHON), "-m", "unittest", "-v", "tests.test_p4_qwen_fixtures", "tests.test_p4_kimi_fixtures", "tests.test_p4_minimax_fixture", "tests.test_p4_deepseek_fixture"],
        ROOT, RUNS / "final-shared-regressions.log",
    ))
    legacy_environment = {
        "PYTHONPATH": os.pathsep.join((str(ROOT / "tests"), str(ROOT / "scripts"))),
        "MIXED_TOKENIZER_SOURCE_DIR": str(ROOT / "artifacts/t03/source-qwen38-27b"),
    }
    entries.append(run_entry(
        "legacy_build_runtime", [str(PYTHON), "-m", "unittest", "-v", "tests.test_task03_build_runtime"],
        ROOT, RUNS / "final-build-runtime.log", legacy_environment,
    ))
    entries.append(run_entry(
        "frontend_vllm_adapter", [str(PYTHON), "-m", "unittest", "-v", "tests.test_vllm_adapter"],
        ROOT, RUNS / "final-frontend-vllm-adapter.log", legacy_environment,
    ))
    entries.append(run_entry(
        "processor_regressions", [str(PYTHON), "-m", "unittest", "-v", "tests.test_p4_processors"],
        ROOT, RUNS / "final-processor-regressions.log", {"PYTHONPATH": str(ROOT / "scripts")},
    ))
    entries.append(run_entry(
        "optimized_contract", [str(PYTHON), "-O", "tests/test_p4_deepseek_optimized.py", "-v"],
        ROOT, RUNS / "final-optimized-contract.log",
    ))
    native_v5 = audit_v5()
    (RUNS / "final-v5-source-audit.json").write_bytes(canonical_json(native_v5))
    sources = http_source_hashes()
    freeze = {
        "schema": "deepseek-http-source-freeze-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources_sha256": sources,
    }
    freeze_path = RUNS / "source-freeze.json"
    freeze_path.write_bytes(canonical_json(freeze))
    validation = {
        "schema": "deepseek-http-final-validation-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_freeze_path": str(freeze_path), "source_freeze_sha256": sha256(freeze_path),
        "source_hashes_match_at_validation": sources == http_source_hashes(),
        "entries": entries, "native_v5_audit": native_v5,
        "overall_status": "PASS" if all(entry["exit_code"] == 0 for entry in entries) else "FAIL",
        "network_downloads": 0,
    }
    validation_path = RUNS / "final-validation.json"
    install_log = RUNS / "offline-pytest-install.log"
    validation["offline_pytest_install"] = (
        {"path": str(install_log), "sha256": sha256(install_log), "network_disabled": True}
        if install_log.exists() else None
    )
    validation_path.write_bytes(canonical_json(validation))
    print(json.dumps({"status": validation["overall_status"], "entries": [{"name": entry["name"], "exit_code": entry["exit_code"]} for entry in entries], "source_freeze_sha256": validation["source_freeze_sha256"]}))
    return 0 if validation["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
