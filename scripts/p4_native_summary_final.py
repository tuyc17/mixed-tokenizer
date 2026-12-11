#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "verification/reports/nine-model-p4"


def load(name, expected):
    path = REPORTS / name
    raw = path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: {actual} != {expected}")
    return {"path": str(path), "sha256": actual}, json.loads(raw)


def passed(value):
    return value in {"PASS", "PASS_WITH_RESIDUAL_LIMITS"}


evidence = {}
documents = {}
for name, expected in {
    "qwen-fixtures-v1.json": "4d37f1e0432c0b2f6a497aba64a074e9edb15edc1c06896d0541b52bbb857f2a",
    "minimax-fixture-v4.json": "f33ddec32417e4683542b33650359d92d7e4890edefac48631d8865b88d19e78",
    "minimax-fixture-v4-dependency-errata.json": "f6130b63394c8c87cf93f1d8922a0aeced153df3faf14aa0cfbf801732b3a797",
    "kimi-fixtures-v7.json": "e73aef34a10ccd90e74d9f9a794cf21e7529c7474ccb7190420e202c5de2ea30",
    "kimi-native-code-review-v2.json": "8b1388e6769692bf11bbedb1a8df9d0a9172db19763aedb176660ea2e8a287f7",
    "deepseek-fixture-v5.json": "5a9e8078fb688514ddcd4d1db33c3e2af5d37a8dd59b482ee3d40d45ccbd236f",
    "deepseek-native-code-review-v1.json": "b60b27b84df243ae4ba8cd0726f2cc739fcf74f5210a923e04db23e1462014f2",
    "evidence-exclusions-v2.json": "598cce0936ddda533ad34e328eb142fc3f2307482e8207838f2c4ce5e594638a",
    "native-summary-v2.json": "c83ef48bae38501a8fd6672095b95239ffaf388357cd156b158438bc925a6c83",
}.items():
    evidence[name], documents[name] = load(name, expected)

checks = {
    "qwen_native_fixture_pass": documents["qwen-fixtures-v1.json"].get("status") == "PASS",
    "minimax_native_fixture_pass": passed(documents["minimax-fixture-v4.json"].get("status")),
    "minimax_dependency_errata_pass": passed(documents["minimax-fixture-v4-dependency-errata.json"].get("status")),
    "minimax_errata_additive": documents["minimax-fixture-v4-dependency-errata.json"].get("additive_only") is True,
    "kimi_native_v7_pass": documents["kimi-fixtures-v7.json"].get("status") == "PASS",
    "kimi_independent_review_pass": documents["kimi-native-code-review-v2.json"].get("overall") == "PASS",
    "deepseek_native_v5_pass": documents["deepseek-fixture-v5.json"].get("overall_status") == "PASS",
    "deepseek_independent_review_pass": documents["deepseek-native-code-review-v1.json"].get("overall_status") == "PASS",
    "deepseek_no_blocking_findings": documents["deepseek-native-code-review-v1.json"].get("blocking_findings") == [],
    "prior_changes_required_summary_retained": documents["native-summary-v2.json"].get("status") == "CHANGES_REQUIRED",
}
if not all(checks.values()):
    raise ValueError(f"native acceptance gates failed: {checks}")

qwen = {
    "native_status": "PASS",
    "report": evidence["qwen-fixtures-v1.json"]["path"],
    "report_sha256": evidence["qwen-fixtures-v1.json"]["sha256"],
    "modalities": ["image", "video"],
    "current_shared_regression": "Kimi v7 binds Qwen 7/7 and MiniMax 17/17 current-source regressions",
}
kimi_common = {
    "native_status": "PASS",
    "report": evidence["kimi-fixtures-v7.json"]["path"],
    "report_sha256": evidence["kimi-fixtures-v7.json"]["sha256"],
    "independent_review": evidence["kimi-native-code-review-v2.json"]["path"],
    "independent_review_sha256": evidence["kimi-native-code-review-v2.json"]["sha256"],
}
summary = {
    "schema": "scheme3-nine-model-p4-native-summary-v3",
    "status": "PASS_WITH_DECLARED_LIMITATIONS",
    "native_subphase_complete": True,
    "native_profiles_pass": 6,
    "native_profiles_total": 6,
    "http_cells_accepted": 0,
    "overall_p4_complete": False,
    "assertions": checks,
    "profiles": {
        "qwen36": qwen,
        "qwen38": qwen,
        "minimax3": {
            "native_status": "PASS_WITH_RESIDUAL_LIMITS",
            "report": evidence["minimax-fixture-v4.json"]["path"],
            "report_sha256": evidence["minimax-fixture-v4.json"]["sha256"],
            "dependency_errata": evidence["minimax-fixture-v4-dependency-errata.json"]["path"],
            "dependency_errata_sha256": evidence["minimax-fixture-v4-dependency-errata.json"]["sha256"],
            "kimi_dependency": evidence["kimi-fixtures-v7.json"]["path"],
            "kimi_dependency_sha256": evidence["kimi-fixtures-v7.json"]["sha256"],
            "modalities": ["image", "video"],
        },
        "kimi26": kimi_common | {"modalities": ["image", "predecoded_video_chunks"], "encoded_video_decode": "NOT_RUN"},
        "kimi3": kimi_common | {"modalities": ["image"], "native_execution_scope": "FP32 same-request prefill plus two real decode tokens; monolithic/cached split numerical parity and cache references"},
        "deepseek41": {
            "native_status": "PASS",
            "report": evidence["deepseek-fixture-v5.json"]["path"],
            "report_sha256": evidence["deepseek-fixture-v5.json"]["sha256"],
            "independent_review": evidence["deepseek-native-code-review-v1.json"]["path"],
            "independent_review_sha256": evidence["deepseek-native-code-review-v1.json"]["sha256"],
            "modalities": ["image"],
            "native_execution_scope": "FP32 single sequence contiguous positions TP=PP=DP=1; mandatory image-span and 23+1 continuation; explicit parallel/input rejection",
        },
    },
    "reviews": {
        "kimi": evidence["kimi-native-code-review-v2.json"],
        "deepseek": evidence["deepseek-native-code-review-v1.json"],
    },
    "evidence_exclusions": evidence["evidence-exclusions-v2.json"],
    "supersedes": evidence["native-summary-v2.json"] | {"reason": "DeepSeek DS-001..003 closed and reviewed; Kimi v7 provenance findings closed and reviewed; MiniMax dependency errata binds the same reviewed Kimi v7."},
    "common_limitations": [
        "Architecture-preserving tiny random/unquantized FP32 CPU fixtures and functional adapters only.",
        "No full weights, model quality, production kernels/performance, quantization compatibility or arbitrary batching claim.",
        "Native fixture PASS is not real HTTP or final F9 cell evidence; P4 HTTP and unified 162-cell acceptance remain separate.",
        "Kimi K2.6 covers pre-decoded video chunks, not encoded-video decoding.",
        "DeepSeek mHC and non-image-Engram reference gaps remain disclosed in its reviewed scoped report.",
    ],
}
out = REPORTS / "native-summary-v3.json"
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps({"status": summary["status"], "output": str(out), "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "native_profiles_pass": 6}, indent=2))
