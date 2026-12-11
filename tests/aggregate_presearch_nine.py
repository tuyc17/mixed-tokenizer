"""Validate and aggregate the final nine-profile pre-research evidence."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mixed_tokenizer.profiles import PROFILES

BASE = ROOT / "artifacts/presearch-nine-v2"
EXPECTED_MODES = {"greedy": 3, "sample": 3, "sample-replay": 1}
REGRESSION = {
    "python": [
        {"file": "test_primitives.py", "passed": 20, "skipped": 0},
        {"file": "test_reference.py", "passed": 10, "skipped": 0},
        {"file": "test_tiny_model.py", "passed": 7, "skipped": 0},
        {"file": "test_tiny_model_profiles.py", "passed": 4, "skipped": 0},
        {"file": "test_task03_build_runtime.py", "passed": 7, "skipped": 0},
        {"file": "test_stage3_real_llguidance.py", "passed": 7, "skipped": 1},
        {"file": "test_stage3_dual_backend.py", "passed": 21, "skipped": 0},
    ],
    "rust_default_passed": 38,
    "rust_default_ignored": 6,
    "rust_explicit_glm_test_passed": 1,
    "notes": [
        "Rust ignored tests require unrelated P7-P10 artifacts, an explicit large catalog, release performance mode, or the separately executed GLM artifact path.",
        "The Python LLGuidance skip likewise requires SCHEME3_EXTRA_ARTIFACTS.",
    ],
}


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    models = []
    tokenizer_totals = {}
    forward_totals = {
        "runs": 0,
        "generation_steps": 0,
        "forward_calls": 0,
        "complete_mask_comparisons": 0,
        "seeded_replays": 0,
    }
    for name, profile in PROFILES.items():
        root = BASE / name
        forward = load(root / "forward-results.json")
        token = load(root / "tokenizer-differential.json")
        assert forward["status"] == token["status"] == "PASS"
        assert forward["source"]["revision"] == profile.revision
        assert forward["artifact_sha256"] == token["artifact_sha256"]
        assert token["counts"]["mismatches"] == 0 and not token["mismatches"]
        assert (
            forward["model"]["native_weights_sha256"]
            == forward["model"]["mixed_weights_sha256"]
        )
        assert forward["model"]["identical_weight_bytes"]
        runs = forward["runs"]
        modes = {}
        for run in runs:
            modes[run["mode"]] = modes.get(run["mode"], 0) + 1
            assert run["status"] == "PASS"
            assert run["prompt_ids_equal"] and run["restored_text_equal"]
            assert run["native_matcher_accepting"] and run["mixed_matcher_accepting"]
            assert not run["speculative_decoding"] and not run["token_fast_forward"]
            assert run["complete_prompt_forward_every_step"]
            steps = run["steps"]
            assert run["model_forward_calls"] == {
                "native": len(steps),
                "mixed": len(steps),
            }
            for step in steps:
                assert step["masks_equal"] and step["logits_equal"]
                assert step["native_mask_sha256"] == step["mixed_mask_sha256"]
                assert step["native_logits_sha256"] == step["mixed_logits_sha256"]
                assert step["complete_vocab_bits_compared"] == forward["vocab_size"]
                assert step["mask_words"] * 32 >= forward["vocab_size"]
                assert step["prepared_artifact"]
            if run["mode"] == "sample-replay":
                sample = next(
                    candidate
                    for candidate in runs
                    if candidate["case"] == run["case"]
                    and candidate["mode"] == "sample"
                )
                assert run["replay_token_ids_equal"] and run["replay_masks_equal"]
                assert run["token_ids"] == sample["token_ids"]
                assert run["sampling_seed"] == sample["sampling_seed"]
                forward_totals["seeded_replays"] += 1
        assert modes == EXPECTED_MODES
        assert forward["totals"]["runs"] == len(runs) == 7
        assert forward["totals"]["generation_steps"] == sum(
            len(run["steps"]) for run in runs
        )
        assert (
            forward["totals"]["forward_calls"]
            == 2 * forward["totals"]["generation_steps"]
        )
        assert (
            forward["totals"]["complete_mask_comparisons"]
            == forward["totals"]["generation_steps"]
        )
        for key, value in forward["totals"].items():
            forward_totals[key] += value

        for key, value in token["counts"].items():
            if key != "mismatches":
                tokenizer_totals[key] = tokenizer_totals.get(key, 0) + value
        extra = {}
        if name in {"glm52", "glm53"}:
            rust = load(root / "rust-glm-segment-differential.json")
            assert rust["status"] == "PASS" and rust["mismatches"] == 0
            for key in ("ordinary_vocab", "one_two_byte_segments", "random_segments"):
                assert rust[key] == token["counts"][key]
            assert (
                rust["source_mutation_rejected"]
                and rust["artifact_digest_mutation_rejected"]
            )
            extra["rust_glm_segment_differential"] = {
                key: rust[key]
                for key in (
                    "ordinary_vocab",
                    "one_two_byte_segments",
                    "random_segments",
                    "mismatches",
                )
            }
        if name in {"kimi-k26", "kimi-k3"}:
            rust = load(root / "rust-tokenization.json")
            assert rust["status"] == "PASS"
            assert rust["python_rust_native_equal"] and rust["native_mixed_ids_equal"]
            assert rust["restored_bytes_equal"]
            assert len(rust["cases"]) == rust["text_cases"] == 119
            assert rust["segments"] == 2701
            extra["rust_full_pat_str"] = {
                "text_cases": rust["text_cases"],
                "segments": rust["segments"],
                "python_rust_native_equal": True,
                "native_mixed_ids_equal": True,
                "restored_bytes_equal": True,
            }
        models.append(
            {
                "profile": name,
                "model_id": profile.model_id,
                "revision": profile.revision,
                "vocab_size": forward["vocab_size"],
                "artifact_sha256": forward["artifact_sha256"],
                "weights_sha256": forward["model"]["native_weights_sha256"],
                "forward": forward["totals"],
                "tokenizer": token["counts"],
                "extra": extra,
                "outputs": [
                    {
                        "case": run["case"],
                        "mode": run["mode"],
                        "token_ids": run["token_ids"],
                        "restored_text": run["restored_text"],
                    }
                    for run in runs
                ],
                "reports": {
                    "forward": f"{name}/forward-results.json",
                    "tokenizer": f"{name}/tokenizer-differential.json",
                },
            }
        )
    assert len(models) == 9
    assert forward_totals == {
        "runs": 63,
        "generation_steps": 516,
        "forward_calls": 1032,
        "complete_mask_comparisons": 516,
        "seeded_replays": 9,
    }
    aggregate = {
        "status": "PASS",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "Scheme-3 pre-research functional correctness on one common one-layer random-weight full-attention backbone",
        "approved_design": "统一 tiny attention backbone + 每模型原生 tokenizer/tokenID/control 方案",
        "final_artifact_sets": {
            "mixed_tokenizer": "bundle/runtime/mixed_tokenizer.json",
            "xgrammar": "xgrammar-final-v2/json-answer + xgrammar-final-v2/registry",
            "llguidance_multipleof": "lgram/multipleof",
            "llguidance_structtag": "lgram/structtag-compact",
            "tiny_backbones": "tiny-native and tiny-mixed (byte-identical weights per profile)",
        },
        "generation_contract": {
            "backbone": "Qwen3_5ForCausalLM",
            "layers": 1,
            "layer_types": ["full_attention"],
            "dtype": "float32",
            "weight_seed": 20261125,
            "sampling_seed_base": 20261126,
            "greedy": True,
            "seeded_multinomial": True,
            "seeded_replay": True,
            "complete_native_and_mixed_logit_comparison": True,
            "complete_native_and_mixed_mask_comparison": True,
            "full_prompt_forward_every_step": True,
            "speculative_decoding": False,
            "token_fast_forward": False,
            "matcher_acceptance_and_restored_text_checked": True,
        },
        "forward_totals": forward_totals,
        "tokenizer_totals": tokenizer_totals,
        "models": models,
        "regression": REGRESSION,
        "not_validated": [
            "Original GLM DSA, MiniMax VL, Kimi, DeepSeek, MoE, MTP, or other source-model architectures",
            "Semantic quality or trained/pretrained checkpoints",
            "AVX2, WSL, CPU production kernels, or performance",
            "Distributed serving, signing, production rollout, or deployment BOS/pad adaptation",
            "Speculative decoding or token fast-forward decoding",
        ],
    }
    (BASE / "aggregate-results.json").write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Scheme-3 九模型预研功能正确性报告",
        "",
        "**最终状态：PASS（9/9）。** 本报告只覆盖统一一层随机权重 full-attention backbone 上的 native/mixed 功能等价，不是原模型架构、性能或生产发布验证。",
        "",
        "## 最终证据对象",
        "",
        "- 每模型原生 tokenizer、完整 vocab/logit 宽度和原生 control IDs；混合 artifact 为 `bundle/runtime/mixed_tokenizer.json`。",
        "- XGrammar：`xgrammar-final-v2`；LLGuidance：`lgram/multipleof` 与 `lgram/structtag-compact`。bridge 实际加载 prepared artifact。",
        "- `tiny-native` 与 `tiny-mixed` 使用同一 `Qwen3_5ForCausalLM` 一层 full-attention、FP32、seed 20261125；逐模型权重字节与 SHA-256 完全一致。",
        "- Qwen3.8 使用指定 revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`，全部为重新生成和重新执行的结果。",
        "",
        "## 真实 forward 矩阵",
        "",
        "每模型 7 runs：XGrammar JSON greedy/sample；LLGuidance multipleOf greedy/sample/replay；compact exact StructTag greedy/sample。每步重新 forward 完整 prompt+generated IDs，不使用 speculative decoding 或 token fast-forward。",
        "",
        "| Profile | Vocab | Runs | Steps | 完整 mask 比较 | Forward calls | 状态 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for model in models:
        totals = model["forward"]
        lines.append(
            f"| {model['profile']} | {model['vocab_size']:,} | {totals['runs']} | {totals['generation_steps']} | {totals['complete_mask_comparisons']} | {totals['forward_calls']} | PASS |"
        )
    lines.extend(
        [
            f"| **合计** | — | **{forward_totals['runs']}** | **{forward_totals['generation_steps']}** | **{forward_totals['complete_mask_comparisons']}** | **{forward_totals['forward_calls']}** | **PASS** |",
            "",
            "逐步同时比较完整 native/mixed logits 与 bitmask，并分别记录 SHA-256；63/63 runs 检查 prompt IDs、双 matcher accepting、token IDs 和恢复文本。9/9 multipleOf seeded replay 的 token IDs 与 mask 序列一致。详细 IDs、逐步 hash 和输出见每模型 `forward-results.json`。",
            "",
            "## Tokenizer/segment 差分",
            "",
            "| Profile | Ordinary vocab | 1/2-byte segments | Random segments | Byte round-trips | Mismatch |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for model in models:
        counts = model["tokenizer"]
        lines.append(
            f"| {model['profile']} | {counts['ordinary_vocab']:,} | {counts['one_two_byte_segments']:,} | {counts['random_segments']:,} | {counts['byte_roundtrips']:,} | 0 |"
        )
    lines.extend(
        [
            f"| **合计** | **{tokenizer_totals['ordinary_vocab']:,}** | **{tokenizer_totals['one_two_byte_segments']:,}** | **{tokenizer_totals['random_segments']:,}** | **{tokenizer_totals['byte_roundtrips']:,}** | **0** |",
            "",
            "GLM-5.2/5.3 另在 Rust 中用 `tokenizers model.tokenize(ByteLevel carriers)` 重跑相同 ordinary/1/2-byte/random 差分，均 0 mismatch；effective-source 和 artifact digest 篡改均被拒绝。",
            "",
            "Kimi K2.6/K3 各另完成 119 个文本、2,701 个 segment 的完整 `pat_str` 三方比较：Python TikToken native、Rust native、Rust mixed IDs 与恢复字节全部一致。256 个 reserved IDs 全部按 special/out-of-band 处理。",
            "",
            "## 回归",
            "",
            "- Python：76 PASS，1 个既有外部 P7–P10 artifact 条件 skip；包含 primitives 20、reference 10、legacy tiny 7、profile tiny 4、build/runtime 7、真实 LLGuidance 7、双 backend 21。",
            "- Rust：默认 38 PASS，6 个明确条件 ignore；另有显式 GLM 集成测试 1 PASS。`llguidance_py`、TikToken FFI 和通用 bridge 均构建成功。",
            "- 旧 `load_reference(source_dir)`、旧 Qwen tiny artifact/权重路径保持兼容；legacy reference/tiny 测试全部通过。",
            "",
            "## 不在本次验证范围",
            "",
            "- 原始 GLM DSA、MiniMax VL、Kimi、DeepSeek、MoE、MTP 或其他源模型架构；语义质量和预训练 checkpoint。",
            "- AVX2/WSL/CPU 生产 kernel、性能、分布式 serving、签名、生产 rollout，以及生产 deployment 的 BOS/pad 适配。",
            "- Speculative decoding 或 token fast-forward decoding。",
            "",
            "机器可读完整聚合见 `aggregate-results.json`；所有中间 smoke/FAIL 目录均不是最终证据。",
        ]
    )
    (BASE / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "PASS",
                "models": len(models),
                "forward_totals": forward_totals,
                "tokenizer_totals": tokenizer_totals,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
