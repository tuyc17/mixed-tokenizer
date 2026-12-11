#!/usr/bin/env python3
"""Scoped RL-001 full-model MiniMax cache equivalence and v4 verification."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import traceback

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_p4_minimax_fixture as harness

FIXTURE = ROOT / "artifacts/p4-tiny/minimax3"
REPORT = ROOT / "verification/reports/nine-model-p4/minimax-fixture-v4.json"
EVIDENCE = ROOT / "artifacts/p4-minimax-v4/cache-equivalence.json"


def _tensor_last(value):
    return value[130:131].detach().clone()


def _raw_tensor_sha256(value):
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _comparison(name, monolithic, split):
    monolithic = monolithic.detach().cpu().contiguous()
    split = split.detach().cpu().contiguous()
    equal = monolithic.shape == split.shape and torch.equal(monolithic, split)
    if monolithic.shape == split.shape and monolithic.numel():
        max_abs = float((monolithic.double() - split.double()).abs().max())
    else:
        max_abs = None
    return {
        "name": name,
        "shape_monolithic": list(monolithic.shape),
        "shape_split": list(split.shape),
        "torch_equal": bool(equal),
        "max_abs": max_abs,
        "monolithic_sha256": _raw_tensor_sha256(monolithic),
        "split_sha256": _raw_tensor_sha256(split),
    }


def _capture_model(model):
    captures = {
        "layers": [[] for _ in range(4)],
        "residuals": [[] for _ in range(4)],
        "attention": [[] for _ in range(4)],
        "moe": [],
        "shared": [],
    }
    for index, layer in enumerate(model.language_model.model.layers):
        def layer_hook(_module, _args, output, index=index):
            hidden, residual = output
            captures["layers"][index].append(hidden.detach().clone())
            captures["residuals"][index].append(residual.detach().clone())

        def attention_hook(_module, _args, output, index=index):
            captures["attention"][index].append(output.detach().clone())

        layer.register_forward_hook(layer_hook)
        layer.self_attn.register_forward_hook(attention_hook)
    moe = model.language_model.model.layers[3].block_sparse_moe

    def moe_hook(_module, _args, output):
        captures["moe"].append(output.detach().clone())

    moe.register_forward_hook(moe_hook)

    def shared_hook(_module, _args, output):
        captures["shared"].append(output.detach().clone())

    moe.shared_experts.register_forward_hook(shared_hook)
    return captures


def cache_equivalence_evidence(fixture: Path = FIXTURE):
    """Compare monolithic 131 against 130-prefill+1-decode without tolerance."""
    os.environ["VLLM_TARGET_DEVICE"] = "cpu"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    result = {
        "schema": "nine-model-p4/minimax-cache-equivalence-v1",
        "status": "FAIL",
        "comparison_policy": "bitwise torch.equal; atol=0; rtol=0; no tolerance relaxation",
        "input_ids": "monolithic=arange(101,231)+[501]; split=arange(101,231) then [501]",
        "positions": [0, 130],
        "mocks_used": False,
        "architecture_substituted": False,
        "quantization": None,
    }
    fd, dist_path = tempfile.mkstemp(prefix="minimax-p4-v4-dist-")
    os.close(fd)
    monolithic = split = None
    try:
        from safetensors.torch import load_file
        from vllm.config import (
            CacheConfig,
            DeviceConfig,
            ModelConfig,
            VllmConfig,
            set_current_vllm_config,
        )
        from vllm.distributed import (
            cleanup_dist_env_and_memory,
            init_distributed_environment,
            initialize_model_parallel,
        )
        from vllm.forward_context import set_forward_context
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm.models.minimax_m3 import MiniMaxM3SparseForConditionalGeneration
        from vllm.utils.torch_utils import set_default_torch_dtype

        native_weights = load_file(str(fixture / "model.safetensors"))

        def construct():
            model_config = ModelConfig(
                model=str(fixture),
                tokenizer=str(fixture),
                trust_remote_code=False,
                dtype="float32",
                max_model_len=256,
                enforce_eager=True,
                skip_tokenizer_init=True,
            )
            config = VllmConfig(
                model_config=model_config,
                cache_config=CacheConfig(block_size=128),
                device_config=DeviceConfig("cpu"),
            )
            with set_current_vllm_config(config), set_default_torch_dtype(torch.float32):
                model = MiniMaxM3SparseForConditionalGeneration(vllm_config=config)
            canonical = dict(model.named_parameters())
            assert set(canonical) == set(native_weights)
            by_parameter = {
                id(parameter): native_weights[name]
                for name, parameter in canonical.items()
            }
            expanded = {
                name: by_parameter[id(parameter)]
                for name, parameter in model.named_parameters(remove_duplicate=False)
            }
            incompatible = model.load_state_dict(expanded, strict=False)
            assert not incompatible.unexpected_keys
            runtime_scales = {
                name
                for name in model.state_dict()
                if re.search(r"\.self_attn(?:\.attn)?\._(?:q|k|v|prob)_scale$", name)
            }
            assert set(incompatible.missing_keys) == runtime_scales
            assert len(runtime_scales) == 16
            process_weights_after_loading(model, model_config, torch.device("cpu"))
            model.eval()
            impl = (
                model.language_model.model.layers[3]
                .block_sparse_moe.experts.routed_experts.quant_method.moe_kernel.fused_experts
            )
            assert type(impl).__name__ == "CPUUnquantizedExperts"
            assert impl._functional_uninterleave
            return model, config

        with set_default_torch_dtype(torch.float32), set_current_vllm_config(VllmConfig()):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{dist_path}",
                local_rank=0,
                backend="gloo",
            )
            initialize_model_parallel(1, 1)
            monolithic, monolithic_config = construct()
            split, split_config = construct()
        result["model_construction"] = {
            "status": "PASS",
            "independent_instances": 2,
            "parameter_count_each": sum(p.numel() for p in monolithic.parameters()),
            "moe_backend": "CPUUnquantizedExperts functional SWIGLUOAI_UNINTERLEAVE",
        }
        mono_capture = _capture_model(monolithic)
        split_capture = _capture_model(split)
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUUnquantizedExperts,
        )

        functional_calls = []
        original_functional = CPUUnquantizedExperts._apply_functional_gated

        def record_functional(
            self, output, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs
        ):
            functional_calls.append(
                {
                    "hidden": hidden_states.detach().clone(),
                    "w1": w1.detach().clone(),
                    "w2": w2.detach().clone(),
                    "weights": topk_weights.detach().clone(),
                    "ids": topk_ids.detach().clone(),
                    "limit": self.moe_config.swiglu_limit,
                    "alpha": self.moe_config.swiglu_alpha,
                    "beta": self.moe_config.swiglu_beta,
                }
            )
            return original_functional(
                self, output, hidden_states, w1, w2, topk_weights, topk_ids, *args, **kwargs
            )

        CPUUnquantizedExperts._apply_functional_gated = record_functional
        mono_ids = torch.cat(
            (torch.arange(101, 231, dtype=torch.long), torch.tensor([501]))
        )
        mono_positions = torch.arange(131, dtype=torch.long)
        metadata, slots = harness.cpu_cache_attention_metadata(
            monolithic, monolithic_config, 131
        )
        with torch.inference_mode(), set_forward_context(
            metadata,
            monolithic_config,
            num_tokens=131,
            slot_mapping=slots,
            skip_compiled=True,
        ):
            mono_hidden = monolithic(input_ids=mono_ids, positions=mono_positions)
            mono_logits = monolithic.compute_logits(mono_hidden)
        assert mono_hidden.shape == (131, 32)
        assert mono_logits is not None and mono_logits.shape == (131, 200064)
        mono_logits_last = mono_logits[130:131].clone()
        result["monolithic"] = {
            "hidden_shape": list(mono_hidden.shape),
            "logits_shape": list(mono_logits.shape),
            "finite_hidden": bool(torch.isfinite(mono_hidden).all()),
            "finite_logits": bool(torch.isfinite(mono_logits).all()),
            "full_hidden_sha256": harness.tensor_sha256(mono_hidden),
            "last_hidden_sha256": harness.tensor_sha256(mono_hidden[130:131]),
            "last_logits_sha256": harness.tensor_sha256(mono_logits_last),
        }
        del mono_logits

        prefill_ids = torch.arange(101, 231, dtype=torch.long)
        prefill_positions = torch.arange(130, dtype=torch.long)
        metadata, slots = harness.cpu_cache_attention_metadata(
            split, split_config, 130
        )
        with torch.inference_mode(), set_forward_context(
            metadata,
            split_config,
            num_tokens=130,
            slot_mapping=slots,
            skip_compiled=True,
        ):
            prefill_hidden = split(input_ids=prefill_ids, positions=prefill_positions)
        assert prefill_hidden.shape == (130, 32)
        metadata, slots = harness.cpu_cache_attention_metadata(
            split, split_config, 1, context_length=130, reuse_caches=True
        )
        with torch.inference_mode(), set_forward_context(
            metadata,
            split_config,
            num_tokens=1,
            slot_mapping=slots,
            skip_compiled=True,
        ):
            decode_hidden = split(
                input_ids=torch.tensor([501]), positions=torch.tensor([130])
            )
            decode_logits = split.compute_logits(decode_hidden)
        assert decode_hidden.shape == (1, 32)
        assert decode_logits is not None and decode_logits.shape == (1, 200064)
        CPUUnquantizedExperts._apply_functional_gated = original_functional
        assert len(functional_calls) == 3
        result["split"] = {
            "prefill_hidden_shape": list(prefill_hidden.shape),
            "decode_hidden_shape": list(decode_hidden.shape),
            "decode_logits_shape": list(decode_logits.shape),
            "finite_hidden": bool(
                torch.isfinite(prefill_hidden).all() and torch.isfinite(decode_hidden).all()
            ),
            "finite_logits": bool(torch.isfinite(decode_logits).all()),
            "prefill_hidden_sha256": harness.tensor_sha256(prefill_hidden),
            "decode_hidden_sha256": harness.tensor_sha256(decode_hidden),
            "decode_logits_sha256": harness.tensor_sha256(decode_logits),
        }
        comparisons = [
            _comparison("final_hidden", mono_hidden[130:131], decode_hidden),
            _comparison("final_logits", mono_logits_last, decode_logits),
        ]
        for index in range(4):
            comparisons.extend(
                (
                    _comparison(
                        f"layer_{index}_attention_last",
                        mono_capture["attention"][index][0][130:131],
                        split_capture["attention"][index][1],
                    ),
                    _comparison(
                        f"layer_{index}_hidden_last",
                        mono_capture["layers"][index][0][130:131],
                        split_capture["layers"][index][1],
                    ),
                    _comparison(
                        f"layer_{index}_residual_last",
                        mono_capture["residuals"][index][0][130:131],
                        split_capture["residuals"][index][1],
                    ),
                )
            )
        comparisons.extend(
            (
                _comparison(
                    "layer_3_moe_last",
                    mono_capture["moe"][0][130:131],
                    split_capture["moe"][1],
                ),
                _comparison(
                    "layer_3_shared_experts_last",
                    mono_capture["shared"][0][130:131],
                    split_capture["shared"][1],
                ),
                _comparison(
                    "router_topk_ids_last",
                    functional_calls[0]["ids"][130:131],
                    functional_calls[2]["ids"],
                ),
                _comparison(
                    "router_topk_weights_last",
                    functional_calls[0]["weights"][130:131],
                    functional_calls[2]["weights"],
                ),
            )
        )
        sensitivity = []
        call = functional_calls[0]
        for slot, expert_tensor in enumerate(call["ids"][130].tolist()):
            expert = int(expert_tensor)
            matches = (call["ids"] == expert).nonzero(as_tuple=False)
            token_indices = matches[:, 0]
            grouped_hidden = call["hidden"].index_select(0, token_indices)
            grouped_projection = grouped_hidden @ call["w1"][expert].t()
            single_projection = call["hidden"][130:131] @ call["w1"][expert].t()
            intermediate = grouped_projection.shape[1] // 2

            def activate(projection):
                gate = projection[:, :intermediate].clamp(max=call["limit"])
                up = projection[:, intermediate:].clamp(
                    min=-call["limit"], max=call["limit"]
                )
                return (up + call["beta"]) * (
                    gate * torch.sigmoid(call["alpha"] * gate)
                )

            grouped_output = activate(grouped_projection) @ call["w2"][expert].t()
            single_output = activate(single_projection) @ call["w2"][expert].t()
            last_index = (token_indices == 130).nonzero(as_tuple=False)[0, 0]
            sensitivity.append(
                {
                    "expert": expert,
                    "slot": slot,
                    "group_size": int(token_indices.numel()),
                    "w1_last_max_abs": float(
                        (grouped_projection[last_index] - single_projection[0]).abs().max()
                    ),
                    "route_output_last_max_abs": float(
                        (grouped_output[last_index] - single_output[0]).abs().max()
                    ),
                }
            )
        result["grouped_gemm_batch_sensitivity"] = sensitivity
        result["router_topk_ids"] = {
            "monolithic_last": functional_calls[0]["ids"][130].tolist(),
            "decode": functional_calls[2]["ids"][0].tolist(),
        }
        mono_layers = monolithic.language_model.model.layers
        split_layers = split.language_model.model.layers
        for index in range(3):
            comparisons.append(
                _comparison(
                    f"dense_layer_{index}_kv_cache",
                    mono_layers[index].self_attn.attn.kv_cache,
                    split_layers[index].self_attn.attn.kv_cache,
                )
            )
        mono_sparse = mono_layers[3].self_attn
        split_sparse = split_layers[3].self_attn
        comparisons.extend(
            (
                _comparison("sparse_layer_3_kv_cache", mono_sparse.kv_cache, split_sparse.kv_cache),
                _comparison(
                    "sparse_layer_3_index_cache",
                    mono_sparse.indexer.index_cache.kv_cache,
                    split_sparse.indexer.index_cache.kv_cache,
                ),
                _comparison(
                    "sparse_layer_3_topk_last",
                    mono_sparse.topk_indices_buffer[130, 0],
                    split_sparse.topk_indices_buffer[0, 0],
                ),
            )
        )
        result["comparisons"] = comparisons
        result["failed_comparisons"] = [
            item["name"] for item in comparisons if not item["torch_equal"]
        ]
        result["prefill_prefix_equivalence_not_gating"] = _comparison(
            "monolithic_first_130_vs_split_prefill_final_hidden",
            mono_hidden[:130],
            prefill_hidden,
        )
        result["cache_nonzero"] = {
            "monolithic_dense": [
                int(torch.count_nonzero(mono_layers[i].self_attn.attn.kv_cache))
                for i in range(3)
            ],
            "split_dense": [
                int(torch.count_nonzero(split_layers[i].self_attn.attn.kv_cache))
                for i in range(3)
            ],
            "monolithic_sparse": int(torch.count_nonzero(mono_sparse.kv_cache)),
            "split_sparse": int(torch.count_nonzero(split_sparse.kv_cache)),
            "monolithic_index": int(torch.count_nonzero(mono_sparse.indexer.index_cache.kv_cache)),
            "split_index": int(torch.count_nonzero(split_sparse.indexer.index_cache.kv_cache)),
        }
        result["status"] = "PASS" if not result["failed_comparisons"] else "FAIL"
    except BaseException as exc:
        result["error_type"] = f"{type(exc).__module__}.{type(exc).__qualname__}"
        result["error"] = str(exc)
        result["traceback"] = traceback.format_exc()
        result["status"] = "FAIL"
    finally:
        monolithic = split = None
        gc.collect()
        try:
            from vllm.distributed import cleanup_dist_env_and_memory

            cleanup_dist_env_and_memory()
        except BaseException as exc:
            result["cleanup_error"] = f"{type(exc).__name__}: {exc}"
        if os.path.exists(dist_path):
            os.unlink(dist_path)
    return result


def _kimi_smoke_summary(path: Path, current_cpu_sha256: str) -> dict:
    """Bind fresh native Kimi smoke outputs to the shared source under test."""
    if not path.is_file():
        return {
            "status": "FAIL",
            "error": "real K2.6/K3 smoke report was not produced",
            "path": str(path),
        }
    report = json.loads(path.read_text(encoding="utf-8"))
    outputs = {}
    for profile, result in report.get("results", {}).items():
        profile_outputs = {"modalities": {}}
        for modality, data in result.get("modalities", {}).items():
            profile_outputs["modalities"][modality] = {
                name: data[name]["sha256"]
                for name in ("embedding", "hidden", "logits")
                if isinstance(data.get(name), dict) and "sha256" in data[name]
            }
        if isinstance(result.get("full_forward"), dict):
            profile_outputs["full_forward"] = {
                name: result["full_forward"][name]["sha256"]
                for name in ("hidden", "logits")
            }
        if isinstance(result.get("generation"), dict):
            profile_outputs["generation"] = {
                "status": result["generation"].get("status"),
                "generated_token_ids": result["generation"].get("generated_token_ids"),
                "steps": [
                    {
                        "decode_index": step["decode_index"],
                        "input_token_id": step["input_token_id"],
                        "hidden_sha256": step["hidden"]["sha256"],
                        "logits_sha256": step["logits"]["sha256"],
                    }
                    for step in result["generation"].get("steps", [])
                ],
            }
        outputs[profile] = profile_outputs
    source_hash = report.get("source_sha256", {}).get(
        "vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py"
    )
    artifact_hashes_match = {}
    for profile, hashes in report.get("artifact_sha256", {}).items():
        for name, recorded in hashes.items():
            artifact = ROOT / "artifacts/p4-tiny" / profile / name
            artifact_hashes_match[f"{profile}/{name}"] = (
                artifact.is_file() and harness.sha256(artifact) == recorded
            )
    passed = (
        report.get("status") == "PASS"
        and report.get("profiles") == {"kimi26": "PASS", "kimi3": "PASS"}
        and source_hash == current_cpu_sha256
        and set(outputs) == {"kimi26", "kimi3"}
        and artifact_hashes_match
        and all(artifact_hashes_match.values())
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "path": str(path),
        "sha256": harness.sha256(path),
        "source_cpu_moe_sha256": source_hash,
        "profiles": report.get("profiles"),
        "artifact_sha256": report.get("artifact_sha256"),
        "artifact_hashes_match": artifact_hashes_match,
        "output_sha256": outputs,
        "real_native_execution": True,
        "mocks_used": False,
    }


def _frozen_kimi_dependency(current_cpu_sha256: str) -> dict:
    """Read-only validation of the independently frozen Kimi v6 regression."""
    path = REPORT.parent / "kimi-fixtures-v6.json"
    expected_report_sha256 = (
        "6f84b983cbde13a8cc218c8cc7edc796f09d106cb0f346df04f97fe191327bb4"
    )
    if not path.is_file():
        return {"status": "FAIL", "error": "frozen Kimi v6 report missing"}
    report_sha256 = harness.sha256(path)
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = _kimi_smoke_summary(path, current_cpu_sha256)
    binding = report.get("final_regression_binding", {})
    expected_tests = {
        "builder": None,
        "kimi_full": 27,
        "minimax_full": 17,
        "qwen_full": 7,
    }
    logs = {}
    for name, item in binding.get("commands", {}).items():
        log_path = Path(item["path"])
        actual = harness.sha256(log_path) if log_path.is_file() else None
        valid = (
            item.get("status") == "PASS"
            and item.get("tests") == expected_tests[name]
            and actual == item.get("sha256")
        )
        logs[name] = {
            **item,
            "actual_sha256": actual,
            "valid": valid,
        }
    source_matches = {}
    for name, recorded in binding.get(
        "source_sha256_after_regressions", {}
    ).items():
        source_path = ROOT.parent / name
        actual = harness.sha256(source_path) if source_path.is_file() else None
        source_matches[name] = {
            "recorded_sha256": recorded,
            "current_sha256": actual,
            "unchanged": actual == recorded,
        }
    passed = (
        report_sha256 == expected_report_sha256
        and summary["status"] == "PASS"
        and binding.get("status") == "PASS"
        and binding.get("shared_cpu_moe_verified_before_and_after")
        == current_cpu_sha256
        and report.get("shared_cpu_moe_final_owner_stable_sha256")
        == current_cpu_sha256
        and set(logs) == set(expected_tests)
        and all(item["valid"] for item in logs.values())
        and source_matches
        and all(item["unchanged"] for item in source_matches.values())
    )
    return {
        **summary,
        "status": "PASS" if passed else "FAIL",
        "role": "read-only independently frozen Kimi v6 dependency",
        "report_sha256": report_sha256,
        "expected_report_sha256": expected_report_sha256,
        "regression_commands": logs,
        "regression_source_matches": source_matches,
        "kimi_artifacts_written_by_minimax_v4": False,
        "kimi_builder_or_unittest_executed_by_minimax_v4": False,
        "equivalence_scope_note": "Kimi v6 discloses its own FP32 tolerance-based cache gate; MiniMax's separate 131-token gate remains bitwise.",
    }


def _attempt_evidence() -> list[dict]:
    root = ROOT / "artifacts/p4-minimax-v4"
    records = []
    if not root.is_dir():
        return records
    for path in sorted(root.glob("attempt*")):
        if not path.is_file():
            continue
        record = {
            "path": str(path.relative_to(ROOT)),
            "sha256": harness.sha256(path),
        }
        if path.suffix == ".json":
            try:
                record["status"] = json.loads(path.read_text()).get("status")
            except (json.JSONDecodeError, UnicodeDecodeError):
                record["status"] = "UNPARSEABLE"
        records.append(record)
    return records


def verify_v4(report_path: Path = REPORT, evidence_path: Path = EVIDENCE):
    env = os.environ.copy() | {
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPYCACHEPREFIX": "/tmp/minimax-p4-v4-pycache",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "VLLM_TARGET_DEVICE": "cpu",
        "VLLM_NO_USAGE_STATS": "1",
        "OMP_NUM_THREADS": "1",
        "P4_MINIMAX_V4_EVIDENCE": str(evidence_path),
    }
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    native_sources = [
        "vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
        "vllm/vllm/model_executor/layers/fused_moe/router/cpu_router.py",
        "vllm/vllm/model_executor/layers/rotary_embedding/mrope.py",
        "vllm/vllm/model_executor/layers/rotary_embedding/mrope_vit_setup.py",
        "vllm/vllm/models/minimax_m3/common/cpu_attention.py",
        "vllm/vllm/models/minimax_m3/nvidia/model.py",
    ]
    local_sources = [
        "scripts/build_p4_minimax_fixture.py",
        "tests/test_p4_minimax_fixture.py",
        "scripts/verify_p4_minimax_cache_equivalence.py",
        "tests/test_p4_minimax_cache_equivalence.py",
        "scripts/build_p4_qwen_fixtures.py",
        "tests/test_p4_qwen_fixtures.py",
        "scripts/build_p4_kimi_fixtures.py",
        "tests/test_p4_kimi_fixtures.py",
    ]
    compile_sources = [*local_sources[:4], *local_sources[5:]]
    compile_result = harness.command_evidence(
        [
            sys.executable,
            "-m",
            "py_compile",
            *compile_sources,
            *[str(ROOT.parent / name) for name in native_sources],
        ],
        env,
    )
    minimax_tests = harness.command_evidence(
        [sys.executable, "-m", "unittest", "-v", "tests/test_p4_minimax_fixture.py"],
        env,
    )
    qwen_tests = harness.command_evidence(
        [sys.executable, "-m", "unittest", "-v", "tests.test_p4_qwen_fixtures"], env
    )
    equivalence_test = harness.command_evidence(
        [
            sys.executable,
            "-m",
            "unittest",
            "-v",
            "tests.test_p4_minimax_cache_equivalence",
        ],
        env,
    )
    if evidence_path.is_file():
        equivalence = json.loads(evidence_path.read_text())
    else:
        equivalence = {
            "status": "FAIL",
            "error": "combination test did not publish its real model evidence",
        }
    current_native_hashes = {
        name: harness.sha256(ROOT.parent / name) for name in native_sources
    }
    current_cpu_hash = current_native_hashes[native_sources[0]]
    kimi_dependency = _frozen_kimi_dependency(current_cpu_hash)
    v3_path = REPORT.parent / "minimax-fixture-v3.json"
    v3 = json.loads(v3_path.read_text())
    v3_names = tuple(v3["v3_cpu_sources"])
    non_shared_v3_unchanged = all(
        current_native_hashes[name] == v3["v3_cpu_sources"][name]
        for name in v3_names
        if name != native_sources[0]
    )
    historical_expected = {
        "v1": "d3fdc23b63ab63559caa41f2a656202de48643e95156999eadd4bef3fa47c91a",
        "v2": "5ad5650cffaa07f1e4f23bc3a44d6ddb09164bb63bac38af71d8520342e29a99",
        "v3": "724001cd6bd3e16b954641047a9b5a48916cb36deeddb3c379b86ef144941a9b",
    }
    historical = {}
    for version, expected in historical_expected.items():
        path = REPORT.parent / f"minimax-fixture-{version}.json"
        actual = harness.sha256(path)
        historical[version] = {
            "path": str(path.relative_to(ROOT)),
            "sha256": actual,
            "expected_sha256": expected,
            "preserved": actual == expected,
        }
    final_comparisons = {
        item["name"]: item
        for item in equivalence.get("comparisons", [])
        if item["name"] in {"final_hidden", "final_logits"}
    }
    equivalence_passed = (
        equivalence.get("status") == "PASS"
        and not equivalence.get("failed_comparisons")
        and len(equivalence.get("comparisons", [])) >= 21
        and set(final_comparisons) == {"final_hidden", "final_logits"}
        and all(
            item["torch_equal"]
            and item["max_abs"] == 0.0
            and item["monolithic_sha256"] == item["split_sha256"]
            for item in final_comparisons.values()
        )
        and equivalence.get("prefill_prefix_equivalence_not_gating", {}).get(
            "torch_equal"
        )
        is True
    )
    gates = {
        "py_compile": compile_result["status"] == "PASS",
        "minimax_full_17": minimax_tests["status"] == "PASS"
        and minimax_tests["tests_run"] == 17,
        "qwen_full_7": qwen_tests["status"] == "PASS"
        and qwen_tests["tests_run"] == 7,
        "kimi_real_k26_k3_smoke": kimi_dependency["status"] == "PASS"
        and kimi_dependency["regression_commands"]["builder"]["valid"],
        "kimi_full_suite": kimi_dependency["regression_commands"]["kimi_full"][
            "valid"
        ],
        "cache_equivalence_unittest": equivalence_test["status"] == "PASS"
        and equivalence_test["tests_run"] == 1,
        "bitwise_full_model_131_vs_130_plus_1": equivalence_passed,
        "historical_v1_v2_v3_preserved": all(
            item["preserved"] for item in historical.values()
        ),
        "other_v3_native_sources_unchanged": non_shared_v3_unchanged,
    }
    status = "PASS" if all(gates.values()) else "FAIL"
    source_hashes = {
        **current_native_hashes,
        **{name: harness.sha256(ROOT / name) for name in local_sources},
        "artifacts/p4-tiny/minimax3/model.safetensors": harness.sha256(
            FIXTURE / "model.safetensors"
        ),
        "artifacts/p4-tiny/minimax3/sha256-manifest.json": harness.sha256(
            FIXTURE / "sha256-manifest.json"
        ),
    }
    report = {
        "schema": "nine-model-p4/minimax-fixture-v4",
        "profile": "minimax-m3",
        "status": status,
        "overall_reason": (
            "RL-001 bitwise full-model monolithic/decode equivalence and every scoped current-source regression passed"
            if status == "PASS"
            else "At least one RL-001/current-source regression gate failed; exact evidence is retained"
        ),
        "gates": gates,
        "rl_001": equivalence,
        "prior_agent_diagnosis": {
            "source": "interrupted-work handoff",
            "finding": "Attention, caches, top-k, shared experts, and router were bitwise; only routed grouped-GEMM versus one-row GEMM differed.",
            "fix": "Portable FP32/no-EP SWIGLUOAI_UNINTERLEAVE now performs w1 and w2 per-route-row GEMMs; SITU and native C++/AMX/quantized/CUDA paths are unchanged by this fix.",
            "current_grouped_gemm_sensitivity": equivalence.get(
                "grouped_gemm_batch_sensitivity"
            ),
        },
        "historical_reports": historical,
        "previous_v3_report": {
            "path": "verification/reports/nine-model-p4/minimax-fixture-v3.json",
            "sha256": historical["v3"]["sha256"],
            "role": "accepted historical native report; retained byte-for-byte",
        },
        "current_source_sha256": source_hashes,
        "shared_cpu_moe": {
            "path": "../vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
            "v3_sha256": v3["v3_cpu_sources"].get(native_sources[0]),
            "sha256": current_cpu_hash,
            "edited_by_minimax_v4": True,
            "scope": "SWIGLUOAI_UNINTERLEAVE portable FP32/no-EP per-route-row w1/w2 GEMM only",
            "cpp_amx_quantized_cuda_changed_by_v4": False,
        },
        "native_v3_non_shared_sources_unchanged": non_shared_v3_unchanged,
        "native_v3_source_comparison": {
            name: {
                "v3_sha256": v3["v3_cpu_sources"][name],
                "current_sha256": current_native_hashes[name],
                "unchanged": current_native_hashes[name]
                == v3["v3_cpu_sources"][name],
            }
            for name in v3_names
        },
        "kimi_frozen_v6_dependency": kimi_dependency,
        "commands": [
            compile_result,
            minimax_tests,
            qwen_tests,
            equivalence_test,
        ],
        "counts": {
            "py_compile_files": len(compile_sources) + len(native_sources),
            "minimax_regression_tests": minimax_tests["tests_run"],
            "qwen_regression_tests": qwen_tests["tests_run"],
            "kimi_full_tests": kimi_dependency["regression_commands"]["kimi_full"]["tests"],
            "kimi_requested_minimum_tests": 24,
            "cache_equivalence_tests": equivalence_test["tests_run"],
            "bitwise_comparisons": len(equivalence.get("comparisons", [])),
        },
        "all_attempts": _attempt_evidence(),
        "concurrency_disclosure": {
            "chain": [
                "MiniMax attempt2 ran when the Kimi suite contained 25 tests and passed, but was not promoted.",
                "Concurrent Kimi work increased the suite to 27 tests; MiniMax attempt3 observed K3 FAIL and is preserved as FAIL.",
                "The parent stopped MiniMax-owned Kimi builder/test execution after a 16:54:29 artifact overwrite race.",
                "Final v4 uses only the independently frozen and verified Kimi v6 report, logs, sources, and artifacts read-only; no failed attempt is promoted.",
            ],
            "kimi_test_count_progression": [25, 27],
            "minimax_attempt3_sha256": harness.sha256(
                ROOT / "artifacts/p4-minimax-v4/attempt3-verification-report.json"
            ),
            "kimi_v6_frozen_report_sha256": kimi_dependency["report_sha256"],
        },
        "no_network": True,
        "network_calls_attempted": 0,
        "mocks_used": False,
        "architecture_substituted": False,
        "source_or_full_weights_used": False,
        "quantization_compatibility_claimed": False,
        "production_performance_or_quality_claimed": False,
        "tolerance_relaxed": False,
        "output_copying_used": False,
        "changed_files": [
            "../vllm/vllm/model_executor/layers/fused_moe/experts/cpu_moe.py",
            "scripts/verify_p4_minimax_cache_equivalence.py",
            "tests/test_p4_minimax_cache_equivalence.py",
            "verification/reports/nine-model-p4/minimax-fixture-v4.json",
        ],
        "runtime": {
            "python": sys.version,
            "torch": importlib.metadata.version("torch"),
            "transformers": importlib.metadata.version("transformers"),
            "vllm": importlib.metadata.version("vllm"),
        },
    }
    harness.write_json(report_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equivalence-only", action="store_true")
    parser.add_argument("--evidence", type=Path, default=EVIDENCE)
    parser.add_argument("--report", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    if args.equivalence_only:
        result = cache_equivalence_evidence()
        args.evidence.parent.mkdir(parents=True, exist_ok=True)
        args.evidence.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"status": result["status"], "evidence": str(args.evidence)}))
        return 0 if result["status"] == "PASS" else 2
    result = verify_v4(args.report, args.evidence)
    print(json.dumps({"status": result["status"], "report": str(args.report)}))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
