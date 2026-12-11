#!/usr/bin/env python3
"""Direct real native/permuted-native Kimi hidden/logits/top-k equivalence."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from mixed_tokenizer.codec import canonical_json
from run_p4_kimi_http import (
    PROFILES, large_profile_output, service_command, sha256, verify_build,
    worker_source_evidence,
)

RTOL = 2e-4
ATOL = 2e-5
TOP_K = 8
DECODE_INPUT_IDS = (22931, 14945)


def source_hashes() -> dict[str, str]:
    return {
        "scripts/run_p4_kimi_http.py": sha256(ROOT / "scripts/run_p4_kimi_http.py"),
        "scripts/p4_native_output.py": sha256(ROOT / "scripts/p4_native_output.py"),
        "scripts/p4_kimi_http_runtime.py": sha256(ROOT / "scripts/p4_kimi_http_runtime.py"),
        "scripts/verify_p4_kimi_http_weights.py": sha256(ROOT / "scripts/verify_p4_kimi_http_weights.py"),
        "scripts/build_p4_kimi_fixtures.py": sha256(ROOT / "scripts/build_p4_kimi_fixtures.py"),
    }


def _k26_decode_context(model, position: int, vllm_config):
    import torch
    from vllm.model_executor.layers.attention.mla_attention import (
        MLAAttention, MLACommonDecodeMetadata, MLACommonMetadata,
    )

    layers = {
        name: layer for name, layer in vllm_config.compilation_config.static_forward_context.items()
        if isinstance(layer, MLAAttention)
    }
    if len(layers) != 2:
        raise AssertionError(f"expected two native K2.6 MLA layers, got {len(layers)}")
    query_start_loc = torch.tensor([0, 1], dtype=torch.int32)
    slots = torch.tensor([position], dtype=torch.int64)
    metadata = {}
    for name, layer in layers.items():
        if layer.kv_cache.numel() == 0:
            raise AssertionError(f"K2.6 decode cache is not continued from prefill: {name}")
        decode = MLACommonDecodeMetadata(
            block_table=torch.tensor([[0]], dtype=torch.int32),
            seq_lens=torch.tensor([position + 1], dtype=torch.int32),
            dcp_tot_seq_lens=None,
        )
        metadata[name] = MLACommonMetadata(
            num_reqs=1, max_query_len=1, max_seq_len=position + 1,
            num_actual_tokens=1, query_start_loc=query_start_loc,
            slot_mapping=slots, num_decodes=1, num_decode_tokens=1,
            num_prefills=0, causal=True, head_dim=None, prefill=None, decode=decode,
        )
    return metadata, {name: slots for name in layers}


def capture(profile_name: str, mode: str, output_dir: Path) -> None:
    import torch
    from safetensors.torch import save_file
    from vllm.config import set_current_vllm_config
    from vllm.distributed import cleanup_dist_env_and_memory
    from vllm.forward_context import set_forward_context
    import build_p4_kimi_fixtures as builder

    profile = PROFILES[profile_name]
    model_dir = (
        profile.output / "native-model" if mode == "native"
        else profile.output / "mixed-deployment/model"
    )
    raw_path = output_dir / "tensors.safetensors"
    metadata_path = output_dir / "capture.json"
    if raw_path.exists() or metadata_path.exists():
        raise FileExistsError("direct capture is immutable")
    builder.configure_offline_cpu()
    torch.set_num_threads(1)
    torch.manual_seed(builder.SEED)
    init_file = None
    handles = []
    try:
        vllm_config = builder.make_vllm_config(profile.tag, model_dir)
        with set_current_vllm_config(vllm_config):
            init_file = builder._distributed_context(output_dir)
        model, construction = builder._construct_model(profile.tag, vllm_config)
        if construction["serialization_only_moe"]:
            raise AssertionError("direct equivalence requires an executable native model")
        model.eval()
        load_evidence = builder._load_saved_parameters(
            model, model_dir / "model.safetensors", vllm_config,
            serialization_only_moe=False,
        )
        counters, handles = builder._collect_execution_hooks(model)
        tensors = {}
        metadata = {
            "format": "p4-kimi-http-direct-capture-v1", "profile": profile.name,
            "mode": mode, "model_dir": str(model_dir),
            "model_sha256": sha256(model_dir / "model.safetensors"),
            "native_model_class": builder.PROFILES[profile.tag]["class_path"],
            "construction": construction, "load_evidence": load_evidence,
            "source_files_sha256": source_hashes(),
            "input_ids": [163584, 163605, 163586],
            "decode_input_ids": list(DECODE_INPUT_IDS),
            "fixed_decode_inputs_prevent_cascade": True,
            "real_native_vllm_model": True,
        }
        with torch.inference_mode():
            image_inputs = builder.synthetic_processed_input(profile.tag, "image")
            image_embeddings = model.embed_multimodal(**image_inputs)
            if not isinstance(image_embeddings, list) or len(image_embeddings) != 1:
                raise AssertionError("unexpected real image embedding result")
            image_embedding = image_embeddings[0]
            if image_embedding.shape != (1, 32) or not torch.isfinite(image_embedding).all():
                raise AssertionError("invalid real image embedding")
            tensors["image_embedding"] = image_embedding.detach().cpu().contiguous()
            if profile.name == "kimi-k26":
                video_inputs = builder.synthetic_processed_input(profile.tag, "video")
                video_embeddings = model.embed_multimodal(**video_inputs)
                if not isinstance(video_embeddings, list) or len(video_embeddings) != 1:
                    raise AssertionError("unexpected real video embedding result")
                video_embedding = video_embeddings[0]
                if video_embedding.shape != (1, 32) or not torch.isfinite(video_embedding).all():
                    raise AssertionError("invalid real video embedding")
                tensors["video_embedding"] = video_embedding.detach().cpu().contiguous()

            input_ids = torch.tensor(metadata["input_ids"], dtype=torch.int64)
            positions = torch.arange(input_ids.numel(), dtype=torch.int64)
            inputs_embeds = model.language_model.embed_input_ids(input_ids).clone()
            inputs_embeds[1] = image_embedding[0]
            if profile.name == "kimi-k26":
                context = builder._cpu_attention_context(model, vllm_config, input_ids.numel())
                with context:
                    hidden = model(
                        input_ids=input_ids, positions=positions,
                        intermediate_tensors=None, inputs_embeds=inputs_embeds,
                    )
                prefill_evidence = {"kind": "native CPU MLA prefill", "sequence_length": 3}
            else:
                attn_metadata, slots, prefill_evidence = builder._make_k3_prefill_context(
                    model, input_ids.numel(), vllm_config,
                )
                with set_forward_context(
                    attn_metadata, vllm_config, num_tokens=input_ids.numel(), slot_mapping=slots,
                ):
                    hidden = model(
                        input_ids=input_ids, positions=positions,
                        intermediate_tensors=None, inputs_embeds=inputs_embeds,
                    )
            logits = model.compute_logits(hidden)
            if hidden.shape != (3, 32) or logits.shape != (3, 163840):
                raise AssertionError(f"unexpected prefill shapes: {hidden.shape}/{logits.shape}")
            if not torch.isfinite(hidden).all() or not torch.isfinite(logits).all():
                raise AssertionError("nonfinite prefill hidden/logits")
            tensors["prefill_hidden"] = hidden.detach().cpu().contiguous()
            tensors["prefill_logits"] = logits.detach().cpu().contiguous()

            if profile.name == "kimi-k26":
                from vllm.model_executor.models.kimi_k25_cpu_mla import KimiCPUMLAImpl
                from vllm.v1.attention.backends.mla.cpu_mla import CPUMLAImpl

                # The frozen direct fixture helper covers native prefill only.
                # Reuse HTTP's real tiny FP32 decode implementation for its two
                # continued decode calls; no output or sampler is substituted.
                CPUMLAImpl.forward_mqa = KimiCPUMLAImpl.forward_mqa
                metadata["decode_kernel"] = (
                    "vllm.model_executor.models.kimi_k25_cpu_mla."
                    "KimiCPUMLAImpl.forward_mqa"
                )

            for decode_index, input_id in enumerate(DECODE_INPUT_IDS):
                position = input_ids.numel() + decode_index
                if profile.name == "kimi-k26":
                    decode_metadata, decode_slots = _k26_decode_context(model, position, vllm_config)
                    decode_evidence = {"kind": "continued native K2.6 MLA decode"}
                else:
                    decode_metadata, decode_slots, decode_evidence = builder._make_k3_decode_context(
                        model, position, vllm_config,
                    )
                decode_input = torch.tensor([input_id], dtype=torch.int64)
                decode_position = torch.tensor([position], dtype=torch.int64)
                with set_forward_context(
                    decode_metadata, vllm_config, num_tokens=1, slot_mapping=decode_slots,
                ):
                    decode_hidden = model(
                        input_ids=decode_input, positions=decode_position,
                        intermediate_tensors=None, inputs_embeds=None,
                    )
                decode_logits = model.compute_logits(decode_hidden)
                if decode_hidden.shape != (1, 32) or decode_logits.shape != (1, 163840):
                    raise AssertionError("unexpected decode hidden/logits shape")
                if not torch.isfinite(decode_hidden).all() or not torch.isfinite(decode_logits).all():
                    raise AssertionError("nonfinite decode hidden/logits")
                tensors[f"decode{decode_index}_hidden"] = decode_hidden.detach().cpu().contiguous()
                tensors[f"decode{decode_index}_logits"] = decode_logits.detach().cpu().contiguous()
                metadata[f"decode{decode_index}_evidence"] = decode_evidence

        tensors["input_ids"] = input_ids
        tensors["decode_input_ids"] = torch.tensor(DECODE_INPUT_IDS, dtype=torch.int64)
        save_file(tensors, str(raw_path), metadata={"format": "pt"})
        metadata.update({
            "status": "PASS", "execution_counts": dict(counters),
            "prefill_evidence": prefill_evidence,
            "tensor_sha256": {name: builder.tensor_sha256(value) for name, value in tensors.items()},
            "raw_sha256": sha256(raw_path), "runtime": builder._runtime_versions(),
        })
        metadata_path.write_bytes(canonical_json(metadata))
    finally:
        for handle in handles:
            handle.remove()
        cleanup_dist_env_and_memory()
        if init_file is not None:
            init_file.unlink(missing_ok=True)


def _comparison(torch, native, mixed, label: str) -> dict:
    if native.shape != mixed.shape or native.dtype != mixed.dtype:
        raise AssertionError(f"shape/dtype mismatch for {label}: {native.shape}/{mixed.shape}")
    error = float((native.to(torch.float64) - mixed.to(torch.float64)).abs().max().item())
    torch.testing.assert_close(mixed, native, rtol=RTOL, atol=ATOL, msg=label)
    return {
        "label": label, "shape": list(native.shape), "dtype": str(native.dtype),
        "rtol": RTOL, "atol": ATOL, "max_abs_error": error,
        "bitwise_equal": torch.equal(native, mixed), "allclose": True,
    }


def compare(profile_name: str, run_dir: Path) -> dict:
    import torch
    from safetensors import safe_open

    profile = PROFILES[profile_name]
    build_path = profile.output / "build-manifest.json"
    build = json.loads(build_path.read_text())
    order = build["weight_transform"]["hidden_permutation"]
    index = torch.tensor(order, dtype=torch.long)
    inverse = torch.empty_like(index)
    inverse[index] = torch.arange(len(order), dtype=torch.long)
    paths = {mode: run_dir / mode / "tensors.safetensors" for mode in ("native", "mixed")}
    values = {}
    for mode, path in paths.items():
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            values[mode] = {name: handle.get_tensor(name) for name in handle.keys()}
    if set(values["native"]) != set(values["mixed"]):
        raise AssertionError("native/permuted capture tensor keys differ")
    comparisons = {"residual_hidden": {}, "logits": {}, "top_k": {}, "input_ids": {}}
    for name in sorted(values["native"]):
        native = values["native"][name]
        mixed = values["mixed"][name]
        if name in {"input_ids", "decode_input_ids"}:
            if not torch.equal(native, mixed):
                raise AssertionError(f"fixed input IDs differ: {name}")
            comparisons["input_ids"][name] = {"exact": True, "values": native.tolist()}
        elif name.endswith("_hidden") or name.endswith("_embedding"):
            restored = torch.index_select(mixed, -1, inverse)
            comparisons["residual_hidden"][name] = _comparison(
                torch, native, restored, name + " restored to native residual basis",
            )
        elif name.endswith("_logits"):
            comparisons["logits"][name] = _comparison(torch, native, mixed, name)
            native_values, native_ids = torch.topk(native, TOP_K, dim=-1)
            mixed_values, mixed_ids = torch.topk(mixed, TOP_K, dim=-1)
            ids_equal = torch.equal(native_ids, mixed_ids)
            values_record = _comparison(torch, native_values, mixed_values, name + " top-k values")
            comparisons["top_k"][name] = {
                "k": TOP_K, "token_ids_exact": ids_equal,
                "native_token_ids": native_ids.tolist(), "mixed_token_ids": mixed_ids.tolist(),
                "native_argmax_per_row": native_ids[..., 0].tolist(),
                "mixed_argmax_per_row": mixed_ids[..., 0].tolist(),
                "values": values_record,
            }
            if not ids_equal:
                raise AssertionError(f"top-k token IDs differ: {name}: {comparisons['top_k'][name]}")
        else:
            raise AssertionError(f"unclassified capture tensor: {name}")
    return {
        "format": "nine-model-p4-kimi-http-direct-weight-parity-v1", "status": "PASS",
        "profile": profile.name, "build_manifest": str(build_path),
        "build_manifest_sha256": sha256(build_path),
        "native_weights_sha256": build["weight_transform"]["source_model_sha256"],
        "mixed_weights_sha256": build["weight_transform"]["mixed_model_sha256"],
        "hidden_permutation": order,
        "comparison_policy": {
            "hidden_rtol": RTOL, "hidden_atol": ATOL,
            "logits_rtol": RTOL, "logits_atol": ATOL,
            "top_k": TOP_K, "top_k_token_ids_exact": True,
            "fixed_decode_input_ids": list(DECODE_INPUT_IDS),
            "autoregressive_http_parity_deferred": True,
        },
        "comparisons": comparisons,
        "raw_sha256": {mode: sha256(path) for mode, path in paths.items()},
        "capture_sha256": {
            mode: sha256(run_dir / mode / "capture.json") for mode in ("native", "mixed")
        },
        "source_files_sha256": source_hashes(),
        "native_report_sha256": build["native_report_sha256"],
        "native_review_sha256": build["native_review_sha256"],
    }


def run(profile_name: str, attempt: int) -> dict:
    profile = PROFILES[profile_name]
    build = verify_build(profile)
    run_dir = large_profile_output(profile) / "direct" / f"attempt{attempt}"
    if run_dir.exists():
        raise FileExistsError("direct attempt is immutable")
    run_dir.mkdir(parents=True)
    report_path = run_dir / "report.json"
    report = {
        "format": "nine-model-p4-kimi-http-direct-weight-parity-v1", "status": "RUNNING",
        "profile": profile.name, "attempt": attempt, "run_dir": str(run_dir),
        "build_manifest_sha256": sha256(profile.output / "build-manifest.json"),
        "source_files_sha256": source_hashes(), "worker_source_files": worker_source_evidence(),
    }
    report_path.write_bytes(canonical_json(report))
    try:
        if not all(item["matches_global_freeze"] for item in report["worker_source_files"]):
            raise AssertionError("direct run worker bytes differ from global freeze")
        for mode in ("native", "mixed"):
            mode_dir = run_dir / mode
            mode_dir.mkdir()
            _, environment = service_command(build, profile, mode, "xgrammar", 0)
            command = [
                sys.executable, str(ROOT / "scripts/verify_p4_kimi_http_weights.py"),
                "capture", "--profile", profile.name, "--mode", mode,
                "--output-dir", str(mode_dir),
            ]
            log_path = run_dir / f"{mode}.log"
            with log_path.open("wb") as log:
                completed = subprocess.run(
                    command, cwd=ROOT, env=environment, stdout=log,
                    stderr=subprocess.STDOUT, timeout=600, check=False,
                )
            report[f"{mode}_command"] = command
            report[f"{mode}_returncode"] = completed.returncode
            report[f"{mode}_log_sha256"] = sha256(log_path)
            if completed.returncode != 0:
                raise RuntimeError(f"direct {mode} capture failed; see {log_path}")
        result = compare(profile.name, run_dir)
        result.update({
            "attempt": attempt, "run_dir": str(run_dir),
            "native_command": report["native_command"], "mixed_command": report["mixed_command"],
            "native_returncode": report["native_returncode"], "mixed_returncode": report["mixed_returncode"],
            "native_log_sha256": report["native_log_sha256"], "mixed_log_sha256": report["mixed_log_sha256"],
            "worker_source_files": report["worker_source_files"],
        })
        report = result
    except Exception as error:
        report["status"] = "FAIL"
        report["error"] = {
            "type": f"{type(error).__module__}.{type(error).__name__}",
            "message": str(error), "traceback": traceback.format_exc(),
        }
    report_path.write_bytes(canonical_json(report))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "capture", "compare"))
    parser.add_argument("--profile", choices=(*PROFILES, "all"), required=True)
    parser.add_argument("--mode", choices=("native", "mixed"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--attempt", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "capture":
        if args.profile == "all" or args.mode is None or args.output_dir is None:
            parser.error("capture requires one profile, mode, and output-dir")
        capture(args.profile, args.mode, args.output_dir)
        return 0
    if args.command == "compare":
        if args.profile == "all" or args.run_dir is None:
            parser.error("compare requires one profile and run-dir")
        result = compare(args.profile, args.run_dir)
        print(json.dumps({"profile": args.profile, "status": result["status"]}))
        return 0
    profiles = list(PROFILES) if args.profile == "all" else [args.profile]
    failed = False
    for profile in profiles:
        result = run(profile, args.attempt)
        failed |= result["status"] != "PASS"
        print(json.dumps({
            "profile": profile, "status": result["status"],
            "report": str(Path(result["run_dir"]) / "report.json"),
        }), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
