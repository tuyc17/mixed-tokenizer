#!/usr/bin/env python3
"""Validation for the scoped native tiny Kimi fixture artifacts (unittest only)."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import unittest
from pathlib import Path

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_p4_kimi_fixtures as builder


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_finite_tree(test: unittest.TestCase, value) -> None:
    if isinstance(value, dict):
        for child in value.values():
            assert_finite_tree(test, child)
    elif isinstance(value, list):
        for child in value:
            assert_finite_tree(test, child)
    elif isinstance(value, float):
        test.assertTrue(value == value and abs(value) != float("inf"))


class TinyConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = {
            profile: load_json(builder.source_dir(profile) / "config.json")
            for profile in builder.PROFILES
        }
        cls.tiny = {
            profile: builder.tiny_config(profile, cls.native[profile])
            for profile in builder.PROFILES
        }

    def test_saved_configs_match_deterministic_transform(self):
        for profile in builder.PROFILES:
            with self.subTest(profile=profile):
                self.assertEqual(load_json(builder.output_dir(profile) / "config.json"), self.tiny[profile])

    def test_native_model_identity_and_vision_architecture(self):
        expected = {
            "kimi26": ("kimi_k25", "KimiK25ForConditionalGeneration", "patchmerger"),
            "kimi3": ("kimi_k3", "KimiK3ForConditionalGeneration", "patchmergerv2"),
        }
        for profile, (model_type, architecture, projector) in expected.items():
            with self.subTest(profile=profile):
                config = self.tiny[profile]
                self.assertEqual(config["model_type"], model_type)
                self.assertEqual(config["architectures"], [architecture])
                self.assertEqual(config["vision_config"]["mm_projector_type"], projector)
                for key in ("patch_size", "merge_kernel_size", "temporal_patch_size"):
                    if key in self.native[profile]["vision_config"]:
                        self.assertEqual(config["vision_config"][key], self.native[profile]["vision_config"][key])

    def test_k26_dense_then_real_moe(self):
        text = self.tiny["kimi26"]["text_config"]
        self.assertEqual(text["num_hidden_layers"], 2)
        self.assertEqual(text["first_k_dense_replace"], 1)
        self.assertEqual(text["moe_layer_freq"], 1)
        self.assertEqual(text["n_routed_experts"], 4)
        self.assertEqual(text["num_experts_per_tok"], 2)
        self.assertEqual(text["n_shared_experts"], 1)
        self.assertEqual(text["hidden_size"], 32)
        self.assertEqual(text["vocab_size"], 163840)

    def test_k3_exact_three_kda_then_one_full_attention(self):
        text = self.tiny["kimi3"]["text_config"]
        linear = text["linear_attn_config"]
        self.assertEqual(text["num_hidden_layers"], 4)
        self.assertEqual(linear["kda_layers"], [1, 2, 3])
        self.assertEqual(linear["full_attn_layers"], [4])
        self.assertEqual(linear["num_heads"], 2)
        self.assertEqual(linear["head_dim"], 16)
        self.assertEqual(text["attn_res_block_size"], 4)
        self.assertEqual(text["hidden_act"], self.native["kimi3"]["text_config"]["hidden_act"])
        self.assertEqual(text["hidden_act"], "situ")

    def test_k3_latent_moe_and_attention_residuals_preserved(self):
        text = self.tiny["kimi3"]["text_config"]
        native = self.native["kimi3"]["text_config"]
        self.assertEqual(text["num_experts"], 4)
        self.assertEqual(text["num_experts_per_token"], 2)
        self.assertEqual(text["num_shared_experts"], 2)
        self.assertEqual(text["routed_expert_hidden_size"], 16)
        self.assertEqual(text["first_k_dense_replace"], 1)
        for key in ("use_latent_moe", "moe_latent_dim", "scoring_func", "routed_scaling_factor"):
            if key in native:
                self.assertEqual(text[key], native[key], key)

    def test_full_vocab_float32_and_no_quantization_config(self):
        def walk(value):
            if isinstance(value, dict):
                self.assertNotIn("quantization_config", value)
                for child in value.values():
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        for profile, config in self.tiny.items():
            with self.subTest(profile=profile):
                walk(config)
                self.assertEqual(config["text_config"]["vocab_size"], 163840)
                self.assertEqual(config["dtype"], "float32")
                self.assertEqual(config["text_config"]["dtype"], "float32")

    def test_synthetic_processed_tensors_are_deterministic(self):
        for profile in builder.PROFILES:
            for modality in builder.PROFILES[profile]["modalities"]:
                with self.subTest(profile=profile, modality=modality):
                    first = builder.synthetic_processed_input(profile, modality)
                    second = builder.synthetic_processed_input(profile, modality)
                    self.assertEqual(builder.tensor_sha256(first["pixel_values"]), builder.tensor_sha256(second["pixel_values"]))
                    self.assertTrue((first["grid_thws"] == second["grid_thws"]).all())
                    self.assertEqual(first["pixel_values"].shape[-2:], (14, 14))


class MaterialAndWeightTests(unittest.TestCase):
    def test_all_copied_materials_are_byte_identical(self):
        for profile, spec in builder.PROFILES.items():
            destination = builder.output_dir(profile)
            for name in spec["tokenizer_files"] + spec["model_files"]:
                with self.subTest(profile=profile, name=name):
                    self.assertEqual((builder.source_dir(profile) / name).read_bytes(), (destination / name).read_bytes())
            for name in spec["processor_files"]:
                with self.subTest(profile=profile, name=name):
                    self.assertEqual((builder.extras_dir(profile) / name).read_bytes(), (destination / name).read_bytes())

    def test_real_native_tokenizers_preserve_ids_and_vocab(self):
        for profile in builder.PROFILES:
            with self.subTest(profile=profile):
                evidence = builder.verify_tokenizer(profile, builder.output_dir(profile))
                self.assertEqual(evidence["status"], "PASS")
                self.assertEqual(evidence["vocab_size"], 163840)
                self.assertEqual(evidence["len_tokenizer"], 163840)
                self.assertEqual(evidence["special_ids"]["163605"], "<|media_pad|>")
                self.assertEqual(evidence["samples"][2]["input_ids"], [163605])

    def test_manifest_covers_every_file_and_hash(self):
        for profile in builder.PROFILES:
            destination = builder.output_dir(profile)
            manifest = load_json(destination / "manifest.json")
            listed = {entry["path"]: entry for entry in manifest["files"]}
            expected = {path.name for path in destination.iterdir() if path.is_file() and path.name != "manifest.json"}
            with self.subTest(profile=profile):
                self.assertEqual(set(listed), expected)
                self.assertEqual(manifest["file_count"], len(expected))
                for name, entry in listed.items():
                    path = destination / name
                    self.assertEqual(entry["bytes"], path.stat().st_size)
                    self.assertEqual(entry["sha256"], digest(path))

    def test_canonical_safetensors_layout(self):
        for profile in builder.PROFILES:
            path = builder.output_dir(profile) / "model.safetensors"
            with path.open("rb") as handle:
                header_size = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_size))
                payload_start = 8 + header_size
                cursor = 0
                names = [name for name in header if name != "__metadata__"]
                self.assertEqual(names, sorted(names))
                for name in names:
                    entry = header[name]
                    self.assertEqual(entry["dtype"], "F32")
                    self.assertEqual(entry["data_offsets"][0], cursor)
                    start, end = entry["data_offsets"]
                    expected = 4
                    for dimension in entry["shape"]:
                        expected *= dimension
                    self.assertEqual(end - start, expected)
                    cursor = end
                self.assertEqual(path.stat().st_size, payload_start + cursor)

    def test_saved_weights_are_finite_float32_with_full_embeddings(self):
        for profile in builder.PROFILES:
            path = builder.output_dir(profile) / "model.safetensors"
            smoke = load_json(builder.output_dir(profile) / "smoke.json")
            with safe_open(path, framework="pt", device="cpu") as weights:
                keys = list(weights.keys())
                self.assertEqual(len(keys), smoke["parameter_tensors"])
                embedding = "language_model.model.embed_tokens.weight"
                self.assertIn(embedding, keys)
                self.assertEqual(list(weights.get_slice(embedding).get_shape()), [163840, 32])
                for key in keys:
                    tensor = weights.get_tensor(key)
                    self.assertEqual(str(tensor.dtype), "torch.float32", key)
                    self.assertTrue(tensor.isfinite().all().item(), key)

    def test_k3_tensor_tree_has_three_kda_then_one_mla(self):
        with safe_open(builder.output_dir("kimi3") / "model.safetensors", framework="pt", device="cpu") as weights:
            keys = set(weights.keys())
            for index in range(3):
                prefix = f"language_model.model.layers.{index}.self_attn."
                self.assertIn(prefix + "in_proj_qkvgfab.weight", keys)
                self.assertIn(prefix + "f_b_proj.weight", keys)
                self.assertNotIn(prefix + "kv_b_proj.weight", keys)
            full = "language_model.model.layers.3.self_attn."
            self.assertIn(full + "kv_b_proj.weight", keys)
            self.assertIn(full + "fused_qkv_a_g_proj.weight", keys)
            self.assertNotIn(full + "in_proj_qkvgfab.weight", keys)
            for index in (1, 2, 3):
                prefix = f"language_model.model.layers.{index}.block_sparse_moe."
                self.assertIn(prefix + "routed_expert_up_proj.weight", keys)
                self.assertIn(prefix + "routed_expert_down_proj.weight", keys)
                self.assertIn(prefix + "experts.routed_experts.w13_weight", keys)


class NativeSmokeEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.smoke = {profile: load_json(builder.output_dir(profile) / "smoke.json") for profile in builder.PROFILES}

    def test_k26_real_image_video_full_forward_and_moe(self):
        smoke = self.smoke["kimi26"]
        self.assertEqual(smoke["status"], "PASS")
        self.assertEqual(smoke["missing_parameters"], [])
        self.assertEqual(smoke["unexpected_weights"], [])
        self.assertEqual(smoke["loaded_parameter_tensors"], smoke["parameter_tensors"])
        for modality, patches in (("image", 4), ("video", 8)):
            with self.subTest(modality=modality):
                result = smoke["modalities"][modality]
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["embedding"]["shape"], [1, 32])
                self.assertEqual(result["hidden"]["shape"], [3, 32])
                self.assertEqual(result["logits"]["shape"], [3, 163840])
                self.assertEqual(result["processed_inputs"]["pixel_values"]["shape"], [patches, 3, 14, 14])
                self.assertEqual(result["execution_counts"], {
                    "vision_tower": 1, "mm_projector": 1, "decoder_attention": 2,
                    "moe_gate": 1, "moe_experts": 1,
                })
                self.assertTrue(result["embedding"]["finite"])
                self.assertTrue(result["hidden"]["finite"])
                self.assertTrue(result["logits"]["finite"])

    def test_k3_real_native_prefill_moe_text_logits_and_image(self):
        smoke = self.smoke["kimi3"]
        self.assertEqual(smoke["status"], "PASS")
        self.assertEqual(smoke["missing_parameters"], [])
        self.assertEqual(smoke["unexpected_weights"], [])
        self.assertEqual(smoke["loaded_parameter_tensors"], smoke["parameter_tensors"])
        image = smoke["modalities"]["image"]
        self.assertEqual(image["status"], "PASS")
        self.assertEqual(image["embedding"]["shape"], [1, 32])
        self.assertTrue(image["embedding"]["finite"])
        self.assertEqual(image["execution_counts"]["vision_tower"], 1)
        self.assertEqual(image["execution_counts"]["mm_projector"], 1)
        construction = smoke["construction"]
        self.assertTrue(construction["native_cpu_stream_event_path"])
        self.assertEqual(construction["cuda_placeholders"], "none")
        self.assertFalse(construction["serialization_only_moe"])
        self.assertFalse(construction["serialization_only_execution_backend"])
        self.assertEqual(construction["unmodified_constructor"], {"status": "PASS"})
        forward = smoke["native_forward"]
        self.assertEqual(forward["status"], "PASS")
        self.assertFalse(forward["attempted_on_serialization_only_model"])
        self.assertTrue(forward["counts_as_forward_pass"])
        self.assertTrue(forward["valid_execution_metadata"])
        self.assertEqual(forward["input_modality"], "text-only")
        self.assertIsNone(smoke["next_non_situ_blocker"])
        self.assertEqual(smoke["full_forward"]["hidden"]["shape"], [3, 32])
        self.assertEqual(smoke["full_forward"]["logits"]["shape"], [3, 163840])
        self.assertTrue(smoke["full_forward"]["hidden"]["finite"])
        self.assertTrue(smoke["full_forward"]["logits"]["finite"])
        self.assertEqual(smoke["full_forward"]["execution_counts"], {
            "vision_tower": 1, "mm_projector": 1, "decoder_attention": 4,
            "moe_gate": 3, "moe_experts": 3,
        })
        metadata = forward["execution_metadata"]
        self.assertEqual(metadata["kda_layers"], 3)
        self.assertEqual(metadata["mla_layers"], 1)
        kinds = [layer["kind"] for layer in metadata["layers"].values()]
        self.assertEqual(kinds.count("KDA"), 3)
        self.assertEqual(kinds.count("MLA"), 1)
        for layer in metadata["layers"].values():
            if layer["kind"] == "MLA":
                self.assertEqual(layer["prefill_backend"], "CPUSDPAMLAPrefillBackend")
                self.assertEqual(layer["slot_mapping"], [0, 1, 2])
        generation = smoke["generation"]
        self.assertEqual(generation["status"], "PASS")
        self.assertEqual(generation["decode_tokens"], 2)
        self.assertEqual(len(generation["steps"]), 2)
        self.assertEqual(len(generation["generated_token_ids"]), 2)
        self.assertTrue(generation["cache_reused_from_prefill"])
        self.assertTrue(forward["same_request_decode_pass"])
        for index, step in enumerate(generation["steps"]):
            self.assertEqual(step["decode_index"], index)
            self.assertEqual(step["position"], 3 + index)
            self.assertEqual(step["hidden"]["shape"], [1, 32])
            self.assertEqual(step["logits"]["shape"], [1, 163840])
            self.assertTrue(step["hidden"]["finite"])
            self.assertTrue(step["logits"]["finite"])
            self.assertEqual(step["execution_counts_delta"], {
                "vision_tower": 0, "mm_projector": 0, "decoder_attention": 4,
                "moe_gate": 3, "moe_experts": 3,
            })
            metadata = step["execution_metadata"]
            self.assertEqual(metadata["sequence_length"], 4 + index)
            self.assertEqual(metadata["kda_layers"], 3)
            self.assertEqual(metadata["mla_layers"], 1)
            before = metadata["cache_sha256_before"]
            after = metadata["cache_sha256_after"]
            self.assertEqual(set(before), set(after))
            self.assertEqual(len(before), 4)
            for name in before:
                if before[name]["kind"] == "KDA":
                    self.assertEqual(len(before[name]["sha256"]), 2)
                    self.assertNotEqual(before[name]["sha256"], after[name]["sha256"])
                else:
                    self.assertNotEqual(before[name]["sha256"], after[name]["sha256"])
        reference = generation["monolithic_reference"]
        self.assertEqual(reference["status"], "PASS")
        self.assertEqual(reference["sequence_length"], 5)
        self.assertEqual(reference["input_token_ids"], [163584, 22931, 163586, *generation["generated_token_ids"]])
        self.assertTrue(reference["selected_token_ids_reproduced"])
        self.assertEqual(reference["selected_token_ids"], generation["generated_token_ids"])
        self.assertEqual(reference["execution_counts_delta"], {
            "vision_tower": 0, "mm_projector": 0, "decoder_attention": 4,
            "moe_gate": 3, "moe_experts": 3,
        })
        self.assertEqual(len(reference["comparisons"]["decode"]), 2)
        self.assertEqual(reference["comparison_counts"], {
            "hidden_or_logits_tensors": 6, "final_cache_tensors": 7,
        })
        for comparison in reference["comparisons"]["decode"]:
            self.assertLessEqual(comparison["hidden"]["max_abs_error"], 2e-5)
            self.assertLessEqual(comparison["logits"]["max_abs_error"], 2e-5)
        all_comparisons = [reference["comparisons"]["prefill"], *reference["comparisons"]["decode"]]
        for item in all_comparisons:
            for kind in ("hidden", "logits"):
                comparison = item[kind]
                self.assertEqual(comparison["dtype"], "torch.float32")
                self.assertEqual(comparison["comparison_count"], 1)
                self.assertEqual(comparison["rtol"], 2e-4)
                self.assertEqual(comparison["atol"], 2e-5)
                self.assertEqual(comparison["numel"], 96 if kind == "hidden" and item is reference["comparisons"]["prefill"] else (32 if kind == "hidden" else (491520 if item is reference["comparisons"]["prefill"] else 163840)))
                self.assertNotIn("actual_sha256", comparison)
                self.assertIn("split_sha256", comparison)
                self.assertIn("monolithic_sha256", comparison)
        split_sources = [smoke["full_forward"], *generation["steps"]]
        monolithic_sources = [
            reference["monolithic_tensor_sha256"]["prefill"],
            *reference["monolithic_tensor_sha256"]["decode"],
        ]
        self.assertEqual(len(split_sources), len(all_comparisons))
        for split, monolithic, item in zip(split_sources, monolithic_sources, all_comparisons, strict=True):
            for kind in ("hidden", "logits"):
                self.assertEqual(item[kind]["split_sha256"], split[kind]["sha256"])
                self.assertEqual(item[kind]["monolithic_sha256"], monolithic[kind])
        self.assertEqual(len(reference["final_cache_comparisons"]), 4)
        for cache in reference["final_cache_comparisons"].values():
            self.assertTrue(cache["allclose"])
            self.assertGreaterEqual(len(cache["tensors"]), 1)
            for tensor in cache["tensors"]:
                self.assertLessEqual(tensor["max_abs_error"], 2e-5)
                self.assertEqual(tensor["dtype"], "torch.float32")
                self.assertEqual(tensor["rtol"], 2e-4)
                self.assertEqual(tensor["atol"], 2e-5)
                self.assertEqual(
                    tensor["numel"],
                    [288, 512][tensor["index"]] if len(cache["tensors"]) == 2 else 384,
                )
        self.assertNotEqual(generation["generated_token_ids"], [0, 0])
        self.assertTrue(reference["at_least_one_reference_id_nonzero"])
        self.assertEqual(reference["reference_token_id_sources"], [
            {"decode_index": 0, "monolithic_position": 2},
            {"decode_index": 1, "monolithic_position": 3},
        ])
        report = load_json(builder.REPORT)
        interrupted = report["v5_interrupted_unverified"]
        self.assertTrue(interrupted["excluded_from_authoritative_pass"])
        self.assertEqual(
            interrupted["sha256"],
            "1209f4594a7e9884633ebab87c9009b01d994d54f7321bcfb7e8f81a99ba5056",
        )
        self.assertFalse(interrupted["original_path_present"])
        self.assertFalse(Path(interrupted["original_interrupted_path"]).exists())
        self.assertTrue(Path(interrupted["invalid_harness_path"]).is_file())
        self.assertTrue(Path(interrupted["archive_path"]).is_file())
        self.assertEqual(interrupted["invalid_harness_sha256"], interrupted["sha256"])
        self.assertEqual(interrupted["archive_sha256"], interrupted["sha256"])
        self.assertEqual(digest(Path(interrupted["invalid_harness_path"])), interrupted["sha256"])
        self.assertEqual(digest(Path(interrupted["archive_path"])), interrupted["sha256"])
        closeout = report["independent_code_review_closeout"]
        self.assertEqual(closeout["review_overall_before_v7"], "CHANGES_REQUIRED")
        self.assertEqual([item["status"] for item in closeout["findings"]], ["CLOSED_IN_V7"] * 2)
        self.assertFalse(closeout["numerical_claims_changed"])
        self.assertFalse(closeout["cache_comparison_code_changed"])

    def test_situ_config_weight_layout_and_exact_backend_rejections(self):
        analysis = self.smoke["kimi3"]["situ_analysis"]
        self.assertEqual(analysis["activation"], "situ")
        self.assertEqual(analysis["activation_situ_beta"], 4.0)
        self.assertEqual(analysis["activation_situ_linear_beta"], 25.0)
        self.assertIsNone(analysis["swiglu_limit"])
        self.assertFalse(analysis["has_bias"])
        self.assertIsNone(analysis["expert_map"])
        self.assertFalse(analysis["apply_router_weight_on_input"])
        self.assertTrue(analysis["use_grouped_topk"])
        self.assertEqual(analysis["scoring_func"], "sigmoid")
        self.assertTrue(analysis["renormalize"])
        self.assertEqual(analysis["routed_scaling_factor"], 1.0)
        layout = analysis["weight_layout"]
        self.assertEqual(layout["w13_weight"], [4, 48, 16])
        self.assertEqual(layout["w2_weight"], [4, 16, 24])
        self.assertEqual(layout["routed_expert_down_proj.weight"], [16, 32])
        self.assertEqual(layout["routed_expert_up_proj.weight"], [32, 16])
        self.assertEqual(layout["shared_gate_up_proj.weight"], [96, 32])
        self.assertEqual(layout["shared_down_proj.weight"], [32, 48])
        reasons = {
            key.rsplit(".", 1)[-1]: value
            for key, value in analysis["backend_support"].items()
        }
        self.assertFalse(reasons["X86CPUUnquantizedExperts"]["supported"])
        self.assertIn(
            reasons["X86CPUUnquantizedExperts"]["reason"],
            {
                "kernel does not support current device cpu",
                "kernel does not support MoEActivation.SITU activation",
            },
        )
        self.assertTrue(reasons["CPUUnquantizedExperts"]["supported"])
        self.assertIsNone(reasons["CPUUnquantizedExperts"]["reason"])
        self.assertEqual(reasons["ArmCPUUnquantizedExperts"]["reason"], "kernel does not support current device cpu")
        self.assertEqual(reasons["PowerCPUUnquantizedExperts"]["reason"], "kernel does not support current device cpu")

    def test_situ_native_equation_against_independent_reference(self):
        import torch
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.activation import SituAndMul

        reference = load_json(builder.output_dir("kimi3") / "situ_reference.json")["activation"]
        inputs = torch.tensor(reference["input"], dtype=torch.float32)
        expected = torch.tensor(reference["expected_output"], dtype=torch.float64)
        with set_current_vllm_config(VllmConfig()):
            activation = SituAndMul(beta=4.0, linear_beta=25.0, compile_native=False)
        actual = activation.forward_native(inputs).to(torch.float64)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        self.assertAlmostEqual(actual[0, 0].item(), -0.010060803708558662, places=6)
        self.assertAlmostEqual(actual[1, 0].item(), -62.34869155882914, places=4)

    def test_situ_full_expert_reference_vector(self):
        import torch

        vector = load_json(builder.output_dir("kimi3") / "situ_reference.json")["expert_moe"]
        hidden = torch.tensor(vector["hidden"], dtype=torch.float64)
        w13 = torch.tensor(vector["w13"], dtype=torch.float64)
        w2 = torch.tensor(vector["w2"], dtype=torch.float64)
        ids = torch.tensor(vector["topk_ids"], dtype=torch.int64)
        weights = torch.tensor(vector["topk_weights"], dtype=torch.float64)
        output = torch.zeros(3, 4, dtype=torch.float64)
        for token in range(3):
            for slot, expert in enumerate(ids[token].tolist()):
                gate_up = hidden[token] @ w13[expert].transpose(0, 1)
                gate, up = gate_up[:3], gate_up[3:]
                activated = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
                activated = activated * 25.0 * torch.tanh(up / 25.0)
                output[token] += weights[token, slot] * (activated @ w2[expert].transpose(0, 1))
        expected = torch.tensor(vector["expected_output"], dtype=torch.float64)
        torch.testing.assert_close(output, expected, rtol=1e-10, atol=1e-12)
        self.assertAlmostEqual(output[0, 0].item(), -2.26497178570545e-05, places=12)

    def test_native_cpu_router_against_independent_reference(self):
        import torch
        from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter
        from vllm.model_executor.layers.fused_moe.router.router_factory import create_fused_moe_router

        vector = load_json(builder.output_dir("kimi3") / "situ_reference.json")["router"]
        router = create_fused_moe_router(
            top_k=2, global_num_experts=4, use_grouped_topk=True,
            num_expert_group=1, topk_group=1, renormalize=True,
            scoring_func="sigmoid", routed_scaling_factor=1.0,
            e_score_correction_bias=torch.tensor(vector["e_score_correction_bias"]),
        )
        self.assertIsInstance(router, CPURouter)
        weights, ids = router._compute_routing(
            torch.zeros(3, 4), torch.tensor(vector["router_logits"]), None
        )
        self.assertEqual(ids.tolist(), vector["expected_topk_ids"])
        torch.testing.assert_close(
            weights,
            torch.tensor(vector["expected_topk_weights"], dtype=torch.float32),
            rtol=1e-6, atol=1e-7,
        )
    def test_situ_functional_cpu_backend_reference_and_boundaries(self):
        import torch
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
            biased_moe_quant_config,
        )
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import CPUUnquantizedExperts

        vector = load_json(builder.output_dir("kimi3") / "situ_reference.json")["expert_moe"]
        config = FusedMoEConfig(
            num_experts=4, experts_per_token=2, hidden_dim=4,
            intermediate_size=3, num_local_experts=4, num_logical_experts=4,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation=MoEActivation.SITU, in_dtype=torch.float32, device="cpu",
            routing_method=RoutingMethodType.TopK, has_bias=False,
            activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
        )
        hidden = torch.tensor(vector["hidden"], dtype=torch.float32)
        w13 = torch.tensor(vector["w13"], dtype=torch.float32)
        w2 = torch.tensor(vector["w2"], dtype=torch.float32)
        ids = torch.tensor(vector["topk_ids"], dtype=torch.int32)
        weights = torch.tensor(vector["topk_weights"], dtype=torch.float32)
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        layer.w13_bias = None
        layer.w2_bias = None
        experts = CPUUnquantizedExperts(config, biased_moe_quant_config(None, None))
        experts.process_weights_after_loading(layer)
        self.assertTrue(experts._functional_situ)
        self.assertEqual(experts.isa, "vec")

        def apply(x, route_ids, route_weights, **overrides):
            output = torch.full((x.shape[0], 4), float("nan"), dtype=torch.float32)
            experts.apply(
                output=output, hidden_states=x, w1=layer.w13_weight,
                w2=layer.w2_weight, topk_weights=route_weights, topk_ids=route_ids,
                activation=MoEActivation.SITU, global_num_experts=4,
                expert_map=overrides.get("expert_map"),
                a1q_scale=overrides.get("a1q_scale"), a2_scale=None,
                workspace13=torch.empty(0), workspace2=torch.empty(0),
                expert_tokens_meta=None,
                apply_router_weight_on_input=overrides.get("on_input", False),
            )
            return output

        output = apply(hidden, ids, weights)
        expected = torch.tensor(vector["expected_output"], dtype=torch.float32)
        torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)
        empty = apply(hidden[:0], ids[:0], weights[:0])
        self.assertEqual(empty.shape, (0, 4))
        duplicate_ids = torch.zeros_like(ids)
        duplicate = apply(hidden, duplicate_ids, weights)
        manual = torch.zeros(3, 4)
        for token in range(3):
            for slot in range(2):
                gate_up = hidden[token] @ w13[0].t()
                gate, up = gate_up[:3], gate_up[3:]
                activated = 4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)
                activated = activated * 25.0 * torch.tanh(up / 25.0)
                manual[token] += weights[token, slot] * (activated @ w2[0].t())
        torch.testing.assert_close(duplicate, manual, rtol=2e-5, atol=2e-6)
        with self.assertRaisesRegex(NotImplementedError, "apply_router_weight_on_input=False"):
            apply(hidden, ids, weights, on_input=True)
        with self.assertRaisesRegex(NotImplementedError, "expert maps"):
            apply(hidden, ids, weights, expert_map=torch.arange(4))
        with self.assertRaisesRegex(NotImplementedError, "quantization scales"):
            apply(hidden, ids, weights, a1q_scale=torch.ones(1))

    def test_situ_functional_cpu_selection_fail_closed(self):
        import dataclasses
        import torch
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig, FusedMoEParallelConfig, RoutingMethodType,
        )
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUUnquantizedExperts, X86CPUUnquantizedExperts,
        )
        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEActivationFormat,
        )

        def config(**changes):
            values = dict(
                num_experts=4, experts_per_token=2, hidden_dim=4,
                intermediate_size=3, num_local_experts=4, num_logical_experts=4,
                moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
                activation=MoEActivation.SITU, in_dtype=torch.float32, device="cpu",
                routing_method=RoutingMethodType.TopK, has_bias=False,
                activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
            )
            values.update(changes)
            return FusedMoEConfig(**values)

        supported, reason = CPUUnquantizedExperts.is_supported_config(
            CPUUnquantizedExperts, config(), None, None,
            FusedMoEActivationFormat.Standard,
        )
        self.assertTrue(supported, reason)
        cases = [
            (dict(in_dtype=torch.bfloat16), "float32"),
            (dict(activation_situ_beta=None), "activation_situ_beta"),
            (dict(activation_situ_beta=0.0), "activation_situ_beta"),
            (dict(activation_situ_beta=float("nan")), "activation_situ_beta"),
            (dict(activation_situ_linear_beta=0.0), "activation_situ_linear_beta"),
            (dict(activation_situ_linear_beta=float("inf")), "activation_situ_linear_beta"),
            (dict(has_bias=True), "has_bias=False"),
            (dict(swiglu_limit=7.0), "SwiGLU"),
            (dict(num_local_experts=3), "all experts"),
        ]
        for changes, message in cases:
            with self.subTest(changes=changes):
                supported, reason = CPUUnquantizedExperts.is_supported_config(
                    CPUUnquantizedExperts, config(**changes), None, None,
                    FusedMoEActivationFormat.Standard,
                )
                self.assertFalse(supported)
                self.assertIn(message, reason)
        ep = dataclasses.replace(
            FusedMoEParallelConfig.make_no_parallel(), use_ep=True
        )
        supported, reason = CPUUnquantizedExperts.is_supported_config(
            CPUUnquantizedExperts, config(moe_parallel_config=ep), None, None,
            FusedMoEActivationFormat.Standard,
        )
        self.assertFalse(supported)
        self.assertIn("expert parallelism", reason)
        self.assertFalse(X86CPUUnquantizedExperts._supports_activation(MoEActivation.SITU))
    def test_no_quantization_compatibility_or_mock_claim(self):
        for profile, smoke in self.smoke.items():
            with self.subTest(profile=profile):
                self.assertFalse(smoke["quantization_compatible"])
                self.assertEqual(smoke["runtime"]["device"], "cpu")
                self.assertEqual(smoke["runtime"]["VLLM_TARGET_DEVICE"], "cpu")
        report = load_json(builder.REPORT)
        self.assertEqual(report["format"], "nine-model-p4-kimi-fixtures-v7")
        disclosure = report["failure_history_reconstruction_disclosure"]
        self.assertTrue(disclosure["reconstructed"])
        self.assertFalse(disclosure["original_bytes_available"])
        self.assertIsNone(disclosure["original_v3_sha256"])
        failure = report["failure_history"][4]
        self.assertIn("tensor a (32)", failure["error"]["message"])
        self.assertIn("tensor b (0)", failure["error"]["message"])
        self.assertTrue(failure["error"]["traceback_reconstructed"])
        self.assertEqual(report["profiles"], {"kimi26": "PASS", "kimi3": "PASS"})
        self.assertEqual(report["status"], "PASS")
        self.assertTrue(report["no_network"])
        self.assertFalse(report["full_weights_used"])
        self.assertFalse(report["http_tested"])
        self.assertFalse(report["quantization_compatibility_claimed"])


class KimiCPUEagerReferenceTests(unittest.TestCase):
    def test_comparison_hashes_use_independent_split_and_monolithic_bytes(self):
        import torch

        split = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
        monolithic = torch.tensor([[1.25, 1.75, 3.5]], dtype=torch.float32)
        record = builder._comparison_record(
            split, monolithic, "independent provenance test", rtol=0.0, atol=1.0
        )

        def independent_tensor_hash(tensor):
            raw = tensor.detach().cpu().contiguous().numpy().tobytes(order="C")
            return hashlib.sha256(raw).hexdigest()

        split_hash = independent_tensor_hash(split)
        monolithic_hash = independent_tensor_hash(monolithic)
        self.assertNotEqual(split_hash, monolithic_hash)
        self.assertEqual(record["split_sha256"], split_hash)
        self.assertEqual(record["monolithic_sha256"], monolithic_hash)
        self.assertNotEqual(record["split_sha256"], monolithic_hash)
        self.assertNotEqual(record["monolithic_sha256"], split_hash)
        self.assertNotIn("actual_sha256", record)

    def test_token_selection_dispatches_full_1d_and_last_2d_row(self):
        import torch

        one_dimensional = torch.full((builder.VOCAB_SIZE,), -1.0)
        one_dimensional[17] = 3.0
        self.assertEqual(builder._select_next_token_id(one_dimensional), 17)
        two_dimensional = torch.full((3, builder.VOCAB_SIZE), -1.0)
        two_dimensional[0, 9] = 100.0
        two_dimensional[-1, 23] = 4.0
        self.assertEqual(builder._select_next_token_id(two_dimensional), 23)
        for invalid in (
            torch.tensor(1.0), torch.empty(0, builder.VOCAB_SIZE),
            torch.empty(1, 1, builder.VOCAB_SIZE), torch.empty(2, 3),
        ):
            with self.subTest(shape=tuple(invalid.shape)):
                with self.assertRaises(ValueError):
                    builder._select_next_token_id(invalid)

    def test_attn_res_cpu_matches_independent_reference_and_empty_blocks(self):
        import math
        import torch
        from vllm.models.kimi_k3.nvidia.ops.attn_res import attn_res

        prefix_values = [[0.25, -0.5, 1.0, 0.75], [-0.3, 0.8, -1.2, 0.4]]
        delta_values = [[0.1, 0.2, -0.4, 0.3], [0.5, -0.25, 0.1, -0.7]]
        block_values = [
            [[0.2, -0.1, 0.4, 0.9], [0.0, 0.0, 0.0, 0.0]],
            [[-0.8, 0.3, 0.2, -0.4], [0.0, 0.0, 0.0, 0.0]],
        ]
        norm_weight = [0.8, 1.1, 0.9, 1.3]
        qk_weight = [0.5, -0.7, 1.2, 0.25]
        output_weight = [1.0, 0.9, 1.2, 0.75]
        eps, output_eps = 1e-6, 2e-6
        expected_output = []
        expected_blocks = [list(map(list, row)) for row in block_values]
        for token in range(2):
            updated = [prefix_values[token][d] + delta_values[token][d] for d in range(4)]
            expected_blocks[token][1] = updated
            sources = [expected_blocks[token][0], updated, updated]
            logits = []
            for source in sources:
                rstd = 1.0 / math.sqrt(sum(x * x for x in source) / 4.0 + eps)
                logits.append(sum(source[d] * norm_weight[d] * qk_weight[d] for d in range(4)) * rstd)
            maximum = max(logits)
            scores = [math.exp(value - maximum) for value in logits]
            denominator = sum(scores)
            scores = [value / denominator for value in scores]
            mixed = [sum(scores[s] * sources[s][d] for s in range(3)) for d in range(4)]
            rstd = 1.0 / math.sqrt(sum(x * x for x in mixed) / 4.0 + output_eps)
            expected_output.append([mixed[d] * rstd * output_weight[d] for d in range(4)])

        prefix = torch.tensor(prefix_values, dtype=torch.float32)
        delta = torch.tensor(delta_values, dtype=torch.float32)
        blocks = torch.tensor(block_values, dtype=torch.float32)
        actual = attn_res(
            prefix, delta, blocks, torch.tensor(norm_weight), torch.tensor(qk_weight),
            torch.tensor(output_weight), 2, 1, eps, output_eps,
        )
        expected = torch.tensor(expected_output, dtype=torch.float64)
        torch.testing.assert_close(actual.to(torch.float64), expected, rtol=2e-6, atol=2e-6)
        expected_prefix = torch.tensor(prefix_values) + torch.tensor(delta_values)
        torch.testing.assert_close(prefix, expected_prefix, rtol=0, atol=0)
        expected_blocks_tensor = torch.tensor(block_values)
        expected_blocks_tensor[:, 1] = expected_prefix
        torch.testing.assert_close(blocks, expected_blocks_tensor, rtol=0, atol=0)

        empty_prefix = torch.tensor(prefix_values, dtype=torch.float32)
        empty_blocks = blocks.clone()
        empty = attn_res(
            empty_prefix, None, empty_blocks, torch.tensor(norm_weight),
            torch.tensor(qk_weight), None, 0, -1, eps, output_eps,
        )
        self.assertIs(torch.allclose(empty, empty_prefix, rtol=0, atol=0), True)
        torch.testing.assert_close(empty_blocks, blocks, rtol=0, atol=0)

    def test_kda_recurrence_matches_independent_float64_math(self):
        import math
        import torch
        from vllm.models.kimi_k3.nvidia.kda import _kda_cpu_recurrence

        generator = torch.Generator().manual_seed(731)
        shape = (3, 2, 3)
        tensors = [
            (torch.randn(shape, generator=generator) * 0.4).to(torch.float32)
            for _ in range(4)
        ]
        q, k, v, raw_g = tensors
        raw_beta = torch.randn((3, 2), generator=generator) * 0.3
        A_log = torch.tensor([-1.2, -0.7], dtype=torch.float32)
        dt_bias = torch.tensor(
            [[0.1, -0.2, 0.05], [-0.15, 0.25, 0.3]], dtype=torch.float32
        )
        raw_g[0, 0, 0] = 30.0  # Exercise the native softplus threshold.

        for lower_bound in (-5.0, None):
            with self.subTest(lower_bound=lower_bound):
                actual, final_state = _kda_cpu_recurrence(
                    q, k, v, raw_g, raw_beta, A_log, dt_bias,
                    lower_bound, shape[-1] ** -0.5,
                )
                qn = [[[0.0] * 3 for _ in range(2)] for _ in range(3)]
                kn = [[[0.0] * 3 for _ in range(2)] for _ in range(3)]
                for t in range(3):
                    for h in range(2):
                        q_scale = 1.0 / math.sqrt(sum(float(q[t, h, d]) ** 2 for d in range(3)) + 1e-6)
                        k_scale = 1.0 / math.sqrt(sum(float(k[t, h, d]) ** 2 for d in range(3)) + 1e-6)
                        for d in range(3):
                            qn[t][h][d] = float(q[t, h, d]) * q_scale
                            kn[t][h][d] = float(k[t, h, d]) * k_scale
                state = [[[0.0] * 3 for _ in range(3)] for _ in range(2)]
                expected = [[[0.0] * 3 for _ in range(2)] for _ in range(3)]
                for t in range(3):
                    gates = [[0.0] * 3 for _ in range(2)]
                    for h in range(2):
                        a = math.exp(float(A_log[h]))
                        for d in range(3):
                            biased = float(raw_g[t, h, d]) + float(dt_bias[h, d])
                            if lower_bound is not None:
                                gates[h][d] = lower_bound / (1.0 + math.exp(-a * biased))
                            else:
                                softplus = biased if biased > 20.0 else math.log1p(math.exp(biased))
                                gates[h][d] = -a * softplus
                    for h in range(2):
                        for value_dim in range(3):
                            for key_dim in range(3):
                                state[h][value_dim][key_dim] *= math.exp(gates[h][key_dim])
                    for h in range(2):
                        beta = 1.0 / (1.0 + math.exp(-float(raw_beta[t, h])))
                        for value_dim in range(3):
                            delta = float(v[t, h, value_dim]) - sum(
                                state[h][value_dim][key_dim] * kn[t][h][key_dim]
                                for key_dim in range(3)
                            )
                            delta *= beta
                            for key_dim in range(3):
                                state[h][value_dim][key_dim] += delta * kn[t][h][key_dim]
                            expected[t][h][value_dim] = sum(
                                state[h][value_dim][key_dim] * qn[t][h][key_dim]
                                for key_dim in range(3)
                            ) * shape[-1] ** -0.5
                torch.testing.assert_close(
                    actual.to(torch.float64), torch.tensor(expected, dtype=torch.float64),
                    rtol=2e-5, atol=2e-6,
                )
                torch.testing.assert_close(
                    final_state.to(torch.float64), torch.tensor(state, dtype=torch.float64),
                    rtol=2e-5, atol=2e-6,
                )
        empty, zero_state = _kda_cpu_recurrence(
            q[:0], k[:0], v[:0], raw_g[:0], raw_beta[:0],
            A_log, dt_bias, -5.0, shape[-1] ** -0.5,
        )
        self.assertEqual(empty.shape, (0, 2, 3))
        self.assertEqual(zero_state.count_nonzero().item(), 0)
        with self.assertRaisesRegex(NotImplementedError, "float32"):
            _kda_cpu_recurrence(
                q.bfloat16(), k, v, raw_g, raw_beta, A_log, dt_bias,
                -5.0, shape[-1] ** -0.5,
            )


    def test_mla_two_decode_steps_match_independent_scalar_reference(self):
        import math
        import torch
        from types import SimpleNamespace
        from vllm.models.kimi_k3.nvidia.mla import MultiHeadLatentAttention

        layer = MultiHeadLatentAttention.__new__(MultiHeadLatentAttention)
        object.__setattr__(layer, "dcp_world_size", 1)
        object.__setattr__(layer, "kv_lora_rank", 3)
        object.__setattr__(layer, "qk_rope_head_dim", 2)
        object.__setattr__(layer, "kv_cache_dtype", "auto")
        object.__setattr__(layer, "scale", 0.375)
        generator = torch.Generator().manual_seed(4119)
        cache = torch.randn((1, 8, 1, 5), generator=generator) * 0.4
        object.__setattr__(layer, "kv_cache", cache)
        original_cache = cache.clone()
        queries = torch.randn((2, 2, 5), generator=generator) * 0.3

        for decode_index in range(2):
            position = 2 + decode_index
            if decode_index:
                # The second step must read the first decode token's persisted
                # latent, not a freshly zeroed or replaced cache.
                cache[0, position, 0] = torch.tensor([0.3, -0.2, 0.7, 0.1, -0.4])
                original_cache[0, position, 0] = cache[0, position, 0]
            metadata = SimpleNamespace(
                num_reqs=1, num_decodes=1, num_decode_tokens=1,
                num_prefills=0, num_actual_tokens=1,
                decode=SimpleNamespace(
                    seq_lens=torch.tensor([position + 1], dtype=torch.int32),
                    block_table=torch.tensor([[0]], dtype=torch.int32),
                    dcp_tot_seq_lens=None,
                ),
            )
            actual = layer._forward_decode_cpu(
                queries[decode_index : decode_index + 1],
                metadata, torch.tensor([position], dtype=torch.int64),
            )
            expected = [[0.0] * 3 for _ in range(2)]
            for head in range(2):
                scores = []
                for sequence_index in range(position + 1):
                    score = sum(
                        float(queries[decode_index, head, d])
                        * float(cache[0, sequence_index, 0, d])
                        for d in range(5)
                    ) * 0.375
                    scores.append(score)
                maximum = max(scores)
                exponentials = [math.exp(value - maximum) for value in scores]
                denominator = sum(exponentials)
                for value_dim in range(3):
                    expected[head][value_dim] = sum(
                        exponentials[sequence_index] / denominator
                        * float(cache[0, sequence_index, 0, value_dim])
                        for sequence_index in range(position + 1)
                    )
            torch.testing.assert_close(
                actual[0].to(torch.float64),
                torch.tensor(expected, dtype=torch.float64),
                rtol=2e-6, atol=2e-6,
            )
            torch.testing.assert_close(cache, original_cache, rtol=0, atol=0)

    def test_kda_two_decode_tokens_match_independent_state_reference(self):
        import math
        import torch
        from vllm.models.kimi_k3.nvidia.kda import _kda_cpu_recurrence

        generator = torch.Generator().manual_seed(9917)
        shape = (2, 2, 3)
        q, k, v, raw_g = [
            (torch.randn(shape, generator=generator) * 0.35).to(torch.float32)
            for _ in range(4)
        ]
        raw_beta = torch.randn((2, 2), generator=generator) * 0.4
        A_log = torch.tensor([-1.1, -0.6], dtype=torch.float32)
        dt_bias = torch.tensor(
            [[0.1, -0.2, 0.05], [-0.15, 0.25, 0.3]], dtype=torch.float32
        )
        output0, state0 = _kda_cpu_recurrence(
            q[:1], k[:1], v[:1], raw_g[:1], raw_beta[:1],
            A_log, dt_bias, -5.0, 3 ** -0.5,
        )
        state0_before = state0.clone()
        output1, state1 = _kda_cpu_recurrence(
            q[1:], k[1:], v[1:], raw_g[1:], raw_beta[1:],
            A_log, dt_bias, -5.0, 3 ** -0.5, initial_state=state0,
        )
        torch.testing.assert_close(state0, state0_before, rtol=0, atol=0)
        self.assertGreater(state0.abs().sum().item(), 0.0)
        self.assertFalse(torch.equal(state0, state1))

        state = [[[0.0] * 3 for _ in range(3)] for _ in range(2)]
        expected = []
        for token in range(2):
            token_output = [[0.0] * 3 for _ in range(2)]
            for head in range(2):
                q_scale = 1.0 / math.sqrt(
                    sum(float(q[token, head, d]) ** 2 for d in range(3)) + 1e-6
                )
                k_scale = 1.0 / math.sqrt(
                    sum(float(k[token, head, d]) ** 2 for d in range(3)) + 1e-6
                )
                qn = [float(q[token, head, d]) * q_scale for d in range(3)]
                kn = [float(k[token, head, d]) * k_scale for d in range(3)]
                gates = []
                for d in range(3):
                    biased = float(raw_g[token, head, d]) + float(dt_bias[head, d])
                    gates.append(-5.0 / (1.0 + math.exp(-math.exp(float(A_log[head])) * biased)))
                for value_dim in range(3):
                    for key_dim in range(3):
                        state[head][value_dim][key_dim] *= math.exp(gates[key_dim])
                beta = 1.0 / (1.0 + math.exp(-float(raw_beta[token, head])))
                for value_dim in range(3):
                    delta = float(v[token, head, value_dim]) - sum(
                        state[head][value_dim][key_dim] * kn[key_dim]
                        for key_dim in range(3)
                    )
                    delta *= beta
                    for key_dim in range(3):
                        state[head][value_dim][key_dim] += delta * kn[key_dim]
                    token_output[head][value_dim] = sum(
                        state[head][value_dim][key_dim] * qn[key_dim]
                        for key_dim in range(3)
                    ) * 3 ** -0.5
            expected.append(token_output)
        expected = torch.tensor(expected, dtype=torch.float64)
        torch.testing.assert_close(
            output0[0].to(torch.float64), expected[0], rtol=2e-5, atol=2e-6
        )
        torch.testing.assert_close(
            output1[0].to(torch.float64), expected[1], rtol=2e-5, atol=2e-6
        )
        torch.testing.assert_close(
            state1.to(torch.float64), torch.tensor(state, dtype=torch.float64),
            rtol=2e-5, atol=2e-6,
        )


if __name__ == "__main__":
    unittest.main()