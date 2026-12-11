"""Scoped verification for the native DeepSeek-V4.1 tiny fixture.

Run with unittest, not pytest. Native full text/logits, real-cache continuation,
vision/embed_multimodal, independent naive math references, and stream-free
sequential helpers are exercised directly. Historical blockers stay in v1/v2.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["VLLM_TARGET_DEVICE"] = "cpu"
sys.dont_write_bytecode = True

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_p4_deepseek_fixture as fixture


class DeepseekFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = fixture.OUTPUT
        cls.build = fixture.build_fixture()
        cls.config = cls.build["config"]
        cls.source_config = json.loads((fixture.SOURCE / "config.json").read_text())

    def test_01_native_architecture_and_shrink_invariants(self):
        source = self.source_config
        tiny = self.config
        self.assertEqual(tiny["architectures"], ["DeepseekV41ForCausalLM"])
        self.assertEqual(tiny["model_type"], "deepseek_v41")
        self.assertNotIn("quantization_config", tiny)
        self.assertEqual(tiny["dtype"], "float32")
        text = tiny["text_config"]
        old = source["text_config"]
        self.assertEqual((text["vocab_size"], old["vocab_size"]), (129280, 129280))
        self.assertEqual((text["num_hidden_layers"], old["num_hidden_layers"]), (6, 40))
        self.assertEqual((text["hidden_size"], old["hidden_size"]), (64, 5120))
        self.assertEqual((text["num_attention_heads"], old["num_attention_heads"]), (4, 64))
        self.assertEqual((text["n_routed_experts"], old["n_routed_experts"]), (4, 384))
        self.assertEqual(text["compress_ratios"], [0, 0, 2, 2, 1, 1])
        self.assertEqual(text["kv_source_layer_ids"], [2, 4])
        self.assertEqual(text["index_source_layer_ids"], [2, 4, 5])
        self.assertEqual(text["candidate_source_layer_id"], 4)
        self.assertIn(5, text["index_source_layer_ids"])
        self.assertEqual(text["engram_layer_ids"], [1, 3])
        self.assertEqual(text["engram_max_ngram_size"], old["engram_max_ngram_size"])
        self.assertEqual(text["engram_compressed_vocab_size"], old["engram_compressed_vocab_size"])
        self.assertTrue(all(rows < 10000 for rows in text["engram_num_embeddings"]))
        self.assertTrue(all(rows > 300000000 for rows in old["engram_num_embeddings"]))
        self.assertEqual(tiny["vision_config"]["patch_size"], 14)
        self.assertEqual(tiny["vision_config"]["downsample_ratio"], 3)
        self.assertEqual(tiny["vision_config"]["num_hidden_layers"], 2)
        self.assertEqual(tiny["vision_config"]["hidden_size"], 32)

    def test_02_all_native_weights_have_expected_shape_dtype_and_finite_data(self):
        specs = fixture.weight_specs(self.config)
        self.assertEqual(len(specs), 256)
        count = 0
        with safe_open(self.artifact / fixture.WEIGHTS_NAME, framework="pt", device="cpu") as handle:
            self.assertEqual(set(handle.keys()), set(specs))
            for name, (shape, _kind) in specs.items():
                tensor = handle.get_tensor(name)
                self.assertEqual(tensor.dtype, torch.float32, name)
                self.assertEqual(tuple(tensor.shape), shape, name)
                self.assertTrue(bool(torch.isfinite(tensor).all()), name)
                count += tensor.numel()
            self.assertFalse(torch.equal(handle.get_tensor("embed.weight")[0], handle.get_tensor("head.weight")[0]))
        self.assertEqual(count, self.build["parameter_count"])
        self.assertEqual(count, 17584588)
        self.assertFalse(any(".weight.scale" in name or "weight_scale" in name or "scale_inv" in name for name in specs))
        for layer in (1, 3):
            prefix = f"layers.{layer}.engram"
            self.assertEqual(specs[prefix + ".wkv.weight"][0], (320, 192))
            self.assertEqual(specs[prefix + ".q_weight"][0], (4, 64))
            self.assertEqual(specs[prefix + ".k_weight"][0], (4, 64))
            with safe_open(self.artifact / fixture.WEIGHTS_NAME, framework="pt", device="cpu") as handle:
                self.assertTrue(torch.equal(handle.get_tensor(prefix + ".q_weight"), torch.ones(4, 64)))
                self.assertTrue(torch.equal(handle.get_tensor(prefix + ".k_weight"), torch.ones(4, 64)))

    def test_03_original_tokenizer_is_byte_identical_and_ids_are_unchanged(self):
        for name in fixture.TOKENIZER_FILES:
            self.assertEqual((self.artifact / name).read_bytes(), (fixture.SOURCE / name).read_bytes(), name)
        tokenizer = AutoTokenizer.from_pretrained(self.artifact, local_files_only=True)
        self.assertEqual(len(tokenizer), 129280)
        self.assertEqual((tokenizer.bos_token_id, self.config["bos_token_id"]), (0, 0))
        self.assertEqual((tokenizer.eos_token_id, self.config["eos_token_id"]), (1, 1))
        self.assertEqual(tokenizer.convert_tokens_to_ids("<｜deepseek_image｜>"), 129264)
        self.assertEqual(self.config["image_token_id"], 129264)
        encoded = tokenizer.encode("native DeepSeek tokenizer", add_special_tokens=False)
        self.assertTrue(encoded)
        self.assertEqual(tokenizer.decode(encoded), "native DeepSeek tokenizer")

    def test_04_native_engram_layout_and_compressed_vocab_are_valid(self):
        layout = fixture.engram_layout(self.config)
        all_primes = []
        for index, layer in enumerate(layout["layers"]):
            flat = [prime for ngram in layer["primes"] for prime in ngram]
            all_primes.extend(flat)
            self.assertEqual(len(flat), 6)
            self.assertEqual(sum(flat), self.config["text_config"]["engram_num_embeddings"][index])
            self.assertEqual(layer["offsets"][-1] + flat[-1], sum(flat))
            self.assertTrue(all(fixture.is_prime(prime) for prime in flat))
        self.assertEqual(len(all_primes), len(set(all_primes)))
        from vllm.models.deepseek_v41.common.engram import build_compressed_token_map
        tokenizer = AutoTokenizer.from_pretrained(self.artifact, local_files_only=True)
        token_map, compressed_size = build_compressed_token_map(tokenizer)
        self.assertEqual(len(token_map), 129280)
        self.assertEqual(compressed_size, self.config["text_config"]["engram_compressed_vocab_size"])
        self.assertTrue(all(0 <= token < compressed_size for token in token_map))

    def test_05_sha256_manifest_covers_exact_artifact_file_set(self):
        manifest = json.loads((self.artifact / fixture.MANIFEST_NAME).read_text())
        expected = {entry["path"] for entry in manifest["files"]} | {fixture.MANIFEST_NAME}
        actual = {path.name for path in self.artifact.iterdir() if path.is_file()}
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 7)
        for entry in manifest["files"]:
            path = self.artifact / entry["path"]
            self.assertEqual(path.stat().st_size, entry["bytes"])
            self.assertEqual(fixture.sha256_file(path), entry["sha256"])
        self.assertEqual(manifest["files"][-1]["path"], "tokenizer_config.json")

    def test_06_rebuild_is_byte_for_byte_deterministic(self):
        with tempfile.TemporaryDirectory(prefix=".determinism-", dir=self.artifact) as directory:
            rebuilt = fixture.build_fixture(Path(directory))
            self.assertEqual(rebuilt["manifest_sha256"], self.build["manifest_sha256"])
            self.assertEqual(rebuilt["tensor_count"], self.build["tensor_count"])
            self.assertEqual(rebuilt["parameter_count"], self.build["parameter_count"])
            for entry in json.loads((self.artifact / fixture.MANIFEST_NAME).read_text())["files"]:
                name = entry["path"]
                self.assertEqual((Path(directory) / name).read_bytes(), (self.artifact / name).read_bytes(), name)

    def test_07_real_native_full_text_logits_continuation_and_multimodal(self):
        result = fixture.verify_native()
        self.assertEqual(result["parallel_mode_rejections"]["status"], "PASS")
        self.assertEqual(result["optimized_contract"]["status"], "PASS")
        self.assertTrue(result["image_span_required"])
        media = result["multimodal"]
        self.assertEqual(media["status"], "PASS")
        self.assertTrue(media["embed_multimodal_executed"])
        self.assertFalse(media["mocks_used"])
        self.assertEqual(media["forward_hook_calls"], {"vision": 2, "aligner": 2})
        self.assertEqual(media["patches_shape"], [4, 3, 14, 14])
        self.assertEqual(media["types"], [0, 1, 2, 3])
        self.assertEqual(media["merged_shape"], [4, 64])
        self.assertTrue(media["merged_finite"] and media["aligner_output_finite"])
        self.assertTrue(media["repeat_bitwise_equal"])
        self.assertEqual(media["merged_sha256"], "a58db9849b6de1b06c745941358b1c24bf66a9c6738fcd4a6b539cbb6aac5ad7")
        full = result["full_native_text_model"]
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(full["status"], "PASS")
        self.assertTrue(full["forward_executed"] and full["logits_executed"])
        self.assertFalse(full["substitute_model_used"] or full["mocks_used"])
        self.assertEqual(full["hidden_shape"], [24, 64])
        self.assertEqual(full["logits_shape"], [24, 129280])
        self.assertTrue(full["hidden_finite"] and full["logits_finite"])
        self.assertTrue(full["repeat_bitwise_equal"])
        self.assertEqual(full["hidden_sha256"], "85050f468e78f51c6f18e1656e1187660bccb2503a8ecc824d66a7906c15aec9")
        self.assertEqual(full["logits_sha256"], "6ea6eceaf187c4415bc28f78d617c5522999fe0eb6061633980fa3bc7348575b")
        self.assertEqual(full["native_parameter_coverage"]["missing"], [])
        self.assertEqual(full["native_parameter_coverage"]["named_parameters"], 183)
        self.assertLess(full["continuation_hidden_max_abs_error"], 1e-5)
        self.assertLess(full["continuation_logits_max_abs_error"], 1e-5)
        self.assertTrue(full["continuation_passed"])
        for layer in full["continuation_layer_errors"].values():
            self.assertIn(layer["topk_equal"], (True, None))
            self.assertTrue(layer["moe_topk_equal"])
        references = full["independent_naive_references"]
        self.assertEqual(set(references), {str(i) for i in range(6)})
        for layer in references.values():
            self.assertEqual(layer["attention_shape"], [24, 4, 64])
            self.assertTrue(layer["attention_finite"] and layer["o_proj_finite"])
            self.assertLess(layer["attention_max_abs_error"], 1e-5)
            self.assertLess(layer["o_proj_max_abs_error"], 1e-5)
        for index in (2, 4, 5):
            self.assertTrue(references[str(index)]["topk_exact"])
            self.assertLess(references[str(index)]["index_score_max_abs_error"], 1e-6)
        self.assertTrue(references["4"]["candidate_exact"])
        self.assertEqual(full["native_full_model_multimodal"]["sha256"], media["merged_sha256"])
        image = full["native_image_span"]
        self.assertEqual(image["status"], "PASS")
        self.assertTrue(image["continuation_passed"])
        self.assertTrue(image["merged_image_rows_exact"])
        self.assertTrue(image["text_regression_bitwise_equal"])
        self.assertLess(image["continuation_hidden_max_abs_error"], 2e-4)
        self.assertLess(image["continuation_logits_max_abs_error"], 2e-3)
        self.assertEqual(image["independent_engram_dead_hash_references"]["status"], "PASS")
        self.assertEqual(image["independent_image_aware_moe_references"]["status"], "PASS")
        self.assertGreater(
            image["independent_image_aware_moe_references"]["image_bias_changes_selected_expert_cases"], 0
        )
        self.assertEqual(image["independent_compressor_pooling_rope_references"]["status"], "PASS")
        for layer in image["independent_naive_references"].values():
            self.assertLess(layer["attention_max_abs_error"], 2e-5)
            self.assertLess(layer["o_proj_max_abs_error"], 2e-5)
        embedding = result["native_text_embedding"]
        self.assertEqual(embedding["status"], "PASS")
        self.assertFalse(embedding["mocks_used"])
        self.assertEqual(embedding["forward_hook_calls"], 2)
        self.assertEqual(embedding["output_shape"], [5, 64])
        self.assertTrue(embedding["output_finite"])
        self.assertTrue(embedding["repeat_bitwise_equal"])
        self.assertTrue(embedding["exact_fixture_weight_gather"])
        self.assertEqual(embedding["output_sha256"], "56779ce50d7cab5c761d961f88982300c7836faa13f27a8e8a1d3144d9e48ee3")

    def test_08_v3_report_preserves_history_and_functional_scope(self):
        report = json.loads(fixture.REPORT.read_text())
        self.assertEqual(report["schema_version"], 3)
        self.assertEqual(report["overall_status"], "PASS")
        self.assertEqual(report["deterministic_build"]["weight_count"], 256)
        self.assertEqual(report["deterministic_build"]["parameter_count"], 17584588)
        self.assertEqual(report["native_verification"]["multimodal"]["status"], "PASS")
        self.assertEqual(report["native_verification"]["full_native_text_model"]["status"], "PASS")
        self.assertEqual(report["native_verification"]["native_text_embedding"]["status"], "PASS")
        self.assertFalse(report["claims"]["quantization_compatibility"])
        self.assertFalse(report["claims"]["production_gpu_kernels"])
        self.assertFalse(report["claims"]["model_quality"])
        self.assertEqual([entry["version"] for entry in report["previous_reports"]], ["v1", "v2"])
        self.assertIn("cpu_functional.py", report["shared_diff"]["new_file"])
        self.assertIn("cpu_attention_forward", report["shared_diff"]["new_file_diff"])
        self.assertIn("cpu_functional", report["shared_diff"]["tracked_diff"])
        for version in ("v1", "v2"):
            self.assertTrue((fixture.REPORT.parent / f"deepseek-fixture-{version}.json").is_file())

    def test_09_sparse_and_attention_independent_naive_references(self):
        from vllm.models.deepseek_v41.cpu_functional import cpu_attention_with_sink, cpu_sparse_topk
        generator = torch.Generator().manual_seed(1907)
        q = torch.randn((9, 2, 8), generator=generator)
        k = torch.randn((12, 8), generator=generator)
        weights = torch.rand((9, 2), generator=generator)
        positions = torch.arange(9)
        arguments = dict(
            compress_ratio=2, topk_tokens=4, candidate_topk_blocks=2,
            candidate_block_size=2, candidate_write=True,
        )
        actual = cpu_sparse_topk(q, k, weights, positions, **arguments)
        expected = fixture._naive_sparse_reference(
            q, k, weights, positions, 2, 4, 2, 2, True, None,
        )
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(torch.equal(actual[2], expected[2]))
        finite = torch.isfinite(expected[1])
        self.assertTrue(torch.equal(finite, torch.isfinite(actual[1])))
        self.assertTrue(torch.allclose(actual[1][finite], expected[1][finite], atol=1e-6, rtol=1e-6))
        consumer_args = dict(arguments)
        consumer_args["candidate_write"] = False
        consumer_args["candidate_blocks"] = actual[2]
        consumer = cpu_sparse_topk(q, k, weights, positions, **consumer_args)
        consumer_expected = fixture._naive_sparse_reference(
            q, k, weights, positions, 2, 4, 2, 2, False, actual[2],
        )
        self.assertTrue(torch.equal(consumer[0], consumer_expected[0]))
        self.assertTrue(torch.equal(consumer[2], consumer_expected[2]))

        n_tokens, n_heads, head_dim = 7, 3, 8
        q = torch.randn((n_tokens, n_heads, head_dim), generator=generator)
        raw = torch.randn((n_tokens, head_dim), generator=generator)
        compressed = torch.randn((4, head_dim), generator=generator)
        sink = torch.randn(n_heads, generator=generator)
        topk = torch.full((n_tokens, 4), -1, dtype=torch.int32)
        actual_attention = torch.zeros_like(q)
        for n in range(n_tokens):
            count = min(4, (n + 1) // 2)
            topk[n, :count] = torch.arange(count, dtype=torch.int32)
            keys = [compressed[j] for j in topk[n].tolist() if j >= 0]
            keys += [raw[j] for j in range(max(0, n - 2), n + 1)]
            actual_attention[n] = cpu_attention_with_sink(q[n], torch.stack(keys), sink, 0.25)
        naive_attention = fixture._naive_attention_reference(
            q, raw, compressed, topk, sink, 3, 0.25,
        )
        self.assertEqual(tuple(actual_attention.shape), (7, 3, 8))
        self.assertTrue(torch.isfinite(actual_attention).all())
        self.assertTrue(torch.allclose(actual_attention, naive_attention, atol=1e-6, rtol=1e-6))

    def test_10_real_vllm_stream_free_sequential_helpers_ignore_events(self):
        from vllm.utils.multi_stream_utils import execute_in_parallel, maybe_execute_in_parallel
        order = []
        def call(name, value):
            order.append(name)
            return value
        default, auxiliary = execute_in_parallel(
            lambda: call("default", 3), [lambda: call("aux0", 5), lambda: call("aux1", 7)],
            None, [None, None], aux_streams=None, enable=True,
        )
        self.assertEqual((default, auxiliary), (3, [5, 7]))
        self.assertEqual(order, ["default", "aux0", "aux1"])
        order.clear()
        first, second = maybe_execute_in_parallel(
            lambda: call("first", 11), lambda: call("second", 13),
            None, None, aux_stream=None,
        )
        self.assertEqual((first, second), (11, 13))
        self.assertEqual(order, ["first", "second"])

    def test_11_lightweight_parallel_rejections_cover_every_public_entry(self):
        result = fixture._parallel_rejection_checks()
        self.assertEqual(result["status"], "PASS")
        self.assertTrue(result["no_engram"])
        self.assertEqual(set(result["modes"]), {
            "TP", "PP", "DP", "DP_LOCAL", "EP", "PCP", "DCP", "SP",
        })
        for mode in result["modes"].values():
            self.assertEqual(set(mode["entries"]), {
                "initialization_no_engram", "attention", "o_proj",
                "moe_direct_routed_experts",
            })
            for entry in mode["entries"].values():
                self.assertEqual(entry["status"], "PASS")
                self.assertEqual(entry["exception_type"], "NotImplementedError")

    def test_12_interrupted_v4_and_historical_reports_are_preserved(self):
        expected = {
            "deepseek-fixture-v1.json": "f4d19403b3b4befb0e79672c4becca23e77cc0d291134e54850c48ff819363f0",
            "deepseek-fixture-v2.json": "8e75f535400190768f17629c818cf20ffa72e8568ecdef7e60ea04e592bec8f1",
            "deepseek-fixture-v3.json": "ee20a73f937097fdaf0f28c5700a85e7ae2c987bb5fd3fb095dd1b7912f9f379",
            "deepseek-fixture-v4.json": "44d4f756fb75b320b4617aa39d9d13cf0e1db2022043fdd3b36f31465b4f68d2",
            "deepseek-fixture-v4-interrupted-unbound.json": "44d4f756fb75b320b4617aa39d9d13cf0e1db2022043fdd3b36f31465b4f68d2",
        }
        for name, sha256 in expected.items():
            self.assertEqual(fixture.sha256_file(fixture.REPORT.parent / name), sha256)


if __name__ == "__main__":
    unittest.main(verbosity=2)