"""Unittest coverage for the scoped P4 Qwen native fixture builder."""
from __future__ import annotations

import copy
import json
import unittest

from scripts import build_p4_qwen_fixtures as fixture


class P4QwenFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.sources = {name: fixture.load_source(profile)[0] for name, profile in fixture.PROFILES.items()}
        cls.configs = {name: fixture.make_tiny_config(source) for name, source in cls.sources.items()}

    def test_01_pinned_sources_and_revisions(self) -> None:
        self.assertEqual(set(fixture.PROFILES), {"qwen36-27b", "qwen38-27b-current"})
        expected = {
            "qwen36-27b": ("Qwen/Qwen3.6-27B", "1cda14dd71a3f47115850eb790f416f165da1cb5"),
            "qwen38-27b-current": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0"),
        }
        for name, profile in fixture.PROFILES.items():
            with self.subTest(profile=name):
                self.assertEqual((profile.model_id, profile.revision), expected[name])
                self.assertFalse((fixture.source_dir(profile) / "model.safetensors").exists())
                manifest = json.loads((fixture.source_dir(profile) / "material_manifest.json").read_text())
                self.assertFalse(manifest["weights_downloaded"])

    def test_02_native_hybrid_mrope_and_vision_are_preserved(self) -> None:
        for name, config in self.configs.items():
            with self.subTest(profile=name):
                text, vision = config["text_config"], config["vision_config"]
                self.assertEqual(config["model_type"], "qwen3_5")
                self.assertEqual(config["architectures"], ["Qwen3_5ForConditionalGeneration"])
                self.assertFalse(config["language_model_only"])
                self.assertEqual(text["layer_types"], ["linear_attention"] * 3 + ["full_attention"])
                self.assertEqual(text["num_hidden_layers"], 4)
                self.assertEqual(text["vocab_size"], 248320)
                self.assertEqual(text["rope_parameters"]["mrope_section"], [2, 1, 1])
                self.assertTrue(text["rope_parameters"]["mrope_interleaved"])
                self.assertEqual(text["head_dim"], 32)
                self.assertEqual((text["linear_key_head_dim"], text["linear_value_head_dim"]), (64, 64))
                self.assertEqual(vision["depth"], 2)
                self.assertEqual(vision["out_hidden_size"], text["hidden_size"])
                self.assertEqual(vision["spatial_merge_size"], 2)
                self.assertEqual(vision["num_position_embeddings"], 2304)
                self.assertEqual(config["image_token_id"], 248056)
                self.assertEqual(config["video_token_id"], 248057)

    def test_03_architecture_aliases_are_rejected(self) -> None:
        source = self.sources["qwen36-27b"]
        attention_only = copy.deepcopy(source)
        attention_only["text_config"]["layer_types"] = ["full_attention"] * 64
        with self.assertRaisesRegex(ValueError, "three GDN"):
            fixture.make_tiny_config(attention_only)
        wrong_class = copy.deepcopy(source)
        wrong_class["architectures"] = ["Qwen3_5ForCausalLM"]
        with self.assertRaisesRegex(ValueError, "native multimodal"):
            fixture.make_tiny_config(wrong_class)
        text_only = copy.deepcopy(source)
        text_only["language_model_only"] = True
        with self.assertRaisesRegex(ValueError, "vision route"):
            fixture.make_tiny_config(text_only)

    def test_04_synthetic_image_and_video_inputs_are_valid_and_deterministic(self) -> None:
        import torch
        for name, config in self.configs.items():
            with self.subTest(profile=name):
                first = fixture.synthetic_inputs(config)
                second = fixture.synthetic_inputs(config)
                self.assertEqual(set(first), {"image", "video"})
                for modality, grid, patches, embeddings in (
                    ("image", [1, 2, 2], 4, 1), ("video", [2, 2, 2], 8, 2)):
                    item = first[modality]
                    self.assertTrue(torch.equal(item["pixel_values"], second[modality]["pixel_values"]))
                    self.assertTrue(torch.isfinite(item["pixel_values"]).all())
                    self.assertEqual(item["grid_thw"].tolist(), [grid])
                    self.assertEqual(item["pixel_values"].shape, (patches, 1536))
                    self.assertEqual(item["embedding_count"], embeddings)
                    token_id = config[f"{modality}_token_id"]
                    self.assertEqual((item["input_ids"] == token_id).sum().item(), embeddings)
                    expected_length = embeddings + 4 + (1 if modality == "video" else 0)
                    self.assertEqual(len(item["input_ids"]), expected_length)
                    self.assertEqual(item["input_ids"].shape, item["mm_token_type_ids"].shape)

    def test_05_saved_files_match_sha256_manifests(self) -> None:
        for name, profile in fixture.PROFILES.items():
            with self.subTest(profile=name):
                result = fixture.verify_fixture(profile)
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(result["file_count"], 8)
                manifest = json.loads((fixture.output_dir(profile) / "sha256_manifest.json").read_text())
                self.assertGreater(result["tensor_count"], 40)
                self.assertEqual(manifest["model_config"]["layer_types"], fixture.LAYER_TYPES)
                self.assertFalse(manifest["source_weights_downloaded"])

    def test_06_original_tokenizer_bytes_and_ids_survive(self) -> None:
        from transformers import AutoTokenizer
        for name, profile in fixture.PROFILES.items():
            with self.subTest(profile=name):
                source, destination = fixture.source_dir(profile), fixture.output_dir(profile)
                for filename in fixture.TOKENIZER_FILES:
                    self.assertEqual(fixture.sha256_file(source / filename), fixture.sha256_file(destination / filename))
                source_tok = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
                fixture_tok = AutoTokenizer.from_pretrained(destination, local_files_only=True, trust_remote_code=False)
                self.assertEqual(len(source_tok), len(fixture_tok))
                self.assertEqual(fixture_tok.convert_tokens_to_ids("<|image_pad|>"), 248056)
                self.assertEqual(fixture_tok.convert_tokens_to_ids("<|video_pad|>"), 248057)
                self.assertEqual(fixture_tok.convert_tokens_to_ids("<|endoftext|>"), 248044)

    def test_07_real_two_model_smoke_evidence(self) -> None:
        for name, profile in fixture.PROFILES.items():
            with self.subTest(profile=name):
                report = json.loads((fixture.output_dir(profile) / "native_smoke.json").read_text())
                self.assertEqual(report["status"], "PASS", report.get("traceback"))
                self.assertFalse(report["llm_http_attempted"])
                self.assertEqual(report["vllm_native"]["class"],
                    "vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration")
                for modality, embedding_count in (("image", 1), ("video", 2)):
                    hf = report["hf_native_forward"]["modalities"][modality]
                    native = report["vllm_native"]["modalities"][modality]
                    self.assertEqual(sum(value for key, value in hf["execution_counts"].items() if key.startswith("gdn_")), 3)
                    self.assertEqual(hf["execution_counts"]["full_attention_3"], 1)
                    self.assertEqual(hf["execution_counts"]["mrope"], 1)
                    self.assertEqual(native["embedding_shape"], [embedding_count, 64])
                    self.assertTrue(native["embedding_finite"])
                    self.assertEqual(native["vision_execution_counts"]["projector"], 1)
                    self.assertEqual(native["vision_execution_counts"]["visual"], 1)
                    self.assertEqual(sum(value for key, value in native["vllm_forward_execution_counts"].items() if key.startswith("gdn_")), 3)
                    self.assertEqual(native["vllm_forward_execution_counts"]["full_attention_3"], 1)
                    self.assertTrue(native["vllm_hidden_finite"])


if __name__ == "__main__":
    unittest.main()
