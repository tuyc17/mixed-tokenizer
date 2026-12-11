from __future__ import annotations

import json
import unittest
from pathlib import Path

from audit_nine_model_p0 import ARCHITECTURES, MATERIALS, MULTIMODAL, ORIGINAL_NINE
from download_pinned_processor_materials import validate_file_list
from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import load_reference


class NineModelP0AuditTest(unittest.TestCase):
    def test_scope_is_exactly_original_nine(self) -> None:
        self.assertEqual(len(ORIGINAL_NINE), 9)
        self.assertEqual(set(ORIGINAL_NINE), set(ARCHITECTURES))
        self.assertNotIn("smolvlm2-256m-instruct", ORIGINAL_NINE)

    def test_modality_scope(self) -> None:
        self.assertEqual(len(MULTIMODAL), 6)
        self.assertEqual(
            {name for name, modes in MULTIMODAL.items() if "video" in modes},
            {"qwen36-27b", "qwen38-27b-current", "kimi-k26", "minimax-m3"},
        )
        self.assertEqual(
            {name for name, modes in MULTIMODAL.items() if modes == ("image",)},
            {"kimi-k3", "deepseek-v41-flash"},
        )

    def test_architecture_and_vision_config_match_materials(self) -> None:
        for name in ORIGINAL_NINE:
            with self.subTest(profile=name):
                profile = PROFILES[name]
                config = json.loads(
                    (MATERIALS / profile.material_dir / "config.json").read_text()
                )
                self.assertEqual(config["architectures"], [ARCHITECTURES[name][1]])
                self.assertEqual("vision_config" in config, name in MULTIMODAL)

    def test_manifests_do_not_contain_weights(self) -> None:
        weight_suffixes = (".safetensors", ".bin", ".pt", ".pth")
        for name in ORIGINAL_NINE:
            with self.subTest(profile=name):
                profile = PROFILES[name]
                manifest = json.loads(
                    (MATERIALS / profile.material_dir / "material_manifest.json").read_text()
                )
                self.assertIs(manifest["weights_downloaded"], False)
                self.assertFalse(
                    [item for item in manifest["files"] if item["path"].endswith(weight_suffixes)]
                )

    def test_download_allow_list_rejects_weights_and_path_escape(self) -> None:
        self.assertEqual(
            validate_file_list(["preprocessor_config.json", "nested/video.json"]),
            ("preprocessor_config.json", "nested/video.json"),
        )
        for value in ("model.safetensors", "../config.json", "/etc/passwd", "weights.bin"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_file_list([value])

    def test_all_reviewed_tokenizers_load_with_hash_verification(self) -> None:
        for name in ORIGINAL_NINE:
            with self.subTest(profile=name):
                profile = PROFILES[name]
                reference = load_reference(MATERIALS / profile.material_dir, profile)
                self.assertEqual(reference.vocab_size, profile.model_vocab_size)
                self.assertEqual(reference.profile_name, name)


if __name__ == "__main__":
    unittest.main()