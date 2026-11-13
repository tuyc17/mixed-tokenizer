"""T02 random-model artifact checks; engine execution is a separate test.

These tests retain the full production vocabulary but only instantiate one
small attention layer.  A Transformers forward validates checkpoint structure;
it must not be reported as a vLLM or 27B inference result.
"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from mixed_tokenizer.reference import SOURCE_SHA256
from mixed_tokenizer.tiny_model import (
    DEFAULT_SEED,
    FORMAT,
    HEAD_DIM,
    HIDDEN_SIZE,
    LEGACY_FORMAT,
    MAX_POSITIONS,
    VOCAB_SIZE,
    build_tiny_model,
    make_config,
    tensor_shapes,
    verify_tiny_model,
)


class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source_dir = Path(os.environ["MIXED_TOKENIZER_SOURCE_DIR"])
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.directory = Path(cls.temporary.name) / "model"
        cls.build = build_tiny_model(cls.source_dir, cls.directory)

    def test_config_is_single_full_attention_and_complete_id_space(self):
        original = json.loads((self.source_dir / "config.json").read_bytes())
        config = make_config(original)
        self.assertEqual(config["architectures"], ["Qwen3_5ForCausalLM"])
        self.assertEqual(config["model_type"], "qwen3_5_text")
        self.assertEqual(config["layer_types"], ["full_attention"])
        self.assertEqual(config["num_hidden_layers"], 1)
        self.assertEqual(config["vocab_size"], 248320)
        self.assertEqual(config["head_dim"], 32)
        self.assertEqual(config["hidden_size"], 32)
        self.assertEqual(config["num_attention_heads"], 1)
        self.assertEqual(config["num_key_value_heads"], 1)
        self.assertEqual(config["max_position_embeddings"], MAX_POSITIONS)
        rotary_dim = int(HEAD_DIM * config["rope_parameters"]["partial_rotary_factor"])
        self.assertEqual(rotary_dim, 8)
        self.assertEqual(
            sum(config["rope_parameters"]["mrope_section"]), rotary_dim // 2
        )
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            self.assertEqual(config[key], original["text_config"][key])
        self.assertEqual(original["text_config"]["num_hidden_layers"], 64)

    def test_all_tokenizer_assets_and_roles_are_unchanged(self):
        manifest = verify_tiny_model(
            self.directory, expected_weights_sha256=self.build.weights_sha256
        )
        for filename in (
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ):
            raw = (self.directory / filename).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), SOURCE_SHA256[filename])
            self.assertEqual(raw, (self.source_dir / filename).read_bytes())
        self.assertEqual(manifest["ordinary_token_count"], 248044)
        self.assertEqual(manifest["added_token_count"], 33)
        self.assertEqual(manifest["control_ids"]["tokenizer_eos"], [248046])
        self.assertEqual(manifest["control_ids"]["model_eos"], [248044])
        self.assertEqual(manifest["control_ids"]["generation_eos"], [248046, 248044])

    def test_actual_fp32_shapes_count_and_padding_rows(self):
        import torch
        from safetensors.torch import load_file

        state = load_file(str(self.build.weights_path), device="cpu")
        self.assertEqual(set(state), set(tensor_shapes()))
        for name, value in state.items():
            self.assertEqual(tuple(value.shape), tensor_shapes()[name])
            self.assertEqual(value.dtype, torch.float32)
            self.assertTrue(torch.isfinite(value).all().item())
        count = sum(value.numel() for value in state.values())
        self.assertEqual(count, 15903904)
        self.assertEqual(self.build.parameter_count, count)
        self.assertEqual(self.build.tensor_bytes, count * 4)
        self.assertEqual(
            tuple(state["lm_head.weight"].shape), (VOCAB_SIZE, HIDDEN_SIZE)
        )
        self.assertEqual(
            tuple(state["model.embed_tokens.weight"][248077:].shape), (243, HIDDEN_SIZE)
        )
        self.assertNotEqual(
            state["lm_head.weight"].data_ptr(),
            state["model.embed_tokens.weight"].data_ptr(),
        )

    def test_same_seed_file_hash_and_global_rng_isolation(self):
        import torch

        global_before = torch.random.get_rng_state().clone()
        second = build_tiny_model(
            self.source_dir, Path(self.temporary.name) / "second", seed=DEFAULT_SEED
        )
        self.assertTrue(torch.equal(global_before, torch.random.get_rng_state()))
        self.assertEqual(second.weights_sha256, self.build.weights_sha256)
        with self.assertRaises(FileExistsError):
            build_tiny_model(self.source_dir, self.directory)
        with self.assertRaisesRegex(ValueError, "same weight hash"):
            verify_tiny_model(self.directory, expected_weights_sha256="0" * 64)
        for invalid in (-1, True, 1.5, 2**63):
            with self.subTest(seed=invalid), self.assertRaises(ValueError):
                build_tiny_model(
                    self.source_dir, Path(self.temporary.name) / "invalid", seed=invalid
                )

    def test_long_context_changes_config_without_changing_weights_or_tokenizer(self):
        """A position limit is not a learned tensor or tokenizer capability."""
        longer = build_tiny_model(
            self.source_dir,
            Path(self.temporary.name) / "long-context",
            seed=DEFAULT_SEED,
            max_position_embeddings=8192,
        )
        manifest = verify_tiny_model(longer.directory)
        self.assertEqual(manifest["format"], FORMAT)
        self.assertEqual(manifest["max_position_embeddings"], 8192)
        self.assertEqual(longer.weights_sha256, self.build.weights_sha256)
        self.assertEqual(longer.parameter_count, self.build.parameter_count)
        self.assertEqual(longer.tensor_bytes, self.build.tensor_bytes)
        for filename in ("tokenizer.json", "tokenizer_config.json"):
            self.assertEqual(
                (longer.directory / filename).read_bytes(),
                (self.directory / filename).read_bytes(),
            )
        short_config = json.loads((self.directory / "config.json").read_bytes())
        long_config = json.loads((longer.directory / "config.json").read_bytes())
        self.assertEqual(long_config.pop("max_position_embeddings"), 8192)
        self.assertEqual(short_config.pop("max_position_embeddings"), 512)
        self.assertEqual(short_config, long_config)
        self.assertNotEqual(
            manifest["files_sha256"]["config.json"],
            verify_tiny_model(self.directory)["files_sha256"]["config.json"],
        )

    def test_position_metadata_range_and_manifest_binding(self):
        original = json.loads((self.source_dir / "config.json").read_bytes())
        upper = original["text_config"]["max_position_embeddings"]
        for invalid in (0, -1, True, 1.5, "8192", upper + 1):
            with self.subTest(positions=invalid), self.assertRaises(ValueError):
                make_config(original, max_position_embeddings=invalid)
        path = self.directory / "tiny_model_manifest.json"
        original_bytes = path.read_bytes()
        try:
            manifest = json.loads(original_bytes)
            manifest["max_position_embeddings"] = 8192
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "context binding"):
                verify_tiny_model(self.directory)
            # Exercise the historical implicit-512 schema without rewriting
            # any historical model files; only this disposable manifest changes.
            manifest["format"] = LEGACY_FORMAT
            manifest.pop("max_position_embeddings")
            path.write_text(json.dumps(manifest))
            self.assertEqual(verify_tiny_model(self.directory)["format"], LEGACY_FORMAT)
        finally:
            path.write_bytes(original_bytes)

    def test_hf_checkpoint_load_and_forward_not_engine_evidence(self):
        import torch
        from transformers import AutoModelForCausalLM

        model, loading = AutoModelForCausalLM.from_pretrained(
            self.directory,
            dtype=torch.float32,
            attn_implementation="eager",
            output_loading_info=True,
        )
        # Transformers 5.19 reports empty sets here; earlier releases used
        # lists.  The contract is no missing/unexpected/mismatched tensors.
        self.assertFalse(loading["missing_keys"])
        self.assertFalse(loading["unexpected_keys"])
        self.assertFalse(loading["mismatched_keys"])
        model.eval()
        with torch.inference_mode():
            # Includes a high added ID and the last padding row: all vocabulary
            # slots exist even though the service must not emit padding as text.
            ids = torch.tensor([[0, 248046, 248319]], dtype=torch.long)
            logits = model(input_ids=ids, use_cache=False).logits
        self.assertEqual(tuple(logits.shape), (1, 3, VOCAB_SIZE))
        self.assertTrue(torch.isfinite(logits).all().item())


if __name__ == "__main__":
    unittest.main()
