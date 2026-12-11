"""Profile-generalized tiny backbone tests; no source model code is executed."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from mixed_tokenizer.profiles import PROFILES
from mixed_tokenizer.reference import ReferenceTokenizer
from mixed_tokenizer.tiny_model import (
    HIDDEN_SIZE,
    PROFILE_FORMAT,
    build_tiny_model,
    make_reference_config,
    tensor_shapes,
    verify_tiny_model,
)

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT.parent / "model-materials"


def synthetic_reference(profile) -> ReferenceTokenizer:
    """Supply valid, distinct controls while testing the backbone in isolation."""
    vocab_size = profile.model_vocab_size
    bos = vocab_size - 4
    eos = vocab_size - 3
    extra_eos = vocab_size - 2
    pad = vocab_size - 1
    return ReferenceTokenizer(
        tokenizer={"added_tokens": []},
        vocab={0: b"zero", eos: b"eos", extra_eos: b"stop", pad: b"pad"},
        merges=(),
        vocab_size=vocab_size,
        control_ids={
            "tokenizer_eos": [eos],
            "model_eos": [extra_eos],
            "generation_eos": [eos, extra_eos],
            "generation_bos": [bos],
            "generation_pad": [pad],
        },
        profile_name=profile.name,
        source={"model_id": profile.model_id, "revision": profile.revision},
    )


class TinyModelProfileTests(unittest.TestCase):
    def test_every_approved_profile_builds_and_runs_at_native_width(self):
        import torch
        from transformers import AutoModelForCausalLM

        torch.set_num_threads(1)
        self.assertEqual(len(PROFILES), 10)
        self.assertIn("smolvlm2-256m-instruct", PROFILES)
        with tempfile.TemporaryDirectory(prefix="tiny-model-profiles-") as temporary:
            for index, profile in enumerate(PROFILES.values()):
                with self.subTest(profile=profile.name):
                    reference = synthetic_reference(profile)
                    directory = Path(temporary) / profile.name
                    build = build_tiny_model(
                        reference,
                        directory,
                        seed=1234 + index,
                        max_position_embeddings=8,
                    )
                    manifest = verify_tiny_model(
                        directory, expected_weights_sha256=build.weights_sha256
                    )
                    self.assertEqual(manifest["format"], PROFILE_FORMAT)
                    self.assertEqual(manifest["profile_name"], profile.name)
                    self.assertEqual(
                        manifest["model_vocab_size"], profile.model_vocab_size
                    )
                    self.assertEqual(
                        {path.name for path in directory.iterdir()},
                        {
                            "config.json",
                            "generation_config.json",
                            "model.safetensors",
                            "tiny_model_manifest.json",
                        },
                    )
                    shapes = tensor_shapes(profile.model_vocab_size)
                    self.assertEqual(
                        shapes["model.embed_tokens.weight"],
                        (profile.model_vocab_size, HIDDEN_SIZE),
                    )
                    self.assertEqual(
                        shapes["lm_head.weight"],
                        (profile.model_vocab_size, HIDDEN_SIZE),
                    )
                    model, loading = AutoModelForCausalLM.from_pretrained(
                        directory,
                        local_files_only=True,
                        trust_remote_code=False,
                        dtype=torch.float32,
                        attn_implementation="eager",
                        output_loading_info=True,
                    )
                    self.assertEqual(type(model).__name__, "Qwen3_5ForCausalLM")
                    for key in ("missing_keys", "unexpected_keys", "mismatched_keys"):
                        self.assertFalse(loading[key], (key, loading[key]))
                    self.assertEqual(model.config.vocab_size, profile.model_vocab_size)
                    self.assertEqual(model.config.num_hidden_layers, 1)
                    self.assertEqual(model.config.layer_types, ["full_attention"])
                    self.assertEqual(
                        model.config.eos_token_id,
                        [profile.model_vocab_size - 3, profile.model_vocab_size - 2],
                    )
                    with torch.inference_mode():
                        logits = model(
                            input_ids=torch.tensor([[0, profile.model_vocab_size - 1]]),
                            use_cache=False,
                        ).logits
                    self.assertEqual(
                        tuple(logits.shape), (1, 2, profile.model_vocab_size)
                    )
                    self.assertTrue(torch.isfinite(logits).all().item())
                    del logits, model

    def test_generation_model_and_tokenizer_control_fallbacks(self):
        reference = synthetic_reference(PROFILES["glm52"])
        reference.control_ids["generation_bos"] = []
        reference.control_ids["generation_pad"] = []
        reference.control_sources.update(
            {
                "model": {"bos": [], "pad": [17]},
                "tokenizer": {"bos": [11], "pad": [19]},
            }
        )
        config = make_reference_config(reference)
        self.assertEqual(config["bos_token_id"], 11)
        self.assertEqual(config["pad_token_id"], 17)
        reference.control_sources["tokenizer"]["bos"] = []
        self.assertIsNone(make_reference_config(reference)["bos_token_id"])
        reference.control_sources["model"]["pad"] = []
        self.assertEqual(make_reference_config(reference)["pad_token_id"], 19)
        reference.control_sources["tokenizer"]["pad"] = []
        self.assertIsNone(make_reference_config(reference)["pad_token_id"])
        for role in ("tokenizer_eos", "model_eos", "generation_eos"):
            reference.control_ids[role] = []
        with self.assertRaisesRegex(ValueError, "at least one stop"):
            make_reference_config(reference)

    def test_repeated_build_reuses_exact_random_stream_and_global_rng_isolation(self):
        import torch

        reference = synthetic_reference(PROFILES["kimi-k3"])
        before = torch.random.get_rng_state().clone()
        with tempfile.TemporaryDirectory(prefix="tiny-model-repeat-") as temporary:
            first = build_tiny_model(
                reference=reference,
                output_dir=Path(temporary) / "first",
                seed=77,
                max_position_embeddings=8,
            )
            second = build_tiny_model(
                reference=reference,
                output_dir=Path(temporary) / "second",
                seed=77,
                max_position_embeddings=16,
            )
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            self.assertEqual(
                first.weights_path.read_bytes(), second.weights_path.read_bytes()
            )
            self.assertEqual(first.weights_sha256, second.weights_sha256)
            self.assertNotEqual(
                first.manifest_path.read_bytes(), second.manifest_path.read_bytes()
            )

    def test_profile_plus_source_dir_uses_reviewed_non_qwen_controls(self):
        if not MATERIALS.is_dir():
            self.skipTest("reviewed model materials are not installed")
        import torch
        from transformers import AutoModelForCausalLM

        with tempfile.TemporaryDirectory(
            prefix="tiny-model-real-profile-"
        ) as temporary:
            directory = Path(temporary) / "glm52"
            build_tiny_model(
                MATERIALS / "GLM-5.2", directory, profile="glm52", seed=91
            )
            manifest = verify_tiny_model(directory)
            config = json.loads((directory / "config.json").read_bytes())
            self.assertEqual(config["vocab_size"], 154880)
            self.assertIsNone(config["bos_token_id"])
            self.assertEqual(config["eos_token_id"], [154820, 154827, 154829])
            self.assertEqual(config["pad_token_id"], 154820)
            self.assertEqual(manifest["source_model"], "zai-org/GLM-5.2")
            model = AutoModelForCausalLM.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=False,
                dtype=torch.float32,
                attn_implementation="eager",
            )
            with torch.inference_mode():
                logits = model(torch.tensor([[154879]]), use_cache=False).logits
            self.assertEqual(tuple(logits.shape), (1, 1, 154880))


if __name__ == "__main__":
    unittest.main(verbosity=2)