"""Scoped offline tests for the MiniMax-M3 P4 HTTP fixture."""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def load_script(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


driver = load_script("p4_minimax_http_driver_test", ROOT / "scripts/run_p4_minimax_http.py")
runtime_adapter = load_script(
    "p4_minimax_http_runtime_test", ROOT / "scripts/p4_minimax_http_runtime.py"
)

from mixed_tokenizer.codec import canonical_json, encode_bytes, parse_json
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.transport import bytes_to_carrier, encode_envelope


class MiniMaxHTTPTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        (
            cls.runtime_path,
            cls.trusted_map,
            cls.runtime,
            cls.permutation,
        ) = driver.prepare_bundle()
        cls.native = driver.trusted_native_tokenizer()
        cls.reference = driver.load_reference(driver.reference_source(), driver.PROFILE)
        cls.temp = tempfile.TemporaryDirectory(prefix="p4-minimax-http-test-")
        cls.mixed_path = Path(cls.temp.name) / "mixed.safetensors"
        cls.conversion = driver.convert_mixed(
            driver.NATIVE,
            cls.mixed_path,
            cls.runtime,
            cls.permutation,
            cls.native,
            cls.reference,
        )
        with safe_open(driver.NATIVE / "model.safetensors", framework="pt", device="cpu") as f:
            cls.source = {name: f.get_tensor(name) for name in f.keys()}
        with safe_open(cls.mixed_path, framework="pt", device="cpu") as f:
            cls.mixed = {name: f.get_tensor(name) for name in f.keys()}

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def media_envelope(self):
        image, video, metadata = driver.prepare_media()
        envelope = driver.prepare_trusted_text(
            driver.render_chat(self.native),
            self.native,
            self.runtime,
            self.permutation,
            self.reference,
        )
        media = []
        for modality, array in (("image", np.asarray(image)), ("video", video)):
            data = np.ascontiguousarray(array).tobytes()
            item = {
                "modality": modality,
                "shape": list(array.shape),
                "data_b64": encode_bytes(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            if modality == "video":
                item["metadata"] = metadata
            media.append(item)
        return envelope, envelope | {"format": "mixed-input-v2", "media": media}

    def test_media_envelope_preserves_original_ids_and_pixels(self):
        envelope, media_envelope = self.media_envelope()
        text = serialize_envelope(media_envelope)
        parsed = runtime_adapter.decode_minimax_media_envelope(text, self.runtime)
        self.assertEqual(
            parsed["prompt_token_ids"],
            self.native.encode(driver.render_chat(self.native), add_special_tokens=False),
        )
        self.assertEqual(
            parsed["prompt_token_ids"],
            encode_envelope(serialize_envelope(envelope), self.runtime),
        )
        image, video, metadata = driver.prepare_media()
        self.assertTrue(np.array_equal(np.asarray(parsed["multi_modal_data"]["image"]), image))
        actual_video, actual_metadata = parsed["multi_modal_data"]["video"]
        self.assertTrue(np.array_equal(actual_video, video))
        self.assertEqual(actual_metadata, metadata)
        self.assertEqual(video.shape, (12, 56, 56, 3))

    def test_bad_media_is_rejected_before_engine(self):
        _, media_envelope = self.media_envelope()
        media_envelope["media"][1]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            runtime_adapter.decode_minimax_media_envelope(
                serialize_envelope(media_envelope), self.runtime
            )
        _, wrong_shape = self.media_envelope()
        wrong_shape["media"][1]["shape"] = [6, 56, 56, 3]
        with self.assertRaisesRegex(ValueError, "shape"):
            runtime_adapter.decode_minimax_media_envelope(
                serialize_envelope(wrong_shape), self.runtime
            )

    def test_processor_bridge_is_marker_and_timestamp_only(self):
        os.environ["P4_MINIMAX_TIMESTAMP_IDS"] = json.dumps(
            driver.timestamp_bindings(self.native)
        )
        self.assertEqual(
            runtime_adapter._native_processor_ids("]<]image[>[]<]video[>["),
            [200025, 200026],
        )
        self.assertEqual(
            runtime_adapter._native_processor_ids("]<]2.0 seconds[>["),
            self.native.encode("]<]2.0 seconds[>[", add_special_tokens=False),
        )
        self.assertIsNone(runtime_adapter._native_processor_ids("ordinary plaintext"))
        self.assertIsNone(runtime_adapter._native_processor_ids("]<]image[>[ordinary"))

    def test_trusted_artifact_and_native_v3_unchanged(self):
        self.assertEqual(
            self.runtime.artifact_digest,
            "49b09cbf4b2d8bf7374e5a49cb6fb62538464a27764a627cf03cadaa7dfdf635",
        )
        self.assertEqual(
            driver.sha256(driver.NATIVE / "model.safetensors"),
            "61d075c6ae5c629c16dda298ed0463d1443d8040e5d1846f1af83260257d6ee8",
        )
        self.assertEqual(
            driver.sha256(
                ROOT / "verification/reports/nine-model-p4/minimax-fixture-v3.json"
            ),
            "724001cd6bd3e16b954641047a9b5a48916cb36deeddb3c379b86ef144941a9b",
        )

    def test_parameter_layout_and_selected_token_rows(self):
        self.assertEqual(set(self.source), set(self.mixed))
        self.assertEqual(self.conversion["parameter_count"], 12911748)
        self.assertEqual(sum(x.numel() for x in self.source.values()), 12911748)
        self.assertEqual(sum(x.numel() for x in self.mixed.values()), 12911748)
        self.assertTrue(self.conversion["hidden_basis_nonidentity"])
        self.assertEqual(self.conversion["token_rows_nonidentity"], 0)
        self.assertEqual(self.conversion["token_row_binding_audit_count"], 200061)
        for name in self.source:
            self.assertEqual(self.source[name].shape, self.mixed[name].shape, name)
            self.assertEqual(self.source[name].dtype, torch.float32, name)
            self.assertEqual(self.mixed[name].dtype, torch.float32, name)
        basis = self.conversion["hidden_basis"]
        for name in (
            "language_model.model.embed_tokens.weight",
            "language_model.lm_head.weight",
        ):
            for token_id in (0, 1, 74528, 200020, 200025, 200060, 200061, 200063):
                reference_id = driver.mixed_reference_id(
                    self.runtime, self.permutation, self.native, token_id, self.reference
                )
                expected = self.source[name][reference_id, basis]
                torch.testing.assert_close(
                    self.mixed[name][token_id], expected, rtol=0, atol=0
                )

    def test_attention_moe_and_vision_permutations_are_exact(self):
        basis = self.conversion["hidden_basis"]
        for layer in range(4):
            prefix = f"language_model.model.layers.{layer}"
            for suffix in ("qkv_proj.weight",):
                name = f"{prefix}.self_attn.{suffix}"
                torch.testing.assert_close(
                    self.mixed[name], self.source[name][:, basis], rtol=0, atol=0
                )
            name = f"{prefix}.self_attn.o_proj.weight"
            torch.testing.assert_close(
                self.mixed[name], self.source[name][basis, :], rtol=0, atol=0
            )
            for norm in ("input_layernorm", "post_attention_layernorm"):
                name = f"{prefix}.{norm}.weight"
                torch.testing.assert_close(
                    self.mixed[name], self.source[name][basis], rtol=0, atol=0
                )
        sparse = "language_model.model.layers.3.self_attn"
        for norm in ("q_norm.weight", "k_norm.weight", "index_q_norm.weight", "index_k_norm.weight"):
            name = f"{sparse}.{norm}"
            if name in self.source:
                torch.testing.assert_close(self.mixed[name], self.source[name], rtol=0, atol=0)
        moe = "language_model.model.layers.3.block_sparse_moe.experts.routed_experts"
        torch.testing.assert_close(
            self.mixed[f"{moe}.w13_weight"],
            self.source[f"{moe}.w13_weight"][:, :, basis],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            self.mixed[f"{moe}.w2_weight"],
            self.source[f"{moe}.w2_weight"][:, basis, :],
            rtol=0,
            atol=0,
        )
        for layer in range(2):
            prefix = f"vision_tower.vision_model.encoder.layers.{layer}"
            name = f"{prefix}.self_attn.qkv_proj.weight"
            torch.testing.assert_close(
                self.mixed[name], self.source[name][:, basis], rtol=0, atol=0
            )
            name = f"{prefix}.self_attn.out_proj.weight"
            torch.testing.assert_close(
                self.mixed[name], self.source[name][basis, :], rtol=0, atol=0
            )
        merge = "vision_tower.patch_merge_mlp.linear_1.weight"
        merge_columns = driver.merged_basis_columns(basis, 4)
        self.assertEqual(len(set(merge_columns)), 128)
        self.assertEqual(sorted(merge_columns), list(range(128)))
        torch.testing.assert_close(
            self.mixed[merge], self.source[merge][basis, :][:, merge_columns], rtol=0, atol=0
        )
        # Functional regression: all four real patch groups participate once.
        prefix = "vision_tower.patch_merge_mlp"
        native_x = torch.linspace(-0.5, 0.5, steps=16 * 32).reshape(16, 32)
        mixed_x = native_x[:, basis]
        def merger(x, weights):
            x = torch.nn.functional.linear(
                x.reshape(-1, 128), weights[f"{prefix}.linear_1.weight"],
                weights[f"{prefix}.linear_1.bias"],
            )
            x = torch.nn.functional.gelu(x)
            return torch.nn.functional.linear(
                x, weights[f"{prefix}.linear_2.weight"],
                weights[f"{prefix}.linear_2.bias"],
            )
        native_y = merger(native_x, self.source)
        mixed_y = merger(mixed_x, self.mixed)
        inverse = sorted(range(32), key=lambda index: basis[index])
        torch.testing.assert_close(
            mixed_y[:, inverse], native_y, rtol=2e-5, atol=2e-6
        )

    def test_real_native_mixed_xgrammar_matchers_accept_both_encodings(self):
        run_dir = driver.ARTIFACTS / "attempt21/xgrammar"
        build = json.loads((run_dir / "build.json").read_text())
        result = driver.xgrammar_tokenization_regression(
            run_dir, build, self.runtime, self.native
        )
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["decision_sha256"], driver.GATE_DECISION_SHA256)
        self.assertEqual(result["actually_emitted_xgrammar_branch"], "split_eight_id")
        self.assertFalse(result["canonical_or_shortest_tokenization_claimed"])
        self.assertFalse(result["allowed_token_ids_or_logit_bias_used"])
        self.assertEqual(set(result["branches"]), {"split_eight_id", "merged_five_id"})
        digests = set()
        for name, branch in result["branches"].items():
            self.assertEqual(branch["decoded_text"], driver.EXPECTED_TEXT)
            self.assertTrue(branch["native_mixed_masks_equal"])
            digests.add(branch["decoded_bytes_sha256"])
            for mode in ("native", "mixed"):
                matcher = branch[mode]
                self.assertTrue(matcher["accepted_all_including_eos"])
                self.assertTrue(matcher["steps"][-1]["terminated"])
                for step in matcher["steps"]:
                    self.assertTrue(step["allowed_before_accept"], (name, mode, step))
                    self.assertTrue(step["accepted"], (name, mode, step))
        self.assertEqual(len(digests), 1)
        expected, canonical = driver.reviewed_expected_ids(self.native, "xgrammar")
        self.assertEqual(expected, [123, 34, 44044, 2803, 34, 44890, 34, 125])
        self.assertEqual(canonical, [16673, 44044, 15368, 44890, 22089])
        guidance, _ = driver.reviewed_expected_ids(self.native, "guidance")
        self.assertEqual(guidance, canonical)

    def test_every_actual_server_is_wrapped_in_shared_flock(self):
        source = inspect.getsource(driver.locked_server)
        self.assertIn('["flock", "-x", LOCK, "-c", shlex.join(command)]', source)
        self.assertIn("os.killpg(process.pid, 0)", source)
        self.assertIn("current = (stat.st_size, stat.st_mtime_ns)", source)
        self.assertEqual(driver.LOCK, "/tmp/scheme3-p4-http.lock")
        command_source = inspect.getsource(driver.server_command)
        self.assertIn('"--structured-outputs-config"', command_source)
        self.assertIn('"backend": backend', command_source)
        self.assertIn('"disable_any_whitespace": True', command_source)
        self.assertIn('"vllm.entrypoints.openai.api_server"', command_source)
        self.assertNotIn('"serve"', command_source)
        self.assertEqual(driver.without_trailing_stop([5, driver.STOP_IDS[0]]), [5])
        internal_stop = [5, driver.STOP_IDS[0], 6]
        self.assertEqual(driver.without_trailing_stop(internal_stop), internal_stop)
        self.assertNotIn("imageio", inspect.getsource(driver.native_request))
        mixed_source = inspect.getsource(driver.mixed_request)
        self.assertIn('"serialized_grammar_handle": handle', mixed_source)
        self.assertNotIn('"allowed_token_ids"', mixed_source)
        self.assertNotIn('"stop_token_ids"', mixed_source)
        native_source = inspect.getsource(driver.native_request)
        self.assertIn('"json": SCHEMA', native_source)
        self.assertNotIn('"backend"', native_source)
        self.assertIn('"response_format": RESPONSE_FORMAT', native_source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
