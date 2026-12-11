"""Focused unit coverage for the isolated P4 Qwen HTTP driver."""
from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from mixed_tokenizer.codec import encode_bytes
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.media import serialize_media_envelope
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import bytes_to_carrier, encode_envelope
from scripts import p4_qwen_http_runtime as adapter
from scripts import run_p4_qwen_http as driver


class _FakeMixed:
    model_vocab_size = 248320
    smolvlm_media = None

    @staticmethod
    def token_bytes(token_id: int) -> bytes:
        value = token_id - 248000
        return bytes((value, value + 1))


class _FakeTokenizer:
    def __init__(self) -> None:
        self.mixed = _FakeMixed()
        for name, token_id in (
            ("vision_start", adapter.VISION_START_ID),
            ("vision_end", adapter.VISION_END_ID),
            ("image", adapter.IMAGE_ID),
            ("video", adapter.VIDEO_ID),
        ):
            setattr(self, name + "_token", bytes_to_carrier(self.mixed.token_bytes(token_id)))
            setattr(self, name + "_token_id", token_id)


class _FakeFrontend:
    def prepare_text(self, text: str) -> dict:
        return {
            "format": "mixed-input-v1",
            "profile_id": "00000000-0000-4000-8000-000000000000",
            "artifact_sha256": "0" * 64,
            "segments": [{"kind": "text", "data_b64": encode_bytes(text.encode())}],
        }


def _freeze_fixture(root: Path, freeze_id: str = "qwen-unit-freeze") -> dict:
    """Create a complete synthetic source tree and an immutable-test manifest."""
    sources = {}
    for name in sorted(driver.REQUIRED_FREEZE_SOURCES):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((name + "\n").encode("utf-8"))
        sources[name] = driver.sha256(path)
    manifest = {
        "schema": driver.SOURCE_FREEZE_SCHEMA,
        "id": freeze_id,
        "sources_sha256": sources,
    }
    path = root.parent / "manifests" / (freeze_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    return {"id": freeze_id, "path": str(path), "sha256": driver.sha256(path)}


def _profile_fixture(root: Path, name: str, tag: str) -> driver.Profile:
    native = root / tag / "native"
    output = root / tag / "build"
    mixed = output / "mixed-deployment/model"
    native.mkdir(parents=True)
    mixed.mkdir(parents=True)
    (native / "model.safetensors").write_bytes(b"synthetic-native-weights")
    (mixed / "model.safetensors").write_bytes(b"synthetic-mixed-weights")
    (output / "build-manifest.json").write_text("{}", encoding="utf-8")
    return driver.Profile(name, tag, native, output, root / tag / "processor")


def _synthetic_pair_evidence(profile, backend, run_dir, report, freeze) -> None:
    """Populate report-shaped data only; production HTTP/model code is not called."""
    published = json.loads((run_dir / "report.json").read_text())
    assert published["status"] == report["status"] == "RUNNING"
    assert published["source_freeze"] == report["source_freeze"] == freeze.reference
    for field in ("evidence", "evidence_sha256", "scope"):
        assert published[field] == report[field]
    cases = {}
    for modality in ("image", "video"):
        for guided in ("unconstrained", "json"):
            for transport in ("plain", "stream"):
                key = f"{modality}/{guided}/{transport}"
                cases[key] = {
                    "output_ids": [1, 2], "restored_text": "synthetic",
                    "processed_prompt_token_ids": [3, 4],
                }
    side = {
        "cases": cases,
        "cache": {
            modality: {"output_ids_equal": True, "repeat_processor_calls": 0}
            for modality in ("image", "video")
        },
        "bad_media": {
            modality: {"http_status": 400, "fail_closed": True}
            for modality in ("image", "video")
        },
    }
    report["native"] = copy.deepcopy(side)
    report["mixed"] = copy.deepcopy(side)
    report["media"] = {
        modality: {"media_sha256": hashlib.sha256(modality.encode()).hexdigest()}
        for modality in ("image", "video")
    }
    report["comparisons"] = {
        key: {"output_ids_equal": True, "restored_text_equal": True} for key in cases
    }
    report["assertions"] = {"synthetic_offline_unit_test_only": True}


def _run_synthetic_cell(profile, backend, attempt, freeze, output_root, evidence_path):
    with patch.object(driver, "_execute_pair_evidence", new=_synthetic_pair_evidence):
        return driver.run_pair(
            profile, backend, attempt, freeze,
            output_root=output_root, evidence_path=evidence_path,
        )


class P4QwenHTTPTests(unittest.TestCase):
    def test_01_byte_and_hidden_permutations_are_deterministic_bijections(self) -> None:
        first = driver.deterministic_permutation("qwen38-27b-current")
        second = driver.deterministic_permutation("qwen38-27b-current")
        other = driver.deterministic_permutation("qwen36-27b")
        self.assertEqual(first.table, second.table)
        self.assertNotEqual(first.table, other.table)
        self.assertEqual(sorted(first.table), list(range(256)))
        order = driver.hidden_permutation(first, 256)
        self.assertEqual(sorted(order), list(range(256)))
        self.assertNotEqual(order, list(range(256)))

    def test_02_weight_transform_is_invertible_and_linearly_equivariant(self) -> None:
        import torch
        import torch.nn.functional as functional

        width = 8
        columns = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
        rows = {"model.visual.merger.linear_fc2.weight"}
        vectors = {"model.visual.merger.linear_fc2.bias"}
        for layer in range(4):
            prefix = f"model.language_model.layers.{layer}"
            columns.update({f"{prefix}.mlp.gate_proj.weight", f"{prefix}.mlp.up_proj.weight"})
            rows.add(f"{prefix}.mlp.down_proj.weight")
            vectors.update({f"{prefix}.input_layernorm.weight", f"{prefix}.post_attention_layernorm.weight"})
            attention = "linear_attn" if layer < 3 else "self_attn"
            projections = ("in_proj_a", "in_proj_b", "in_proj_qkv", "in_proj_z") if layer < 3 else ("q_proj", "k_proj", "v_proj")
            columns.update(f"{prefix}.{attention}.{name}.weight" for name in projections)
            rows.add(f"{prefix}.{attention}.out_proj.weight" if layer < 3 else f"{prefix}.{attention}.o_proj.weight")
        vectors.add("model.language_model.norm.weight")
        state = {}
        for index, name in enumerate(sorted(columns | rows | vectors)):
            if name in columns:
                shape = (5, width)
            elif name in rows:
                shape = (width, 3)
            else:
                shape = (width,)
            state[name] = (torch.arange(1, int(np.prod(shape)) + 1, dtype=torch.float32).reshape(shape) + index) / 17
        state["model.visual.patch_embed.weight"] = torch.ones(2, 2)
        order = driver.hidden_permutation(driver.deterministic_permutation("qwen38-27b-current"), width)
        transformed, targets = driver.transform_state(state, order)
        inverse = np.argsort(order).tolist()
        self.assertEqual(set(targets), columns | rows | vectors)
        for name in targets:
            dimension = 1 if name in columns else 0
            restored = torch.index_select(transformed[name], dimension, torch.tensor(inverse))
            self.assertTrue(torch.equal(restored, state[name]), name)
        self.assertTrue(torch.equal(transformed["model.visual.patch_embed.weight"], state["model.visual.patch_embed.weight"]))

        query_name = "model.language_model.layers.3.self_attn.q_proj.weight"
        hidden = torch.arange(16, dtype=torch.float32).reshape(2, width) / 11
        native_query = functional.linear(hidden, state[query_name])
        mixed_query = functional.linear(hidden[..., order], transformed[query_name])
        torch.testing.assert_close(mixed_query, native_query)
        down_name = "model.language_model.layers.3.mlp.down_proj.weight"
        intermediate = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7
        native_down = functional.linear(intermediate, state[down_name])
        mixed_down = functional.linear(intermediate, transformed[down_name])
        torch.testing.assert_close(mixed_down, native_down[..., order])

    def test_03_qwen_adapter_is_scoped_to_profile_and_vocab(self) -> None:
        runtime = SimpleNamespace(model_vocab_size=248320, smolvlm_media=None)
        with patch.dict(os.environ, {"P4_QWEN_HTTP": "qwen38-27b-current"}, clear=False):
            self.assertTrue(adapter._is_qwen(runtime))
            self.assertFalse(adapter._is_qwen(SimpleNamespace(model_vocab_size=129280, smolvlm_media=None)))
            self.assertFalse(adapter._is_qwen(SimpleNamespace(model_vocab_size=248320, smolvlm_media={"image_token_id": 1})))
        with patch.dict(os.environ, {"P4_QWEN_HTTP": "smolvlm"}, clear=False):
            self.assertFalse(adapter._is_qwen(runtime))

    def test_04_special_only_bridge_accepts_reviewed_text_and_rejects_raw_text(self) -> None:
        tokenizer = _FakeTokenizer()
        timestamps = {text: [100 + index, 200 + index] for index, text in enumerate(adapter.TIMESTAMP_TEXTS)}
        with patch.dict(os.environ, {"P4_QWEN_TIMESTAMP_IDS": json.dumps(timestamps)}, clear=False):
            native = "<|vision_start|><|image_pad|><|vision_end|>"
            expected = [adapter.VISION_START_ID, adapter.IMAGE_ID, adapter.VISION_END_ID]
            self.assertEqual(adapter._special_ids(tokenizer, native), expected)
            carrier = tokenizer.vision_start_token + tokenizer.image_token + tokenizer.vision_end_token
            self.assertEqual(adapter._special_ids(tokenizer, carrier), expected)
            self.assertEqual(adapter._carrier_special_text(tokenizer, native), carrier)
            self.assertEqual(
                adapter._special_ids(tokenizer, "".join(adapter.TIMESTAMP_TEXTS)),
                [value for text in adapter.TIMESTAMP_TEXTS for value in timestamps[text]],
            )
            for raw in ("Describe.", "<2.0 seconds>", native + "raw"):
                self.assertIsNone(adapter._special_ids(tokenizer, raw))
                self.assertEqual(adapter._carrier_special_text(tokenizer, raw), raw)

    def test_05_only_trailing_generation_eos_is_removed_from_emitted_view(self) -> None:
        self.assertEqual(driver.without_trailing_generation_eos([1, 2, 248046]), [1, 2])
        self.assertEqual(driver.without_trailing_generation_eos([1, 248044, 248046, 248047]), [1])
        self.assertEqual(driver.without_trailing_generation_eos([1, 248046, 2]), [1, 248046, 2])
        self.assertEqual(driver.without_trailing_generation_eos([]), [])

    def test_06_media_envelopes_preserve_exact_rgb_bytes_and_two_frame_metadata(self) -> None:
        frontend = _FakeFrontend()
        image_array = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
        image = driver.prepare_qwen_media(frontend, "image text", "image", Image.fromarray(image_array))
        image_item = image["media"][0]
        self.assertEqual(image_item["shape"], [64, 64, 3])
        self.assertEqual(base64.b64decode(image_item["data_b64"]), image_array.tobytes())
        self.assertEqual(image_item["sha256"], hashlib.sha256(image_array.tobytes()).hexdigest())
        serialize_media_envelope(image)

        video_array = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
        metadata = {"total_num_frames": 2, "fps": 1.0, "duration": 2.0, "frames_indices": [0, 1], "height": 64, "width": 64}
        video = driver.prepare_qwen_media(frontend, "video text", "video", video_array, metadata)
        self.assertEqual(video["media"][0]["shape"], [2, 64, 64, 3])
        self.assertEqual(video["media"][0]["metadata"]["total_num_frames"], 2)
        serialize_media_envelope(video)
        with self.assertRaisesRegex(ValueError, "uint8 THWC"):
            driver.prepare_qwen_media(frontend, "bad", "video", video_array[0], metadata)
        with self.assertRaisesRegex(ValueError, "bounded frames"):
            driver.prepare_qwen_media(frontend, "bad", "video", video_array, metadata | {"total_num_frames": 1})

    def test_07_service_commands_use_bf16_compact_json_and_existing_guard(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deployment = root / "mixed-deployment"
            deployment.mkdir()
            timestamps = {text: [index + 1] for index, text in enumerate(driver.TIMESTAMP_TEXTS)}
            (deployment / "launch.json").write_text(json.dumps({"timestamp_token_ids": timestamps}))
            profile = driver.Profile("qwen38-27b-current", "qwen38", root / "native", root, root / "processor")
            for mode in ("native", "mixed"):
                command, environment = driver.service_command(profile, mode, "xgrammar", 18123)
                self.assertEqual(command[command.index("--dtype") + 1], "bfloat16")
                structured = json.loads(command[command.index("--structured-outputs-config") + 1])
                self.assertEqual(structured, {"backend": "xgrammar", "disable_any_whitespace": True})
                self.assertEqual(environment["P4_QWEN_HTTP"], profile.name)
                self.assertEqual(json.loads(environment["P4_QWEN_TIMESTAMP_IDS"]), timestamps)
                if mode == "mixed":
                    self.assertEqual(command[command.index("--tokenizer-mode") + 1], "mixed_bytes")
                    self.assertIn("mixed_tokenizer.service_guard.MixedRequestGuard", command)
                    self.assertEqual(environment["VLLM_PLUGINS"], "mixed_bytes")
                else:
                    self.assertNotIn("--middleware", command)
                    self.assertEqual(environment["VLLM_PLUGINS"], "")

    def test_08_real_frontend_prompt_ids_and_media_are_aligned(self) -> None:
        profile = driver.PROFILES["qwen38-27b-current"]
        artifact = profile.output / "trusted-bundle/runtime/mixed_tokenizer.json"
        trusted_map = profile.output / "trusted-bundle/trusted/byte_permutation.json"
        runtime = MixedTokenizer.from_file(artifact)
        mapping = driver.load_trusted_mapping(
            trusted_map,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        frontend = TrustedFrontend(
            driver.reference_source(profile), mapping,
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
            model_profile=profile.name,
        )
        cases = driver.make_media_cases(profile, frontend, runtime)
        self.assertEqual(set(cases), {"image", "video"})
        for modality, case in cases.items():
            self.assertEqual(case["native_prompt_token_ids"], case["mixed_prompt_token_ids"], modality)
            self.assertTrue(case["native_prompt_text"].startswith("<|im_start|>system\nReasoning effort"))
            self.assertTrue(case["native_prompt_text"].endswith("<|im_start|>assistant\n<think>\n"))
            self.assertNotIn(case["native_prompt_text"], case["mixed_envelope"])
            for plaintext in ("Reasoning effort", "Describe.", "<|vision_start|>"):
                self.assertNotIn(plaintext, case["mixed_envelope"])
            payload = json.loads(case["mixed_envelope"].removeprefix("mixed-input-v2:"))
            self.assertEqual(payload["media"][0]["shape"][0], 2 if modality == "video" else 64)
            inner = {key: value for key, value in payload.items() if key != "media"}
            inner["format"] = "mixed-input-v1"
            self.assertEqual(encode_envelope(serialize_envelope(inner), runtime), case["mixed_prompt_token_ids"])


    def test_09_negative_media_requests_cover_both_modalities_without_fallback(self) -> None:
        frontend = _FakeFrontend()
        for modality in ("image", "video"):
            if modality == "image":
                array = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
                envelope = driver.prepare_qwen_media(frontend, "image text", "image", Image.fromarray(array))
                url = "data:image/png;base64,AAAA"
            else:
                array = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
                metadata = {"total_num_frames": 2, "fps": 1.0, "duration": 2.0, "frames_indices": [0, 1], "height": 64, "width": 64}
                envelope = driver.prepare_qwen_media(frontend, "video text", "video", array, metadata)
                url = "data:video/jpeg;base64,AAAA,BBBB"
            media = {
                "messages": [{"role": "user", "content": [{modality + "_url": {"url": url}}]}],
                "mixed_envelope": serialize_media_envelope(envelope),
            }
            path, payload, negative = driver.malformed_media_request("mixed", modality, media)
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(negative, "media_digest_mismatch")
            damaged = json.loads(payload["prompt"].removeprefix("mixed-input-v2:"))
            self.assertEqual(damaged["media"][0]["sha256"], "0" * 64)
            self.assertNotEqual(json.loads(media["mixed_envelope"].removeprefix("mixed-input-v2:"))["media"][0]["sha256"], "0" * 64)

            path, payload, negative = driver.malformed_media_request("native", modality, media)
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(negative, "invalid_base64")
            bad_url = payload["messages"][0]["content"][0][modality + "_url"]["url"]
            self.assertTrue(bad_url.endswith(";base64,!invalid"))
            self.assertEqual(media["messages"][0]["content"][0][modality + "_url"]["url"], url)

    def test_10_run_cli_and_env_read_the_same_freeze_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            reference = _freeze_fixture(root)
            output = Path(temporary) / "large"
            freeze = object()
            base_argv = [
                "run", "--profile", "qwen36-27b", "--backend", "xgrammar",
                "--attempt", "7", "--large-output-root", str(output),
            ]
            for mode in ("cli", "env"):
                with self.subTest(mode=mode):
                    result = {
                        "status": "PASS", "run_dir": str(output / "qwen36/runs/xgrammar-attempt7"),
                    }
                    argv = list(base_argv)
                    environment = {}
                    if mode == "cli":
                        argv.extend([
                            "--source-freeze", reference["path"],
                            "--source-freeze-id", reference["id"],
                            "--source-freeze-sha256", reference["sha256"],
                        ])
                    else:
                        environment = {
                            "P4_QWEN_SOURCE_FREEZE": reference["path"],
                            "P4_QWEN_SOURCE_FREEZE_ID": reference["id"],
                            "P4_QWEN_SOURCE_FREEZE_SHA256": reference["sha256"],
                        }
                    with (
                        patch.dict(os.environ, environment, clear=True),
                        patch.object(driver, "load_source_freeze", return_value=freeze) as load,
                        patch.object(driver, "run_pair", return_value=result) as run,
                    ):
                        self.assertEqual(driver.main(argv), 0)
                    load.assert_called_once_with(reference)
                    run.assert_called_once()
                    self.assertEqual(run.call_args.args[:4], (
                        driver.PROFILES["qwen36-27b"], "xgrammar", 7, freeze,
                    ))
                    self.assertEqual(run.call_args.kwargs["output_root"], output)
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(driver, "run_pair") as run,
                patch("sys.stderr", new=io.StringIO()),
            ):
                self.assertEqual(driver.main(base_argv), 2)
                run.assert_not_called()

    def test_11_missing_and_stale_freeze_inputs_abort_before_attempt_or_server(self) -> None:
        scenarios = ("missing_manifest", "missing_source", "stale_source", "stale_manifest", "missing_declaration")
        for scenario in scenarios:
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary) / "repo"
                reference = _freeze_fixture(root, "freeze-" + scenario)
                manifest_path = Path(reference["path"])
                if scenario == "missing_manifest":
                    manifest_path.unlink()
                elif scenario == "missing_source":
                    (root / "src/mixed_tokenizer/runtime.py").unlink()
                elif scenario == "stale_source":
                    (root / "scripts/run_p4_qwen_http.py").write_text("stale\n", encoding="utf-8")
                elif scenario == "stale_manifest":
                    manifest_path.write_text("{}", encoding="utf-8")
                elif scenario == "missing_declaration":
                    manifest = json.loads(manifest_path.read_text())
                    del manifest["sources_sha256"]["scripts/p4_qwen_http_runtime.py"]
                    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                    reference["sha256"] = driver.sha256(manifest_path)
                argv = [
                    "run", "--profile", "qwen36-27b", "--backend", "guidance",
                    "--attempt", "1", "--large-output-root", str(Path(temporary) / "p4-final"),
                    "--source-freeze", reference["path"], "--source-freeze-id", reference["id"],
                    "--source-freeze-sha256", reference["sha256"],
                ]
                with (
                    patch.object(driver, "ROOT", root),
                    patch.object(driver, "run_pair") as run,
                    patch("sys.stderr", new=io.StringIO()),
                ):
                    self.assertEqual(driver.main(argv), 2)
                    run.assert_not_called()
                self.assertFalse((Path(temporary) / "p4-final").exists())

    def test_12_all_four_cells_have_independent_frozen_schema_and_original_evidence_shape(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "repo"
            reference = _freeze_fixture(root)
            freeze = driver.load_source_freeze(reference, root=root)
            evidence = base / "qwen-http-v1.json"
            evidence.write_bytes(b'{"status":"PASS","synthetic":true}')
            evidence_bytes = evidence.read_bytes()
            output = base / "p4-final"
            reports = {}
            for name, tag in (("qwen36-27b", "qwen36"), ("qwen38-27b-current", "qwen38")):
                profile = _profile_fixture(base / "fixtures", name, tag)
                for backend in ("xgrammar", "guidance"):
                    with self.subTest(profile=tag, backend=backend):
                        result = _run_synthetic_cell(profile, backend, 3, freeze, output, evidence)
                        path = Path(result["run_dir"]) / "report.json"
                        disk = json.loads(path.read_text())
                        self.assertEqual(disk, result)
                        self.assertEqual(result["schema"], driver.EXECUTION_CELL_SCHEMA)
                        self.assertEqual(result["status"], "PASS")
                        self.assertEqual(result["profile"], name)
                        self.assertEqual(result["backend"], backend)
                        self.assertEqual(result["feature"], "F9")
                        self.assertEqual(result["attempt"], 3)
                        self.assertEqual(Path(result["run_dir"]).resolve(), path.parent.resolve())
                        self.assertEqual(result["source_freeze"], freeze.reference)
                        self.assertEqual(result["evidence"], str(evidence.resolve()))
                        self.assertEqual(result["evidence_sha256"], driver.sha256(evidence))
                        self.assertEqual(result["scope"], driver.CELL_SCOPE)
                        self.assertNotEqual(path.resolve(), evidence.resolve())
                        self.assertEqual(result["freeze_validation"]["pre_execution"]["status"], "PASS")
                        self.assertEqual(result["freeze_validation"]["post_execution"]["status"], "PASS")
                        self.assertEqual(result["evidence_validation"]["post_execution"]["status"], "PASS")
                        for mode in ("native", "mixed"):
                            self.assertEqual(len(result[mode]["cases"]), 8)
                            self.assertEqual(set(result[mode]["cache"]), {"image", "video"})
                            self.assertEqual(set(result[mode]["bad_media"]), {"image", "video"})
                            self.assertTrue(all(
                                item["http_status"] == 400 and item["fail_closed"]
                                for item in result[mode]["bad_media"].values()
                            ))
                        self.assertIn("flock -x /tmp/scheme3-p4-http.lock", result["reproduction_command"])
                        self.assertIn(str(output), result["reproduction_command"])
                        self.assertFalse(list(path.parent.glob(".report.*.tmp")))
                        reports[tag, backend] = path.read_bytes()
            self.assertEqual(len(reports), 4)
            self.assertEqual(len({Path(json.loads(value)["run_dir"]) for value in reports.values()}), 4)
            self.assertEqual(evidence.read_bytes(), evidence_bytes)

    def test_13_pre_attempt_and_post_execution_source_drift_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "repo"
            reference = _freeze_fixture(root)
            evidence = base / "evidence.json"
            evidence.write_text("{}", encoding="utf-8")
            profile = _profile_fixture(base / "fixtures", "qwen36-27b", "qwen36")

            pre_freeze = driver.load_source_freeze(reference, root=root)
            (root / "scripts/p4_qwen_http_runtime.py").write_text("pre-attempt drift\n", encoding="utf-8")
            with patch.object(driver, "_execute_pair_evidence") as execute:
                with self.assertRaisesRegex(driver.SourceFreezeError, "frozen source drift"):
                    driver.run_pair(
                        profile, "xgrammar", 1, pre_freeze,
                        output_root=base / "pre-output", evidence_path=evidence,
                    )
                execute.assert_not_called()
            self.assertFalse((base / "pre-output").exists())

            post_root = base / "post-repo"
            post_reference = _freeze_fixture(post_root, "post-freeze")
            post_freeze = driver.load_source_freeze(post_reference, root=post_root)
            real_verify = driver.verify_source_freeze

            def drift_before_post(freeze, *, phase):
                if phase == "post_execution":
                    (post_root / "src/mixed_tokenizer/vllm_reasoning.py").write_text(
                        "post-execution drift\n", encoding="utf-8"
                    )
                return real_verify(freeze, phase=phase)

            with (
                patch.object(driver, "_execute_pair_evidence", new=_synthetic_pair_evidence),
                patch.object(driver, "verify_source_freeze", side_effect=drift_before_post),
            ):
                result = driver.run_pair(
                    profile, "guidance", 2, post_freeze,
                    output_root=base / "post-output", evidence_path=evidence,
                )
            self.assertEqual(result["status"], "FAILED")
            self.assertEqual(result["freeze_validation"]["post_execution"]["status"], "FAILED")
            self.assertIn("SourceFreezeError", result["error"]["type"])
            disk = json.loads((Path(result["run_dir"]) / "report.json").read_text())
            self.assertEqual(disk["status"], "FAILED")
            self.assertNotEqual(disk["status"], "PASS")

    def test_14_total_evidence_drift_after_execution_prevents_pass(self) -> None:
        for scenario in ("changed", "deleted"):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary)
                root = base / "repo"
                freeze = driver.load_source_freeze(_freeze_fixture(root), root=root)
                evidence = base / "evidence.json"
                evidence.write_bytes(b"original-evidence")
                original_sha = driver.sha256(evidence)
                original_path = str(evidence.resolve())
                profile = _profile_fixture(base / "fixtures", "qwen38-27b-current", "qwen38")

                def change_evidence(profile, backend, run_dir, report, freeze):
                    _synthetic_pair_evidence(profile, backend, run_dir, report, freeze)
                    if scenario == "deleted":
                        evidence.unlink()
                    else:
                        evidence.write_bytes(b"changed-evidence")

                with patch.object(driver, "_execute_pair_evidence", new=change_evidence):
                    result = driver.run_pair(
                        profile, "xgrammar", 4, freeze,
                        output_root=base / "output", evidence_path=evidence,
                    )
                self.assertEqual(result["status"], "FAILED")
                self.assertEqual(result["evidence_sha256"], original_sha)
                self.assertEqual(result["evidence"], original_path)
                self.assertEqual(result["freeze_validation"]["post_execution"]["status"], "PASS")
                self.assertEqual(result["evidence_validation"]["post_execution"]["status"], "FAILED")
                expected_error = "unavailable" if scenario == "deleted" else "drift"
                self.assertIn(expected_error, result["error"]["message"])
                disk = json.loads((Path(result["run_dir"]) / "report.json").read_text())
                self.assertEqual(disk["status"], "FAILED")

    def test_15_attempt_and_report_are_never_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "repo"
            freeze = driver.load_source_freeze(_freeze_fixture(root), root=root)
            evidence = base / "evidence.json"
            evidence.write_text("{}", encoding="utf-8")
            profile = _profile_fixture(base / "fixtures", "qwen36-27b", "qwen36")
            output = base / "output"
            first = _run_synthetic_cell(profile, "xgrammar", 1, freeze, output, evidence)
            first_path = Path(first["run_dir"]) / "report.json"
            first_bytes = first_path.read_bytes()
            with patch.object(driver, "_execute_pair_evidence") as execute:
                with self.assertRaises(FileExistsError):
                    driver.run_pair(
                        profile, "xgrammar", 1, freeze,
                        output_root=output, evidence_path=evidence,
                    )
                execute.assert_not_called()
            self.assertEqual(first_path.read_bytes(), first_bytes)
            second = _run_synthetic_cell(profile, "xgrammar", 2, freeze, output, evidence)
            self.assertEqual(second["status"], "PASS")
            self.assertNotEqual(second["run_dir"], first["run_dir"])
            self.assertEqual(first_path.read_bytes(), first_bytes)

    def test_16_schema_and_execution_time_rebinding_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "repo"
            reference = _freeze_fixture(root)
            freeze = driver.load_source_freeze(reference, root=root)
            evidence_path = base / "evidence.json"
            evidence_path.write_text("{}", encoding="utf-8")
            evidence = {"path": str(evidence_path.resolve()), "sha256": driver.sha256(evidence_path)}
            profile = _profile_fixture(base / "fixtures", "qwen36-27b", "qwen36")
            result = _run_synthetic_cell(profile, "guidance", 9, freeze, base / "output", evidence_path)
            report_path = Path(result["run_dir"]) / "report.json"

            def validate(value, path=report_path, run_dir=Path(result["run_dir"])):
                driver.validate_execution_cell_report(
                    value, path, profile=profile, backend="guidance", attempt=9,
                    run_dir=run_dir, freeze=freeze, evidence=evidence,
                )

            validate(result)
            mutations = {
                "schema": ("schema", "wrong-schema"),
                "status": ("status", "FAIL"),
                "feature": ("feature", "F8"),
                "backend": ("backend", "xgrammar"),
                "attempt": ("attempt", True),
                "run_dir": ("run_dir", str(base)),
                "freeze_id": ("source_freeze", dict(reference, id="other-freeze")),
                "freeze_path": ("source_freeze", dict(reference, path=str(base / "other.json"))),
                "freeze_sha": ("source_freeze", dict(reference, sha256="0" * 64)),
                "evidence": ("evidence", str(base / "other-evidence.json")),
                "evidence_sha": ("evidence_sha256", "0" * 64),
                "scope": ("scope", "post-hoc replacement scope"),
            }
            for label, (field, value) in mutations.items():
                with self.subTest(rebinding=label):
                    changed = copy.deepcopy(result)
                    changed[field] = value
                    with self.assertRaises(driver.SourceFreezeError):
                        validate(changed)
            missing_post = copy.deepcopy(result)
            del missing_post["freeze_validation"]["post_execution"]
            with self.assertRaisesRegex(driver.SourceFreezeError, "post-execution"):
                validate(missing_post)
            same_as_evidence = copy.deepcopy(result)
            same_as_evidence["run_dir"] = str(evidence_path.parent)
            with self.assertRaisesRegex(driver.SourceFreezeError, "run_dir/evidence"):
                validate(same_as_evidence, path=evidence_path, run_dir=evidence_path.parent)

    def test_17_runtime_and_service_log_the_exact_freeze_identity(self) -> None:
        reference = {"id": "freeze-id", "path": "/tmp/freeze.json", "sha256": "a" * 64}
        encoded = json.dumps(reference)
        with patch.dict(os.environ, {"P4_QWEN_SOURCE_FREEZE_JSON": encoded}, clear=False):
            self.assertEqual(adapter._source_freeze_reference(), reference)
        for invalid in ("not-json", "{}", json.dumps(dict(reference, sha256="A" * 64))):
            with self.subTest(invalid=invalid):
                with patch.dict(os.environ, {"P4_QWEN_SOURCE_FREEZE_JSON": invalid}, clear=False):
                    with self.assertRaises(ValueError):
                        adapter._source_freeze_reference()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            deployment = root / "mixed-deployment"
            deployment.mkdir()
            timestamps = {text: [index + 1] for index, text in enumerate(driver.TIMESTAMP_TEXTS)}
            (deployment / "launch.json").write_text(json.dumps({"timestamp_token_ids": timestamps}))
            profile = driver.Profile("qwen38-27b-current", "qwen38", root / "native", root, root / "processor")
            _, environment = driver.service_command(profile, "native", "guidance", 18124, reference)
            self.assertEqual(json.loads(environment["P4_QWEN_SOURCE_FREEZE_JSON"]), reference)


    def test_18_llguidance_rust_required_sources_round_trip(self) -> None:
        required = {
            "../llguidance/parser/src/scheme3.rs",
            "../llguidance/parser/src/scheme3/wire.rs",
            "../llguidance/Cargo.lock",
            "../llguidance/rust-toolchain.toml",
        }
        self.assertTrue(required <= driver.REQUIRED_FREEZE_SOURCES)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            reference = _freeze_fixture(root, "llguidance-rust-positive")
            freeze = driver.load_source_freeze(reference, root=root)
            for name in required:
                self.assertIn(name, freeze.sources_sha256)
                self.assertEqual(
                    freeze.sources_sha256[name], driver.sha256(root / name)
                )
            verified = driver.verify_source_freeze(freeze, phase="post_execution")
            self.assertEqual(verified["status"], "PASS")
            for name in required:
                self.assertIn(name, verified["sources_sha256"])

    def test_19_llguidance_extra_binary_and_cargo_manifest_are_hashed(self) -> None:
        extras = {
            "../llguidance/parser/Cargo.toml": b"[package]\nname='scheme3-test'\n",
            "../llguidance/python/llguidance/_lib.abi3.so": bytes(range(256)) * 4,
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            reference = _freeze_fixture(root, "llguidance-extra-positive")
            manifest_path = Path(reference["path"])
            manifest = json.loads(manifest_path.read_text())
            for name, content in extras.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
                manifest["sources_sha256"][name] = driver.sha256(path)
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            reference["sha256"] = driver.sha256(manifest_path)
            freeze = driver.load_source_freeze(reference, root=root)
            for name, content in extras.items():
                self.assertEqual(
                    freeze.sources_sha256[name], hashlib.sha256(content).hexdigest()
                )
            verified = driver.verify_source_freeze(freeze, phase="post_execution")
            self.assertEqual(verified["status"], "PASS")
            self.assertTrue(set(extras) <= set(verified["sources_sha256"]))

    def test_20_freeze_traversal_and_symlink_escape_are_rejected(self) -> None:
        traversal = (
            "../llguidance/../vllm/vllm/platforms/cpu.py",
            "../llguidance/parser/../../outside.rs",
            "../vllm/../llguidance/parser/src/scheme3.rs",
            "scripts/../scripts/run_p4_qwen_http.py",
            "../llguidance//parser/src/scheme3.rs",
            "../llguidance/parser\\scheme3.rs",
        )
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / "repo"
            root.mkdir()
            for name in traversal:
                with self.subTest(traversal=name):
                    with self.assertRaises(driver.SourceFreezeError):
                        driver._freeze_source_path(name, root)

            outside = base / "outside.bin"
            outside.write_bytes(b"outside reviewed roots")
            for name in (
                "../llguidance/escape.bin",
                "../vllm/escape.py",
                "scripts/escape.py",
            ):
                with self.subTest(symlink_escape=name):
                    link = root / name
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(outside)
                    with self.assertRaisesRegex(
                        driver.SourceFreezeError, "resolves outside"
                    ):
                        driver._freeze_source_path(name, root)

            # Exercise the complete manifest loader, not only the path helper.
            root = base / "loader-repo"
            reference = _freeze_fixture(root, "llguidance-symlink-negative")
            manifest_path = Path(reference["path"])
            manifest = json.loads(manifest_path.read_text())
            extra = "../llguidance/python/llguidance/_lib.abi3.so"
            link = root / extra
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(outside)
            manifest["sources_sha256"][extra] = driver.sha256(outside)
            manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            reference["sha256"] = driver.sha256(manifest_path)
            with self.assertRaisesRegex(driver.SourceFreezeError, "resolves outside"):
                driver.load_source_freeze(reference, root=root)



if __name__ == "__main__":
    unittest.main()
