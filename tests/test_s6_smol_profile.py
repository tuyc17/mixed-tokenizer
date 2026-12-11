from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path

from mixed_tokenizer.build import construct_payload
from mixed_tokenizer.codec import decode_bytes, digest_json, encode_bytes
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.media import decode_media_envelope, envelope_from_ids
from mixed_tokenizer.transport import encode_envelope
from mixed_tokenizer.permutation import BytePermutation
from mixed_tokenizer.reference import load_reference
from mixed_tokenizer.runtime import MixedTokenizer

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/s6/SmolVLM2-256M-Instruct"
PROFILE = "smolvlm2-256m-instruct"


class SmolVLMProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = load_reference(SOURCE, PROFILE)
        cls.permutation = BytePermutation(bytes(range(256)))
        cls._payload = construct_payload(
            SOURCE, cls.permutation, "123e4567-e89b-42d3-a456-426614174000", model_profile=PROFILE
        )

    def payload(self):
        return copy.deepcopy(self._payload)

    def test_pinned_vocab_controls_and_exact_overlap(self):
        payload = self.payload()
        runtime = MixedTokenizer(
            {"payload": payload, "sha256": digest_json(payload)}
        )
        self.assertEqual(runtime.model_vocab_size, 49280)
        self.assertEqual(runtime.real_token_count, 49280)
        self.assertEqual(runtime.control_ids["generation_bos"], (0,))
        self.assertEqual(runtime.control_ids["generation_eos"], (49279,))
        self.assertEqual(runtime.control_ids["generation_pad"], (2,))
        self.assertEqual(runtime.control_ids["tokenizer_eos"], (49279,))
        self.assertTrue(set(range(17)) <= runtime.added_ids)
        self.assertIn(49190, runtime.added_ids)
        self.assertEqual(payload["added_overlap_policy"], "exact_model_overlap")
        self.assertEqual(payload["source"]["revision"], "9cda5c165b28c68a52e9bb542d2b89f0f6963709")

    def frontend_and_runtime(self):
        payload = self.payload()
        runtime = MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})
        frontend = TrustedFrontend(
            SOURCE,
            self.permutation,
            profile_id=payload["profile_id"],
            artifact_digest=digest_json(payload),
            permutation_commitment=payload["permutation_commitment"],
            model_profile=PROFILE,
        )
        return frontend, runtime

    def assert_native_ids(self, frontend, runtime, text):
        from transformers import AutoTokenizer

        native = AutoTokenizer.from_pretrained(
            "/mnt/d/models/SmolVLM2-256M-Instruct", local_files_only=True
        )
        envelope = frontend.prepare_text(text)
        mixed_ids = []
        for segment in envelope["segments"]:
            if segment["kind"] == "ordinary":
                mixed_ids.extend(runtime.encode_segment(decode_bytes(segment["bytes_b64"])))
            else:
                mixed_ids.append(runtime.accept_added_id(segment["id"]))
        self.assertEqual(mixed_ids, native.encode(text, add_special_tokens=False))

    def test_native_text_and_image_placeholder_id_parity(self):
        frontend, runtime = self.frontend_and_runtime()
        for text in (
            "Describe the image.",
            "Numbers 12 and 340; Unicode: 你好 café.",
            "Before <image> after <end_of_utterance>",
        ):
            self.assert_native_ids(frontend, runtime, text)

    def test_native_image_chat_render_and_id_parity(self):
        from transformers import AutoTokenizer

        frontend, runtime = self.frontend_and_runtime()
        native = AutoTokenizer.from_pretrained(
            "/mnt/d/models/SmolVLM2-256M-Instruct", local_files_only=True
        )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": "Describe 12 objects."},
            ],
        }]
        kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": False,
        }
        rendered = frontend.render_chat(messages)
        self.assertEqual(rendered, native.apply_chat_template(messages, **kwargs))
        envelope = frontend.prepare_chat(messages)
        mixed_ids = []
        for segment in envelope["segments"]:
            if segment["kind"] == "ordinary":
                mixed_ids.extend(runtime.encode_segment(decode_bytes(segment["bytes_b64"])))
            else:
                mixed_ids.append(runtime.accept_added_id(segment["id"]))
        native_ids = native.apply_chat_template(
            messages, **{**kwargs, "tokenize": True}
        )
        if not isinstance(native_ids, list):
            native_ids = native_ids["input_ids"]
        self.assertEqual(mixed_ids, native_ids)

    def test_image_v2_roundtrip_and_internal_replacement_ids(self):
        import numpy as np
        from PIL import Image

        frontend, runtime = self.frontend_and_runtime()
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "Describe it."}],
        }]
        image = Image.fromarray(np.full((32, 48, 3), 127, dtype=np.uint8))
        envelope = frontend.prepare_image_chat(messages, [image])
        self.assertEqual(envelope["format"], "mixed-input-v2")
        decoded = decode_media_envelope(serialize_envelope(envelope), runtime)
        self.assertEqual(decoded["multi_modal_data"]["image"].size, (48, 32))
        self.assertEqual(
            decoded["multi_modal_data"]["image"].tobytes(), image.tobytes()
        )
        native_text_ids = encode_envelope(
            serialize_envelope(frontend.prepare_chat(messages)), runtime
        )
        self.assertEqual(encode_envelope(decoded["prompt"], runtime), native_text_ids)
        controls = runtime.smolvlm_media
        replacement_ids = [
            controls["fake_image_token_id"],
            controls["global_image_token_id"],
            controls["image_token_id"],
            controls["newline_token_id"],
            controls["row_col_ids"][0],
        ]
        self.assertEqual(
            encode_envelope(envelope_from_ids(runtime, replacement_ids), runtime),
            replacement_ids,
        )

    def test_image_v2_malformed_media_and_links_fail_closed(self):
        import numpy as np
        from PIL import Image

        frontend, runtime = self.frontend_and_runtime()
        messages = [{
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": "Describe it."}],
        }]
        image = Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8))
        original = frontend.prepare_image_chat(messages, [image])
        cases = []
        wrong_digest = copy.deepcopy(original)
        wrong_digest["media"][0]["sha256"] = "0" * 64
        cases.append(wrong_digest)
        wrong_shape = copy.deepcopy(original)
        wrong_shape["media"][0]["shape"] = [16, 16, 4]
        cases.append(wrong_shape)
        missing_link = copy.deepcopy(original)
        image_id = runtime.smolvlm_media["image_token_id"]
        missing_link["segments"] = [
            row for row in missing_link["segments"]
            if not (row["kind"] == "added" and row["id"] == image_id)
        ]
        cases.append(missing_link)
        unsupported_video = copy.deepcopy(original)
        unsupported_video["media"][0]["modality"] = "video"
        cases.append(unsupported_video)
        for envelope in cases:
            with self.subTest(case=envelope["media"][0]["modality"]):
                with self.assertRaises(ValueError):
                    decode_media_envelope(serialize_envelope(envelope), runtime)
        noncanonical = "mixed-input-v2:" + json.dumps(original, sort_keys=True)
        with self.assertRaisesRegex(ValueError, "canonical"):
            decode_media_envelope(noncanonical, runtime)

    def test_overlap_is_not_a_generic_duplicate_escape(self):
        payload = self.payload()
        payload.pop("added_overlap_policy")
        with self.assertRaisesRegex(ValueError, "overlap|duplicate"):
            MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})

        payload = self.payload()
        row = next(row for row in payload["added_tokens"] if row["id"] == 0)
        row["bytes"] = encode_bytes(b"not-the-model-token")
        with self.assertRaisesRegex(ValueError, "exact"):
            MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})


    def test_video_components_match_native_hf_replacement_ids(self):
        import torch
        from transformers import AutoProcessor, AutoTokenizer
        from transformers.video_utils import VideoMetadata
        from mixed_tokenizer.media import video_target_envelope

        frontend, runtime = self.frontend_and_runtime()
        native = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
        processor = AutoProcessor.from_pretrained(SOURCE, local_files_only=True)
        self.assertEqual(
            encode_envelope(video_target_envelope(runtime), runtime),
            native.encode("<video>", add_special_tokens=False),
        )
        video = runtime.smolvlm_video
        media = runtime.smolvlm_media
        for frame_count, fps in ((1, 2.0), (2, 2.0), (4, 2.0), (4, 0.5)):
            metadata = VideoMetadata(
                total_num_frames=frame_count,
                fps=fps,
                duration=frame_count / fps,
                frames_indices=list(range(frame_count)),
                height=64,
                width=64,
            )
            replacement = processor.replace_video_token(
                {
                    "pixel_values": torch.zeros(1, frame_count, 3, 64, 64),
                    "video_metadata": [metadata],
                },
                0,
            )
            expected = native.encode(replacement, add_special_tokens=False)
            ids = list(video["intro_prefix_ids"][f"{frame_count}:{int(metadata.duration)}"])
            structure = [
                media["fake_image_token_id"], media["global_image_token_id"],
                *([media["image_token_id"]] * 64), media["fake_image_token_id"],
            ]
            for index in range(frame_count):
                if index:
                    ids.extend(video["frame_prefix_ids"][int(index / fps)])
                ids.extend(structure)
            ids.extend(video["outro_ids"])
            self.assertEqual(ids, expected)
            self.assertEqual(ids.count(media["image_token_id"]), frame_count * 64)

    def test_video_transport_roundtrip_and_strict_rejections(self):
        import numpy as np
        from mixed_tokenizer.media import serialize_media_envelope, validate_video_metadata

        frontend, runtime = self.frontend_and_runtime()
        frames = np.arange(2 * 64 * 64 * 3, dtype=np.uint8).reshape(2, 64, 64, 3)
        metadata = {
            "total_num_frames": 2, "fps": 2.0, "duration": 1.0,
            "frames_indices": [0, 1], "height": 64, "width": 64,
        }
        envelope = frontend.prepare_video("<video>\nDescribe.", frames, metadata)
        decoded = decode_media_envelope(serialize_media_envelope(envelope), runtime)
        actual_frames, actual_metadata = decoded["multi_modal_data"]["video"]
        self.assertTrue(np.array_equal(actual_frames, frames))
        self.assertEqual(actual_metadata, {
            **metadata, "fps": 2.0, "duration": 1.0,
        })
        bad = copy.deepcopy(envelope)
        bad["media"][0]["metadata"]["fps"] = 3.0
        with self.assertRaisesRegex(ValueError, "duration"):
            decode_media_envelope(serialize_media_envelope(bad), runtime)
        bad = copy.deepcopy(envelope)
        bad["media"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest"):
            decode_media_envelope(serialize_media_envelope(bad), runtime)
        bad = copy.deepcopy(envelope)
        bad["segments"] = frontend.prepare_text("Describe.")["segments"]
        with self.assertRaisesRegex(ValueError, "placeholder"):
            decode_media_envelope(serialize_media_envelope(bad), runtime)
        with self.assertRaisesRegex(ValueError, "startswith|placeholder"):
            frontend.prepare_video("User: <video>", frames, metadata)
        with self.assertRaisesRegex(ValueError, "metadata|bounds|frames"):
            validate_video_metadata({**metadata, "frames_indices": [0, 2]}, [2, 64, 64, 3])
        one_frame = {
            "total_num_frames": 1, "fps": 2.0, "duration": 0.5,
            "frames_indices": [0], "height": 1, "width": 1,
        }
        for key in ("total_num_frames", "height", "width"):
            with self.subTest(json_bool=key):
                with self.assertRaisesRegex(ValueError, "integer"):
                    validate_video_metadata({**one_frame, key: True}, [1, 1, 1, 3])
        with self.assertRaisesRegex(ValueError, "integer list"):
            validate_video_metadata(
                {**one_frame, "frames_indices": [False]}, [1, 1, 1, 3]
            )

    def test_service_command_enables_video_without_original_tokenizer(self):
        import tempfile
        from mixed_tokenizer.codec import canonical_json
        from mixed_tokenizer.deployment import build_tokenizer_deployment, file_digest
        from mixed_tokenizer.service import (
            SERVICE_FORMAT, SMOLVLM_MODEL_FILES, service_command,
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = root / "mixed_tokenizer.json"
            payload = self.payload()
            artifact.write_bytes(canonical_json({"payload": payload, "sha256": digest_json(payload)}))
            deployment = root / "service"
            model = deployment / "model"
            model.mkdir(parents=True)
            for name in SMOLVLM_MODEL_FILES:
                source = (SOURCE / name).read_bytes() if name == "config.json" else name.encode()
                (model / name).write_bytes(source)
            build_tokenizer_deployment(artifact, deployment / "tokenizer")
            launch = {
                "format": SERVICE_FORMAT,
                "model": "model",
                "tokenizer": "tokenizer",
                "tokenizer_mode": "mixed_bytes",
                "served_model_name": "mixed-tiny",
                "max_model_len": 4096,
                "max_num_batched_tokens": 4096,
                "max_num_seqs": 1,
                "dtype": "float32",
                "model_files_sha256": {
                    name: file_digest(model / name) for name in SMOLVLM_MODEL_FILES
                },
            }
            (deployment / "launch.json").write_bytes(canonical_json(launch))
            command = service_command(deployment, 8127)
            index = command.index("--limit-mm-per-prompt")
            self.assertEqual(json.loads(command[index + 1]), {"image": 2, "video": 1})
            self.assertTrue((deployment / "tokenizer" / "mixed_tokenizer.json").is_file())
            for name in ("tokenizer.model", "vocab.json", "merges.txt", "added_tokens.json"):
                self.assertFalse((deployment / "tokenizer" / name).exists())

    def test_video_target_bytes_cannot_be_substituted(self):
        payload = self.payload()
        payload["smolvlm_video"]["target_mixed_bytes_b64"] = encode_bytes(b"not-video")
        with self.assertRaisesRegex(ValueError, "target bytes/IDs"):
            MixedTokenizer({"payload": payload, "sha256": digest_json(payload)})


if __name__ == "__main__":
    unittest.main()