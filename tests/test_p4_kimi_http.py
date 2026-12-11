"""Focused offline tests for the scoped Kimi P4 HTTP implementation."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from mixed_tokenizer.codec import canonical_json
from run_p4_kimi_http import (
    ARTIFACTS, CHUNK_PROMPTS, FINAL_REPORT, K3_LITERALS, K3_TEMPLATE, LOCK,
    NATIVE_REPORT, NATIVE_REPORT_SHA256, NATIVE_REVIEW, NATIVE_REVIEW_SHA256,
    PROFILES, Profile, make_media_cases, malformed_payload, native_tokenizer, encode_native,
    execute_request,
    reproduction_command, response_chunk_text, service_command, service_launch_bindings,
    read_attempt_report,
    sha256, transform_state,
    structured_validation_ids, without_trailing_generation_eos, worker_source_evidence,
)
from p4_kimi_http_runtime import (
    PREdecoded_PREFIX, _replace_sequence, decode_predecoded_video,
    encode_predecoded_video,
)
import p4_kimi_http_runtime as runtime


class KimiHTTPWeightTests(unittest.TestCase):
    def test_real_native_weights_transform_and_invert_for_both_profiles(self):
        import torch
        from safetensors import safe_open

        for profile in PROFILES.values():
            with self.subTest(profile=profile.name):
                with safe_open(str(profile.native / "model.safetensors"), framework="pt", device="cpu") as handle:
                    native = {name: handle.get_tensor(name) for name in handle.keys()}
                order = list(range(32))
                order = order[1:] + order[:1]
                mixed, rules = transform_state(native, order)
                self.assertNotEqual(order, list(range(32)))
                self.assertGreaterEqual(len(rules), 20)
                self.assertIn("language_model.model.embed_tokens.weight", rules)
                self.assertIn("language_model.lm_head.weight", rules)
                self.assertIn("mm_projector.linear_2.weight", rules)
                self.assertTrue(any(name.endswith("self_attn.o_proj.weight") for name in rules))
                attention_name = next(name for name in rules if name.endswith("self_attn.o_proj.weight"))
                self.assertEqual(rules[attention_name], [0])
                probe = torch.randn(32, generator=torch.Generator().manual_seed(17))
                torch.testing.assert_close(
                    mixed[attention_name] @ probe,
                    (native[attention_name] @ probe)[torch.tensor(order)],
                    rtol=0.0, atol=0.0,
                )
                inverse = torch.empty(32, dtype=torch.long)
                inverse[torch.tensor(order)] = torch.arange(32)
                byte_changed = 0
                for name, original in native.items():
                    restored = mixed[name].clone()
                    for dim in reversed(rules.get(name, [])):
                        restored = torch.index_select(restored, dim, inverse)
                    self.assertTrue(torch.equal(restored, original), name)
                    if name not in rules:
                        self.assertTrue(torch.equal(mixed[name], original), name)
                    byte_changed += not torch.equal(mixed[name], original)
                self.assertGreaterEqual(byte_changed, 10)

                token_id = 7
                embed_name = "language_model.model.embed_tokens.weight"
                self.assertTrue(torch.equal(
                    mixed[embed_name][token_id], native[embed_name][token_id, order]
                ))
                hidden = torch.linspace(-0.7, 0.9, 32, dtype=torch.float32)
                permuted_hidden = hidden[order]
                native_logits = hidden @ native["language_model.lm_head.weight"].T
                mixed_logits = permuted_hidden @ mixed["language_model.lm_head.weight"].T
                torch.testing.assert_close(mixed_logits, native_logits, rtol=2e-5, atol=2e-6)
                if profile.name == "kimi-k26":
                    self.assertTrue(any("w13_weight" in name for name in rules))
                    self.assertTrue(any("w2_weight" in name for name in rules))
                else:
                    kda_name = "language_model.model.layers.0.self_attn.in_proj_qkvgfab.weight"
                    native_projection = hidden @ native[kda_name].T
                    mixed_projection = permuted_hidden @ mixed[kda_name].T
                    torch.testing.assert_close(mixed_projection, native_projection, rtol=2e-5, atol=2e-6)
                    conv_names = [name for name in native if name.endswith("self_attn.conv1d.weight")]
                    self.assertEqual(len(conv_names), 3)
                    for conv_name in conv_names:
                        shards = runtime._expand_packed_kda_conv1d(conv_name, native[conv_name])
                        self.assertEqual(len(shards), 3)
                        self.assertEqual([name.rsplit(".", 2)[-2] for name, _ in shards],
                                         ["q_conv1d", "k_conv1d", "v_conv1d"])
                        reconstructed = torch.cat([value for _, value in shards], dim=0)
                        self.assertTrue(torch.equal(reconstructed, native[conv_name]))
                    w13_names = [name for name in native if name.endswith("routed_experts.w13_weight")]
                    w2_names = [name for name in native if name.endswith("routed_experts.w2_weight")]
                    self.assertEqual((len(w13_names), len(w2_names)), (3, 3))
                    for packed_name in w13_names:
                        shards = runtime._expand_packed_kimi_expert(packed_name, native[packed_name])
                        self.assertEqual(len(shards), 8)
                        reconstructed = torch.stack([
                            torch.cat((shards[2 * expert][1], shards[2 * expert + 1][1]), dim=0)
                            for expert in range(4)
                        ])
                        self.assertTrue(torch.equal(reconstructed, native[packed_name]))
                    for packed_name in w2_names:
                        shards = runtime._expand_packed_kimi_expert(packed_name, native[packed_name])
                        self.assertEqual(len(shards), 4)
                        reconstructed = torch.stack([value for _, value in shards])
                        self.assertTrue(torch.equal(reconstructed, native[packed_name]))
                    self.assertFalse(any("w13_weight" in name or "w2_weight" in name for name in rules))
                    self.assertTrue(any(name.endswith("routed_expert_down_proj.weight") for name in rules))
                    self.assertTrue(any(name.endswith("routed_expert_up_proj.weight") for name in rules))
                    self.assertTrue(any(name.endswith("block_sparse_moe.gate.weight") for name in rules))
                    self.assertTrue(any(name.endswith("in_proj_qkvgfab.weight") for name in rules))
                    self.assertFalse(any(name.endswith("f_b_proj.weight") or name.endswith("dt_bias") for name in rules))
                    self.assertIn("mm_projector.post_norm.weight", rules)
                self.assertNotIn("mm_projector.pre_norm.weight", rules)


class KimiHTTPRuntimeTests(unittest.TestCase):
    def test_predecoded_rgb_roundtrip_and_fail_closed_digest(self):
        from vllm.exceptions import VLLMValidationError

        base = np.arange(28 * 28 * 3, dtype=np.int32).reshape(28, 28, 3)
        chunks = []
        for chunk_index in range(2):
            chunks.append([
                Image.fromarray(((base + chunk_index * 19 + frame * 7) % 256).astype(np.uint8), mode="RGB")
                for frame in range(4)
            ])
        url = encode_predecoded_video(chunks, list(CHUNK_PROMPTS))
        bindings = {CHUNK_PROMPTS[0]: [11], CHUNK_PROMPTS[1]: [12]}
        environment = {
            "P4_KIMI_NATIVE_TEXT_IDS": json.dumps(bindings),
            "P4_KIMI_VIDEO_PLACEHOLDER_IDS": "[13]",
        }
        with patch.dict(os.environ, environment, clear=False):
            media = decode_predecoded_video(url)
            self.assertEqual(len(media.media), 2)
            self.assertEqual([len(chunk["video_chunk"]) for chunk in media.media], [4, 4])
            for source, restored in zip(chunks, media.media, strict=True):
                for expected, actual in zip(source, restored["video_chunk"], strict=True):
                    self.assertTrue(np.array_equal(np.asarray(expected), np.asarray(actual)))
            self.assertFalse(media.media[0]["prompt"] != CHUNK_PROMPTS[0])
            import base64
            raw = base64.b64decode(url[len(PREdecoded_PREFIX):], validate=True)
            payload = json.loads(raw)
            payload["chunks"][0]["frames"][0]["sha256"] = "0" * 64
            malformed = PREdecoded_PREFIX + base64.b64encode(canonical_json(payload)).decode("ascii")
            with self.assertRaises(VLLMValidationError):
                decode_predecoded_video(malformed)
            with self.assertRaises(VLLMValidationError):
                decode_predecoded_video(PREdecoded_PREFIX + "!!!")

    def test_native_stream_restores_delta_text_and_requests_stop_text(self):
        profile = PROFILES["kimi-k3"]
        reference = native_tokenizer(profile, profile.native)
        content_ids = encode_native(reference, "答案")
        output_ids = content_ids + [163585]
        prompt_ids = encode_native(reference, "prefix")
        expected = reference.decode(output_ids, skip_special_tokens=False)
        captured = {}
        events = [
            {
                "prompt_token_ids": prompt_ids,
                "choices": [{
                    "index": 0, "delta": {"content": "答案"},
                    "token_ids": content_ids, "finish_reason": None,
                }],
            },
            {
                "choices": [{
                    "index": 0, "delta": {"content": "[EOS]"},
                    "token_ids": [163585], "finish_reason": "stop",
                    "stop_reason": 163585,
                }],
            },
        ]
        def fake_stream(base, path, payload):
            captured.update(payload)
            return events

        with patch("run_p4_kimi_http.http_stream", fake_stream):
            case = execute_request(
                "native", "http://unused", {"messages": []}, stream=True, constrained=False,
                grammar_handle=None, mapping=None, reference_tokenizer=reference,
            )
        self.assertEqual(case["output_ids"], output_ids)
        self.assertEqual(case["response_text"], expected)
        # Stock native display applies spaces_between_special_tokens=True;
        # parsed/full-decode text remains a separate, unchanged oracle.
        self.assertEqual(case["restored_text"], "答案 [EOS]")
        self.assertEqual(case["native_display_text"], "答案 [EOS]")
        self.assertEqual(case["response_prompt_token_ids"], prompt_ids)
        self.assertTrue(case["native_response_text_matches_oracle"])
        self.assertTrue(captured["include_stop_str_in_output"])

    def test_video_placeholder_replacement_is_exactly_once(self):
        self.assertEqual(_replace_sequence([1, 8, 9, 2], [8, 9], [4, 5]), [1, 4, 5, 2])
        for values in ([1, 2], [8, 9, 1, 8, 9]):
            with self.assertRaises(ValueError):
                _replace_sequence(values, [8, 9], [4])

    def test_mixed_tokenizer_trust_flag_is_exact_path_scoped(self):
        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
        deployment = PROFILES["kimi-k26"].output / "mixed-deployment/tokenizer"
        with patch.object(runtime, "PROFILE", "kimi-k26"):
            runtime._patch_mixed_tokenizer_and_renderer()
        with patch.dict(os.environ, {"P4_KIMI_MIXED_DEPLOYMENT": str(deployment)}):
            loaded = MixedVllmTokenizer.from_pretrained(
                str(deployment), trust_remote_code=True,
            )
            self.assertTrue(loaded.mixed.profile_id)
            with self.assertRaises(ValueError):
                MixedVllmTokenizer.from_pretrained("/tmp/not-the-pinned-deployment", trust_remote_code=True)

    def test_native_chat_explicit_jinja_matches_native_renderer(self):
        from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer
        profile = PROFILES["kimi-k26"]
        model = profile.output / "native-model"
        server_tokenizer = KimiTikTokenTokenizer.from_pretrained(str(model), local_files_only=True)
        self.assertEqual(tuple(server_tokenizer._grammar_stop_token_ids), (163585, 163586))
        reference = native_tokenizer(profile, model)
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "video"},
            {"type": "text", "text": "Describe the supplied visual input."},
        ]}]
        expected = reference.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        runtime._patch_native_chat_batch()
        server_tokenizer._chat_tokenizer = object()  # explicit Jinja must still bypass this sentinel
        actual = server_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            chat_template=server_tokenizer.chat_template,
        )
        self.assertEqual(actual, expected)
        self.assertEqual(encode_native(server_tokenizer, actual), encode_native(reference, expected))

    def test_mixed_engine_terminal_union_is_validated(self):
        environment = {
            "P4_KIMI_GENERATION_EOS_IDS": "[163586]",
            "P4_KIMI_TOKENIZER_EOS_IDS": "[163585]",
            "P4_KIMI_ENGINE_EOS_IDS": "[163585,163586]",
        }
        original = {"eos_token_id": 163586, "max_length": 262144}
        with patch.dict(os.environ, environment):
            adjusted = runtime._mixed_engine_generation(original)
            self.assertEqual(adjusted["eos_token_id"], [163585, 163586])
            self.assertEqual(adjusted["max_length"], 262144)
            self.assertEqual(original["eos_token_id"], 163586)
            with self.assertRaises(ValueError):
                runtime._mixed_engine_generation({"eos_token_id": 1})
            with patch.dict(os.environ, {"P4_KIMI_ENGINE_EOS_IDS": "[163586]"}):
                with self.assertRaises(ValueError):
                    runtime._mixed_engine_generation(original)

    def test_truncated_direct_report_is_preserved_as_interrupted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = root / "direct" / "attempt1"
            run.mkdir(parents=True)
            path = run / "report.json"
            path.write_bytes(b"")
            profile = Profile("kimi-k3", "kimi3", root / "native", root, "0" * 64)
            record = read_attempt_report(path, profile)
            self.assertEqual(record["status"], "INVALID_INTERRUPTED")
            self.assertEqual(record["attempt"], 1)
            self.assertEqual(record["report_sha256"], hashlib.sha256(b"").hexdigest())
            self.assertEqual(path.read_bytes(), b"")

    def test_global_worker_source_freeze_is_bound(self):
        evidence = worker_source_evidence()
        self.assertEqual(len(evidence), 3)
        self.assertTrue(all(item["matches_global_freeze"] for item in evidence))
        self.assertTrue(all(item["size_bytes"] > 0 for item in evidence))

    def test_stream_chat_delta_is_not_masked_by_empty_text(self):
        choice = {"text": "", "delta": {"content": " Paris"}}
        self.assertEqual(response_chunk_text("native", choice), " Paris")
        self.assertEqual(response_chunk_text("mixed", choice), "")
        self.assertEqual(response_chunk_text("native", {"delta": {"content": None}}), "")
        self.assertEqual(response_chunk_text("mixed", {"text": "carrier"}), "carrier")

    def test_json_stop_trim_is_separate_from_emitted_byte_oracle(self):
        profile = PROFILES["kimi-k26"]
        tokenizer = native_tokenizer(profile, profile.output / "native-model")
        json_ids = encode_native(tokenizer, '{"city":"Paris"}')
        self.assertEqual(structured_validation_ids(json_ids + [163585, 163586], tokenizer), json_ids)
        self.assertEqual(structured_validation_ids(json_ids + [163586], tokenizer), json_ids)
        self.assertEqual(without_trailing_generation_eos(json_ids + [163586]), json_ids)
        self.assertEqual(without_trailing_generation_eos(json_ids + [163585]), json_ids + [163585])
        self.assertEqual(
            without_trailing_generation_eos(json_ids + [163585, 163586]),
            json_ids + [163585],
        )

    def test_http_mla_kernel_policy_is_profile_scoped(self):
        for profile, expected in (("kimi-k3", 128), ("kimi-k26", 16)):
            with patch.object(runtime, "PROFILE", profile):
                runtime._patch_tiny_mla_backend()
                backend = getattr(runtime, "KIMI_HTTP_CPU_MLA")
                self.assertEqual(backend.get_supported_kernel_block_sizes(), [expected])
                if profile == "kimi-k3":
                    self.assertTrue(backend.supports_block_size(128))
                    self.assertFalse(backend.supports_block_size(16))
                else:
                    self.assertTrue(backend.supports_block_size(16))
                    self.assertTrue(backend.supports_block_size(128))

    def test_tiny_mla_block_16_and_128_match_independent_reference(self):
        import types
        import torch
        from vllm.model_executor.models.kimi_k25_cpu_mla import KimiCPUMLAImpl

        impl = object.__new__(KimiCPUMLAImpl)
        impl.kv_lora_rank = 16
        impl.qk_rope_head_dim = 8
        impl.kv_cache_dtype = "auto"
        impl.dcp_world_size = 1
        impl.scale = 0.125
        generator = torch.Generator().manual_seed(91)
        q = torch.randn((1, 2, 24), generator=generator)
        sequence = torch.randn((20, 24), generator=generator)
        outputs = []
        for block_size, table, block_ids in ((16, [7, 11], (7, 11)), (128, [5], (5,))):
            blocks = max(block_ids) + 1
            cache = torch.zeros((blocks, 1, block_size, 24))
            for position in range(20):
                block_index, offset = divmod(position, block_size)
                cache[table[block_index], 0, offset] = sequence[position]
            metadata = types.SimpleNamespace(
                decode=types.SimpleNamespace(
                    seq_lens=torch.tensor([20], dtype=torch.int64),
                    block_table=torch.tensor([table], dtype=torch.int64),
                ),
                num_decodes=1, num_decode_tokens=1, num_reqs=1,
            )
            output, lse = impl.forward_mqa(q, cache, metadata, None)
            self.assertIsNone(lse)
            outputs.append(output)
        scores = torch.einsum("hd,sd->hs", q[0], sequence) * impl.scale
        probabilities = torch.softmax(scores, dim=-1)
        expected = torch.einsum("hs,sd->hd", probabilities, sequence[:, :16]).unsqueeze(0)
        for output in outputs:
            torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)
        self.assertTrue(torch.equal(outputs[0], outputs[1]))

    def test_non_predecoded_k26_video_never_delegates_to_codec(self):
        import asyncio
        from vllm.exceptions import VLLMValidationError
        from vllm.multimodal.media.connector import MediaConnector

        names = ("fetch_video", "fetch_video_async", "fetch_image", "fetch_image_async")
        originals = {name: getattr(MediaConnector, name) for name in names}
        try:
            with patch.object(runtime, "PROFILE", "kimi-k26"):
                runtime._patch_media()
                with self.assertRaises(VLLMValidationError):
                    MediaConnector.fetch_video(object(), "https://invalid.example/video")
                with self.assertRaises(VLLMValidationError):
                    asyncio.run(MediaConnector.fetch_video_async(
                        object(), "https://invalid.example/video"
                    ))
        finally:
            for name, original in originals.items():
                setattr(MediaConnector, name, original)

    def test_guarded_kernel_rebinding_preserves_valid_targets(self):
        import sys
        import types

        name = "_p4_kimi_rebind_unit"
        module = types.ModuleType(name)

        def original():
            raise AssertionError("unit sentinel must not execute")

        wrapper = object()

        class Owner:
            pass

        class NonMappingDict:
            @property
            def __dict__(self):
                return self

        owner = Owner()
        owner.kernel = original
        owner._kernel_arg_names = ("stale",)
        module.original_alias = original
        module.owner = owner
        module.non_mapping = NonMappingDict()
        sys.modules[name] = module
        try:
            runtime._safe_rebind_kernels([(original, wrapper)])
            self.assertIs(module.original_alias, wrapper)
            self.assertIs(owner.kernel, wrapper)
            self.assertNotIn("_kernel_arg_names", owner.__dict__)
        finally:
            sys.modules.pop(name, None)

    def test_k3_template_and_legacy_literals_are_real_xtml(self):
        close = "<|" + "close|>"
        self.assertEqual(K3_LITERALS["think_close"], close + "think<|sep|>")
        self.assertEqual(K3_LITERALS["response_close"], close + "response<|sep|>")
        self.assertIn('message role="assistant"', K3_TEMPLATE)
        self.assertIn("<|kimi_image_placeholder|>", K3_TEMPLATE)
        self.assertIn("<|end_of_msg|>", K3_TEMPLATE)
        self.assertNotIn("@CLOSE@", K3_TEMPLATE)

    def test_k26_frontend_mirrors_native_expanded_chunk_prompt(self):
        profile = PROFILES["kimi-k26"]
        build = json.loads((profile.output / "build-manifest.json").read_text())
        media = next(iter(make_media_cases(profile, build).values()))
        ids = media["native_prompt_token_ids"]
        self.assertEqual(ids, media["mixed_prompt_token_ids"])
        self.assertEqual(len(ids), 39)
        expanded = [*build["launch"]["chunk_prompt_ids"][0],
                    *build["launch"]["chunk_prompt_ids"][1]]
        placeholder = build["launch"]["video_placeholder_ids"]
        self.assertEqual(sum(ids[i:i + len(expanded)] == expanded
                             for i in range(len(ids) - len(expanded) + 1)), 1)
        self.assertEqual(sum(ids[i:i + len(placeholder)] == placeholder
                             for i in range(len(ids) - len(placeholder) + 1)), 0)
        launch = service_launch_bindings(build, profile)
        environment = {
            "P4_KIMI_NATIVE_TEXT_IDS": json.dumps(launch["native_text_ids"]),
            "P4_KIMI_VIDEO_PLACEHOLDER_IDS": json.dumps(launch["video_placeholder_ids"]),
            "P4_KIMI_CHUNK_PROMPT_IDS": json.dumps(launch["chunk_prompt_ids"]),
        }
        from mixed_tokenizer import media as media_module
        from mixed_tokenizer.runtime import MixedTokenizer
        with patch.object(runtime, "PROFILE", "kimi-k26"), patch.dict(os.environ, environment):
            runtime._patch_mixed_tokenizer_and_renderer()
            decoded = media_module.decode_media_envelope(
                media["mixed_envelope"], MixedTokenizer.from_file(build["artifact"])
            )
        chunks = decoded["multi_modal_data"]["vision_chunk"]
        self.assertEqual(len(chunks), 3)
        self.assertEqual([item["prompt"] for item in chunks[1:]], list(CHUNK_PROMPTS))

    def test_real_launch_adds_k26_image_dummy_without_manifest_rewrite(self):
        profile = PROFILES["kimi-k26"]
        manifest = profile.output / "build-manifest.json"
        before = sha256(manifest)
        build = json.loads(manifest.read_text())
        launch = service_launch_bindings(build, profile)
        self.assertEqual(launch["generation_eos_ids"], [163586])
        self.assertEqual(launch["tokenizer_eos_ids"], [163585])
        self.assertEqual(launch["engine_eos_ids"], [163585, 163586])
        dummy = "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"
        self.assertTrue(launch["native_text_ids"][dummy])
        self.assertEqual(launch["native_text_oracle"][dummy], dummy)
        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
        mixed_tokenizer = MixedVllmTokenizer(profile.output / "mixed-deployment/tokenizer")
        carrier_pad = mixed_tokenizer.decode(163605)
        for count in range(1, 4):
            self.assertEqual(launch["native_text_ids"][carrier_pad * count], [163605] * count)
        for text, ids in build["launch"]["native_text_ids"].items():
            self.assertEqual(launch["native_text_ids"][text], ids)
        self.assertEqual(sha256(manifest), before)

    @patch("run_p4_kimi_http.service_launch_bindings")
    def test_scoped_server_commands_and_lock_reproduction(self, mocked_bindings):
        mocked_bindings.side_effect = lambda build, profile: copy.deepcopy(build["launch"])
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            profile = Profile("kimi-k26", "test", output / "native", output, "0" * 64)
            build = {"launch": {
                "native_text_ids": {CHUNK_PROMPTS[0]: [1], CHUNK_PROMPTS[1]: [2]},
                "image_placeholder_ids": [], "video_placeholder_ids": [3],
                "chunk_prompt_ids": [[4], [5]],
                "generation_eos_ids": [163586], "tokenizer_eos_ids": [163585],
                "engine_eos_ids": [163585, 163586],
            }}
            for mode in ("native", "mixed"):
                command, environment = service_command(build, profile, mode, "guidance", 18080)
                self.assertIn("float32", command)
                self.assertIn('{"vision_chunk":3}', command)
                self.assertEqual(command[command.index("--chat-template-content-format") + 1], "openai")
                self.assertNotIn("--speculative-config", command)
                self.assertEqual(environment["P4_KIMI_HTTP"], "kimi-k26")
                self.assertEqual(command[command.index("--attention-backend") + 1], "KIMI_HTTP_CPU_MLA")
                if mode == "native":
                    self.assertIn("hf", command)
                    self.assertNotIn("mixed_tokenizer.service_guard.MixedRequestGuard", command)
                    self.assertNotIn("P4_KIMI_MIXED_DEPLOYMENT", environment)
                else:
                    self.assertIn("mixed_bytes", command)
                    self.assertIn("mixed_tokenizer.service_guard.MixedRequestGuard", command)
                    self.assertEqual(environment["P4_KIMI_MIXED_DEPLOYMENT"],
                                     str(profile.output / "mixed-deployment/tokenizer"))
                    self.assertEqual(json.loads(environment["P4_KIMI_ENGINE_EOS_IDS"]),
                                     [163585, 163586])
            k3 = Profile("kimi-k3", "test3", output / "native3", output / "out3", "1" * 64)
            k3_command, k3_environment = service_command(build, k3, "native", "xgrammar", 18081)
            self.assertIn("--no-enable-prefix-caching", k3_command)
            self.assertEqual(k3_command[k3_command.index("--block-size") + 1], "128")
            self.assertEqual(k3_environment["VLLM_KIMI_K3_GEMM_AR"], "0")
            self.assertEqual(k3_environment["VLLM_ENABLE_GEMM_RS"], "0")
            self.assertEqual(k3_command[k3_command.index("--attention-backend") + 1], "KIMI_HTTP_CPU_MLA")
            self.assertTrue(any(part.endswith("chat_template.jinja") for part in k3_command))
            reproduction = reproduction_command(profile, "xgrammar", 3)
            self.assertIn(f"flock -x {LOCK}", reproduction)
            self.assertIn("--attempt 3", reproduction)

    def test_malformed_native_and_mixed_payloads_do_not_inject_outputs(self):
        media = {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "valid-looking"}, "uuid": "image"},
                {"type": "video_url", "video_url": {"url": "valid-looking"}, "uuid": "video"},
            ]}],
            "mixed_envelope": "mixed-input-v2:" + canonical_json({
                "format": "mixed-input-v2", "profile_id": "kimi-k26",
                "artifact_sha256": "1" * 64, "segments": [],
                "media": [
                    {"modality": "image", "shape": [28, 28, 3], "data_b64": "", "sha256": "2" * 64},
                    {"modality": "video_chunk", "shape": [4, 28, 28, 3], "data_b64": "",
                     "sha256": "3" * 64, "prompt": CHUNK_PROMPTS[0]},
                ],
            }).decode(),
        }
        for mode in ("native", "mixed"):
            for modality in ("image", "video"):
                result = malformed_payload(mode, media, modality)
                serialized = json.dumps(result)
                self.assertNotIn("embedding", serialized)
                self.assertNotIn("output_ids", serialized)
                self.assertNotIn("pixel_values", serialized)
                if mode == "mixed":
                    self.assertTrue(any(item["sha256"] == "0" * 64 for item in json.loads(
                        result["prompt"][len("mixed-input-v2:"):]
                    )["media"]))


class KimiHTTPFinalEvidenceTests(unittest.TestCase):
    def test_frozen_native_v7_binding(self):
        self.assertEqual(NATIVE_REPORT.name, "kimi-fixtures-v7.json")
        self.assertEqual(sha256(NATIVE_REPORT), NATIVE_REPORT_SHA256)
        self.assertEqual(NATIVE_REVIEW.name, "kimi-native-code-review-v2.json")
        self.assertEqual(sha256(NATIVE_REVIEW), NATIVE_REVIEW_SHA256)
        review = json.loads(NATIVE_REVIEW.read_text())
        self.assertEqual(review["overall"], "PASS")
        report = json.loads(NATIVE_REPORT.read_text())
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["final_regression_binding"]["status"], "PASS")
        self.assertEqual(report["final_regression_binding"]["commands"]["kimi_full"]["tests"], 28)
        self.assertFalse(report["v5_interrupted_unverified"]["original_path_present"])

    def test_built_artifacts_have_real_parser_and_weight_bindings_when_present(self):
        for profile in PROFILES.values():
            manifest_path = profile.output / "build-manifest.json"
            if not manifest_path.exists():
                continue
            with self.subTest(profile=profile.name):
                build = json.loads(manifest_path.read_text())
                self.assertEqual(build["native_report_sha256"], NATIVE_REPORT_SHA256)
                self.assertEqual(build["status"], "VERIFIED")
                self.assertGreaterEqual(build["weight_transform"]["byte_changed_tensor_count"], 10)
                self.assertFalse(build["weight_transform"]["token_rows_permuted"])
                for name, dims in build["weight_transform"]["changed_tensors"].items():
                    if name.endswith("self_attn.o_proj.weight"):
                        self.assertEqual(dims, [0])
                self.assertTrue(build["verification"]["all_transformed_tensors_recomputed_exactly"])
                self.assertTrue(build["verification"]["native_processor_id_bindings_verified_through_trusted_envelopes"])
                entrypoint = (
                    "from p4_kimi_http_runtime import install_runtime_adapters\n"
                    "install_runtime_adapters()\n"
                )
                self.assertEqual((profile.output / "runtime-adapter/sitecustomize.py").read_text(), entrypoint)
                self.assertEqual(
                    sha256(profile.output / "runtime-adapter/sitecustomize.py"),
                    build["launch"]["runtime_adapter_sha256"],
                )
                if profile.name == "kimi-k3":
                    parser = build["parser_evidence"]
                    self.assertEqual(parser["legacy_parser"], "kimi_k3")
                    self.assertFalse(parser["http_tool_call_parser_coverage_claimed"])
                    self.assertEqual(len(parser["legacy_role_token_ids"]), 5)

    def test_final_report_counts_and_latest_passes_when_present(self):
        if not FINAL_REPORT.exists():
            self.skipTest("final HTTP report not generated yet")
        report = json.loads(FINAL_REPORT.read_text())
        self.assertEqual(report["native_report_sha256"], NATIVE_REPORT_SHA256)
        self.assertEqual(report["status"], "PASS")
        frozen_workers = worker_source_evidence()
        self.assertEqual(report["worker_source_files"], frozen_workers)
        self.assertTrue(all(item["matches_global_freeze"] for item in frozen_workers))
        for relative, expected in report["source_files_sha256"].items():
            self.assertEqual(sha256(ROOT / relative), expected)
        self.assertIn("scripts/verify_p4_kimi_http_weights.py", report["source_files_sha256"])
        self.assertEqual(report["summary"], {
            "profiles_with_latest_pass": 2,
            "backend_pairs_with_latest_pass": 4,
            "native_mixed_comparison_pairs": 16,
            "matrix_requests_native_and_mixed": 32,
            "cache_repeat_requests": 8,
            "fail_closed_rejections": 12,
            "latest_http_requests_total": 52,
            "focused_tests_run": report["summary"]["focused_tests_run"],
        })
        self.assertGreaterEqual(report["summary"]["focused_tests_run"], 8)
        for profile in report["profiles"]:
            direct = profile["direct_weight_parity"]["latest"]
            self.assertEqual(direct["status"], "PASS")
            direct_report = json.loads(Path(direct["report"]).read_text())
            self.assertEqual(sha256(Path(direct["report"])), direct["report_sha256"])
            self.assertEqual(direct_report["build_manifest_sha256"], profile["build_manifest_sha256"])
            self.assertTrue(direct_report["comparisons"]["top_k"])
            self.assertTrue(all(item["token_ids_exact"] for item in direct_report["comparisons"]["top_k"].values()))
            expected_bad = 2 if profile["profile"] == "kimi-k26" else 1
            for backend in ("xgrammar", "guidance"):
                latest = profile["runs"][backend]["latest"]
                self.assertEqual(latest["status"], "PASS")
                self.assertEqual(latest["worker_source_files"], frozen_workers)
                self.assertEqual(latest["native_report_sha256"], NATIVE_REPORT_SHA256)
                self.assertEqual(len(latest["comparisons"]), 4)
                for comparison in latest["comparisons"].values():
                    self.assertTrue(comparison["processed_prompt_ids_equal"])
                    self.assertTrue(comparison["output_ids_equal"])
                    self.assertTrue(comparison["restored_text_equal"])
                for mode in ("native", "mixed"):
                    for repeat in latest[mode]["cache"].values():
                        self.assertEqual(repeat["actual_processor_execution"], 0)
                        self.assertEqual(repeat["actual_vision_execution"], 0)
                        self.assertEqual(repeat["actual_projector_execution"], 0)
                    self.assertEqual(len(latest[mode]["bad_media"]), expected_bad)
                    for rejection in latest[mode]["bad_media"].values():
                        self.assertEqual(rejection["status_code"], 400)
                        self.assertEqual(rejection["processor_or_vision_calls"], 0)


if __name__ == "__main__":
    unittest.main()
