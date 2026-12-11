"""Static, tokenizer, processor, and integrity tests for the MiniMax P4 fixture.

The real native vLLM construction/forward smoke lives in the scoped builder's
``verify`` command so fatal native import errors cannot kill the unittest runner.
No model operation is mocked and a native BLOCKED report is not a test PASS.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors.torch import load_file

sys.dont_write_bytecode = True
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_TARGET_DEVICE", "cpu")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_p4_minimax_fixture as harness  # noqa: E402


class MiniMaxCPUNativePrimitiveTests(unittest.TestCase):
    def _assert_route_mapping(self, weights, ids, expected, atol=2e-6):
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(weights.shape, ids.shape)
        for token, reference in enumerate(expected):
            self.assertEqual(set(ids[token].tolist()), set(reference))
            self.assertEqual(len(set(ids[token].tolist())), ids.shape[1])
            for slot, expert in enumerate(ids[token].tolist()):
                self.assertAlmostEqual(
                    float(weights[token, slot]), reference[expert], delta=atol
                )

    def test_cpu_sigmoid_router_bias_renormalize_scaling_and_empty(self):
        from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter

        logits = torch.tensor(
            [
                [-3.0, -1.0, 0.0, 1.0, 2.0, 3.0],
                [2.0, 2.5, -2.0, 0.25, 1.0, -1.0],
                [0.1, -0.2, 0.3, -0.4, 0.5, -0.6],
                [4.0, -4.0, 1.5, -1.5, 0.75, -0.75],
            ]
        )
        bias = torch.tensor([1.5, -2.0, 0.75, 0.0, -0.5, 2.0])
        for use_bias, renormalize, scale in (
            (False, False, 1.0),
            (False, True, 2.0),
            (True, False, 2.0),
            (True, True, 1.0),
        ):
            with self.subTest(
                use_bias=use_bias, renormalize=renormalize, scale=scale
            ):
                correction = bias if use_bias else None
                router = CPURouter(
                    top_k=3,
                    global_num_experts=6,
                    renormalize=renormalize,
                    scoring_func="sigmoid",
                    routed_scaling_factor=scale,
                    e_score_correction_bias=correction,
                )
                weights, ids = router._compute_routing(
                    torch.empty(4, 5), logits, None
                )
                expected = []
                for row in logits.tolist():
                    scores = [1.0 / (1.0 + math.exp(-value)) for value in row]
                    selection = [
                        score + (float(correction[e]) if use_bias else 0.0)
                        for e, score in enumerate(scores)
                    ]
                    selected = sorted(
                        range(6), key=lambda e: (-selection[e], e)
                    )[:3]
                    denominator = sum(scores[e] for e in selected)
                    expected.append(
                        {
                            e: scores[e]
                            * (scale / denominator if renormalize else scale)
                            for e in selected
                        }
                    )
                self._assert_route_mapping(weights, ids, expected)

        empty_weights, empty_ids = CPURouter(
            top_k=2, global_num_experts=6, scoring_func="sigmoid"
        )._compute_routing(torch.empty(0, 5), logits[:0], None)
        self.assertEqual(empty_weights.shape, (0, 2))
        self.assertEqual(empty_ids.shape, (0, 2))

    def test_cpu_softmax_router_legacy_regression(self):
        from vllm.model_executor.layers.fused_moe.router.cpu_router import CPURouter

        logits = torch.tensor(
            [[-2.0, 0.5, 3.0, 1.0], [0.0, 0.25, -1.0, 2.0]], dtype=torch.float64
        )
        for renormalize in (False, True):
            weights, ids = CPURouter(
                top_k=2,
                global_num_experts=4,
                renormalize=renormalize,
                scoring_func="softmax",
            )._compute_routing(torch.empty(2, 3), logits, None)
            expected = []
            for row in logits.tolist():
                maximum = max(row)
                exponentials = [math.exp(value - maximum) for value in row]
                denominator = sum(exponentials)
                probabilities = [value / denominator for value in exponentials]
                selected = sorted(
                    range(4), key=lambda e: (-probabilities[e], e)
                )[:2]
                selected_sum = sum(probabilities[e] for e in selected)
                expected.append(
                    {
                        e: probabilities[e] / selected_sum
                        if renormalize
                        else probabilities[e]
                        for e in selected
                    }
                )
            self._assert_route_mapping(weights, ids, expected, atol=2e-7)

    def test_cpu_vit_mrope_setup_matches_position_reference(self):
        from vllm.model_executor.layers.rotary_embedding.mrope_vit_setup import (
            vit_mrope_setup,
        )

        inv_freqs = (
            torch.tensor([0.125, 0.25]),
            torch.tensor([0.375]),
            torch.tensor([0.5, 0.75, 1.0]),
        )
        grids = [[2, 4, 4], [1, 2, 2]]
        merge = 2
        cos, sin = vit_mrope_setup(*inv_freqs, grids, merge)
        self.assertEqual(cos.shape, (3, 36, 6))
        self.assertEqual(sin.shape, (3, 36, 6))
        self.assertEqual(cos.dtype, torch.float32)
        expected_cos = torch.zeros_like(cos, dtype=torch.float64)
        expected_sin = torch.zeros_like(sin, dtype=torch.float64)
        starts = (0, 2, 3)
        offset = 0
        for t, h, w in grids:
            for local in range(t * h * w):
                rem = local % (h * w)
                positions = [local // (h * w), 0, 0]
                bh = rem // (merge * w)
                r = rem % (merge * w)
                bw = r // (merge * merge)
                r2 = r % (merge * merge)
                positions[1] = bh * merge + r2 // merge
                positions[2] = bw * merge + r2 % merge
                for axis, inv_freq in enumerate(inv_freqs):
                    for column, inv in enumerate(inv_freq.double().tolist()):
                        angle = positions[axis] * inv
                        target = (axis, offset + local, starts[axis] + column)
                        expected_cos[target] = math.cos(angle)
                        expected_sin[target] = math.sin(angle)
            offset += t * h * w
        torch.testing.assert_close(cos.double(), expected_cos, atol=2e-7, rtol=2e-7)
        torch.testing.assert_close(sin.double(), expected_sin, atol=2e-7, rtol=2e-7)
        cos_repeat, sin_repeat = vit_mrope_setup(*inv_freqs, grids, merge)
        self.assertTrue(torch.equal(cos, cos_repeat))
        self.assertTrue(torch.equal(sin, sin_repeat))
        empty_cos, empty_sin = vit_mrope_setup(*inv_freqs, [], merge)
        self.assertEqual(empty_cos.shape, (3, 0, 6))
        self.assertEqual(empty_sin.shape, (3, 0, 6))

    def test_cpu_mrope_apply_neox_gptj_strides_and_passthrough(self):
        from vllm.model_executor.layers.rotary_embedding.mrope import triton_mrope

        generator = torch.Generator().manual_seed(4141)
        q_base = torch.randn(3, 19, generator=generator)
        k_base = torch.randn(3, 11, generator=generator)
        cos = torch.randn(3, 3, 3, generator=generator)
        sin = torch.randn(3, 3, 3, generator=generator)
        sections = [1, 1, 1]
        for interleaved in (False, True):
            for neox in (False, True):
                with self.subTest(interleaved=interleaved, neox=neox):
                    q_storage = q_base.clone()
                    k_storage = k_base.clone()
                    q = q_storage[:, :16]
                    k = k_storage[:, :8]
                    expected_q = q.double().clone().view(3, 2, 8)
                    expected_k = k.double().clone().view(3, 1, 8)
                    for expected, heads in ((expected_q, 2), (expected_k, 1)):
                        original = expected.clone()
                        for token in range(3):
                            for head in range(heads):
                                for dim in range(6):
                                    frequency = dim % 3 if neox else dim // 2
                                    if interleaved:
                                        axis = frequency % 3
                                    elif frequency < sections[0]:
                                        axis = 0
                                    elif frequency < sections[0] + sections[1]:
                                        axis = 1
                                    else:
                                        axis = 2
                                    cosine = float(cos[axis, token, frequency])
                                    sine = float(sin[axis, token, frequency])
                                    value = float(original[token, head, dim])
                                    if neox:
                                        pair = (dim + 3) % 6
                                        rotated = float(original[token, head, pair])
                                        if dim < 3:
                                            rotated = -rotated
                                    else:
                                        pair = dim + 1 if dim % 2 == 0 else dim - 1
                                        rotated = float(original[token, head, pair])
                                        if dim % 2 == 0:
                                            rotated = -rotated
                                    expected[token, head, dim] = (
                                        value * cosine + rotated * sine
                                    )
                    q_out, k_out = triton_mrope(
                        q, k, cos, sin, sections, 8, 6, interleaved, neox
                    )
                    self.assertIs(q_out, q)
                    self.assertIs(k_out, k)
                    torch.testing.assert_close(
                        q.double().reshape(3, 16), expected_q.reshape(3, 16), atol=3e-6, rtol=3e-6
                    )
                    torch.testing.assert_close(
                        k.double().reshape(3, 8), expected_k.reshape(3, 8), atol=3e-6, rtol=3e-6
                    )
                    self.assertTrue(torch.equal(q_storage[:, 16:], q_base[:, 16:]))
                    self.assertTrue(torch.equal(k_storage[:, 8:], k_base[:, 8:]))

    def test_minimax_dense_cpu_qknorm_partial_rope_reference(self):
        from vllm.config import VllmConfig, set_current_vllm_config
        from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding
        from vllm.models.minimax_m3.nvidia.model import (
            MiniMAXGemmaRMSNorm,
            _minimax_m3_cpu_qknorm_rope,
        )

        generator = torch.Generator().manual_seed(8181)
        qkv = torch.randn(3, 48, generator=generator)
        original = qkv.clone()
        positions = torch.tensor([2, 0, 1], dtype=torch.long)
        q_norm = MiniMAXGemmaRMSNorm(8, eps=2e-6)
        k_norm = MiniMAXGemmaRMSNorm(8, eps=2e-6)
        with torch.no_grad():
            q_norm.weight.copy_(torch.linspace(-0.5, 0.75, 8))
            k_norm.weight.copy_(torch.linspace(0.5, -0.25, 8))
        with set_current_vllm_config(VllmConfig()):
            rope = RotaryEmbedding(8, 4, 16, 10000.0, True, torch.float32)
        with torch.inference_mode():
            _minimax_m3_cpu_qknorm_rope(
                qkv, q_norm, k_norm, rope, positions, 4, 1, 8
            )
        cache = rope.cos_sin_cache[positions].double()
        cos, sin = cache.chunk(2, dim=-1)
        expected = original.double().clone()
        for offset, heads, norm in ((0, 4, q_norm), (32, 1, k_norm)):
            source = original[:, offset : offset + heads * 8].double().view(3, heads, 8)
            normalized = (
                source
                * torch.rsqrt(source.square().mean(-1, keepdim=True) + 2e-6)
                * (1.0 + norm.weight.detach().double())
            )
            first, second = normalized[..., :2], normalized[..., 2:4]
            rotated = torch.cat(
                (
                    first * cos.unsqueeze(1) - second * sin.unsqueeze(1),
                    second * cos.unsqueeze(1) + first * sin.unsqueeze(1),
                ),
                dim=-1,
            )
            expected[:, offset : offset + heads * 8] = torch.cat(
                (rotated, normalized[..., 4:]), dim=-1
            ).reshape(3, heads * 8)
        torch.testing.assert_close(qkv.double(), expected, atol=3e-6, rtol=3e-6)
        self.assertTrue(torch.equal(qkv[:, 40:], original[:, 40:]))

    def test_cpu_dense_cache_attention_cross_page_and_decode(self):
        from types import SimpleNamespace
        from vllm.models.minimax_m3.common.cpu_attention import dense_attention_cpu

        generator = torch.Generator().manual_seed(9201)
        n, heads, kv_heads, dim, block = 130, 2, 1, 4, 128
        q = torch.randn(n, heads * dim, generator=generator) / 3
        k = torch.randn(n, kv_heads * dim, generator=generator) / 3
        v = torch.randn(n, kv_heads * dim, generator=generator) / 3
        cache = torch.zeros(2, kv_heads, block, 2 * dim)
        blocks = torch.tensor([[0, 1]], dtype=torch.int32)
        metadata = SimpleNamespace(
            causal=True,
            slot_mapping=torch.arange(n),
            query_start_loc=torch.tensor([0, n], dtype=torch.int32),
            seq_lens=torch.tensor([n], dtype=torch.int32),
            block_table=blocks,
        )
        scaling = dim**-0.5
        with torch.inference_mode():
            actual = dense_attention_cpu(
                q, k, v, torch.arange(n), cache, metadata, heads, kv_heads, dim, scaling
            )
        for token in range(n):
            scores = q[token].view(heads, dim).double() @ k[: token + 1].double().T
            expected = torch.softmax(scores * scaling, dim=-1) @ v[: token + 1].double()
            torch.testing.assert_close(
                actual[token].view(heads, dim).double(), expected, atol=2e-5, rtol=2e-5
            )
            page, offset = divmod(token, block)
            self.assertTrue(torch.equal(cache[page, 0, offset, :dim], k[token]))
            self.assertTrue(torch.equal(cache[page, 0, offset, dim:], v[token]))

        qd = torch.randn(1, heads * dim, generator=generator) / 3
        kd = torch.randn(1, dim, generator=generator) / 3
        vd = torch.randn(1, dim, generator=generator) / 3
        decode_metadata = SimpleNamespace(
            causal=True,
            slot_mapping=torch.tensor([n]),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([n + 1], dtype=torch.int32),
            block_table=blocks,
        )
        with torch.inference_mode():
            decoded = dense_attention_cpu(
                qd, kd, vd, torch.tensor([n]), cache, decode_metadata,
                heads, kv_heads, dim, scaling,
            )
        all_k = torch.cat((k, kd))
        all_v = torch.cat((v, vd))
        scores = qd[0].view(heads, dim).double() @ all_k.double().T
        expected = torch.softmax(scores * scaling, dim=-1) @ all_v.double()
        torch.testing.assert_close(
            decoded[0].view(heads, dim).double(), expected, atol=2e-5, rtol=2e-5
        )

    def test_cpu_sparse_index_topk_attention_and_decode_reference(self):
        from types import SimpleNamespace
        from vllm.models.minimax_m3.common.cpu_attention import (
            sparse_index_attention_cpu,
        )

        generator = torch.Generator().manual_seed(9301)
        n, heads, kv_heads, dim, index_dim, block = 130, 2, 1, 4, 4, 128
        q = torch.randn(n, heads * dim, generator=generator) / 3
        iq = torch.randn(n, index_dim, generator=generator) / 3
        k = torch.randn(n, dim, generator=generator) / 3
        v = torch.randn(n, dim, generator=generator) / 3
        ik = torch.randn(n, index_dim, generator=generator) / 3
        cache = torch.zeros(2, 1, block, 2 * dim)
        index_cache = torch.zeros(2, block, index_dim)
        for token in range(n):
            page, offset = divmod(token, block)
            cache[page, 0, offset, :dim] = k[token]
            cache[page, 0, offset, dim:] = v[token]
            index_cache[page, offset] = ik[token]
        blocks = torch.tensor([[0, 1]], dtype=torch.int32)
        prefill = SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, n], dtype=torch.int32),
            seq_lens=torch.tensor([n], dtype=torch.int32),
            block_table=blocks,
        )
        metadata = SimpleNamespace(
            num_decode_tokens=0, num_decodes=0, num_prefills=1,
            prefill=prefill, decode=None,
        )
        scaling = dim**-0.5

        def reference(query, index_query, keys, values, index_keys, absolute, topk, init, local):
            visible = absolute // block + 1
            scores_by_block = []
            for logical in range(visible):
                positions = range(logical * block, min((logical + 1) * block, absolute + 1))
                score = max(float(index_keys[p].double() @ index_query.double()) for p in positions)
                if math.isnan(score):
                    score = -1e30
                if logical < init:
                    score = 1e30
                if logical >= max(0, visible - local):
                    score = 1e29
                scores_by_block.append(score)
            selected = sorted(range(visible), key=lambda b: (-scores_by_block[b], b))[:topk]
            selected = selected[:visible]
            positions = [
                p for logical in selected
                for p in range(logical * block, min((logical + 1) * block, absolute + 1))
            ]
            key_matrix = keys[positions].double()
            value_matrix = values[positions].double()
            attention_scores = query.view(heads, dim).double() @ key_matrix.T
            expected = torch.softmax(attention_scores * scaling, dim=-1) @ value_matrix
            return expected, set(selected)

        for topk, init, local in ((1, 0, 0), (1, 1, 0), (1, 0, 1), (2, 1, 1)):
            with self.subTest(topk=topk, init=init, local=local):
                topk_buffer = torch.empty(n, 1, topk, dtype=torch.int32)
                with torch.inference_mode():
                    actual, _ = sparse_index_attention_cpu(
                        q, iq, torch.arange(n), cache, index_cache, metadata, metadata,
                        num_heads=heads, num_kv_heads=kv_heads, num_index_heads=1,
                        index_head_dim=index_dim, head_dim=dim, scaling=scaling,
                        topk_blocks=topk, sparse_block_size=block,
                        init_blocks=init, local_blocks=local,
                        topk_indices_buffer=topk_buffer,
                    )
                for token in (0, 1, 127, 128, 129):
                    expected, selected = reference(
                        q[token], iq[token], k, v, ik, token, topk, init, local
                    )
                    torch.testing.assert_close(
                        actual[token].view(heads, dim).double(), expected,
                        atol=3e-5, rtol=3e-5,
                    )
                    actual_selected = {
                        int(x) for x in topk_buffer[token, 0] if int(x) >= 0
                    }
                    self.assertEqual(actual_selected, selected)

        qd = torch.randn(1, heads * dim, generator=generator) / 3
        iqd = torch.randn(1, index_dim, generator=generator) / 3
        kd = torch.randn(1, dim, generator=generator) / 3
        vd = torch.randn(1, dim, generator=generator) / 3
        ikd = torch.randn(1, index_dim, generator=generator) / 3
        page, offset = divmod(n, block)
        cache[page, 0, offset, :dim] = kd[0]
        cache[page, 0, offset, dim:] = vd[0]
        index_cache[page, offset] = ikd[0]
        decode = SimpleNamespace(
            seq_lens=torch.tensor([n + 1], dtype=torch.int32),
            block_table=blocks, decode_query_len=1,
        )
        decode_metadata = SimpleNamespace(
            num_decode_tokens=1, num_decodes=1, num_prefills=0,
            prefill=None, decode=decode,
        )
        decode_topk = torch.empty(1, 1, 2, dtype=torch.int32)
        with torch.inference_mode():
            decoded, _ = sparse_index_attention_cpu(
                qd, iqd, torch.tensor([n]), cache, index_cache,
                decode_metadata, decode_metadata,
                num_heads=heads, num_kv_heads=kv_heads, num_index_heads=1,
                index_head_dim=index_dim, head_dim=dim, scaling=scaling,
                topk_blocks=2, sparse_block_size=block, init_blocks=1,
                local_blocks=1, topk_indices_buffer=decode_topk,
            )
        expected, selected = reference(
            qd[0], iqd[0], torch.cat((k, kd)), torch.cat((v, vd)),
            torch.cat((ik, ikd)), n, 2, 1, 1,
        )
        torch.testing.assert_close(
            decoded[0].view(heads, dim).double(), expected, atol=3e-5, rtol=3e-5
        )
        self.assertEqual({int(x) for x in decode_topk[0, 0]}, selected)

    def test_minimax_cpu_gemma_rmsnorm_and_residual_reference(self):
        from vllm.models.minimax_m3.nvidia.model import MiniMAXGemmaRMSNorm

        norm = MiniMAXGemmaRMSNorm(5, eps=1e-5)
        with torch.no_grad():
            norm.weight.copy_(torch.tensor([-0.75, -0.25, 0.0, 0.5, 1.25]))
        x = torch.tensor(
            [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, -2.0, 3.0, -4.0, 0.5]]
        )
        x_original = x.clone()
        x64 = x.double()
        weight64 = norm.weight.detach().double()
        expected = (
            x64
            * torch.rsqrt(x64.square().mean(-1, keepdim=True) + 1e-5)
            * (1.0 + weight64)
        )
        actual = norm(x)
        self.assertEqual(actual.dtype, torch.float32)
        torch.testing.assert_close(actual.double(), expected, atol=2e-6, rtol=2e-6)
        self.assertTrue(torch.equal(x, x_original))

        residual = torch.tensor([[0.5, -0.5, 1.0, 2.0, -1.0], [0.25] * 5])
        summed64 = x.double() + residual.double()
        expected_norm = (
            summed64
            * torch.rsqrt(summed64.square().mean(-1, keepdim=True) + 1e-5)
            * (1.0 + weight64)
        )
        actual_norm, actual_residual = norm(x, residual)
        self.assertIs(actual_norm, x)
        self.assertIs(actual_residual, residual)
        torch.testing.assert_close(
            actual_residual.double(), summed64, atol=2e-6, rtol=2e-6
        )
        torch.testing.assert_close(
            actual_norm.double(), expected_norm, atol=2e-6, rtol=2e-6
        )
        empty = norm(x[:0])
        self.assertEqual(empty.shape, (0, 5))


class MiniMaxP4FixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.config = harness.read_json(harness.FIXTURE / "config.json")
        cls.metadata = harness.read_json(harness.FIXTURE / "fixture_metadata.json")
        cls.manifest = harness.read_json(harness.FIXTURE / "sha256-manifest.json")
        cls.weights = load_file(str(harness.FIXTURE / "model.safetensors"))

    def test_architecture_sparse_moe_vision_and_float_only(self) -> None:
        config = self.config
        self.assertEqual(
            config["architectures"], ["MiniMaxM3SparseForConditionalGeneration"]
        )
        self.assertEqual(config["model_type"], "minimax_m3_vl")
        text = config["text_config"]
        self.assertEqual(text["vocab_size"], 200064)
        self.assertEqual(text["hidden_size"], 32)
        self.assertEqual(text["num_hidden_layers"], 4)
        self.assertEqual(text["num_attention_heads"], 4)
        self.assertEqual(text["num_key_value_heads"], 1)
        self.assertEqual(text["head_dim"], 8)
        self.assertEqual(text["moe_layer_freq"], [0, 0, 0, 1])
        self.assertEqual(text["num_local_experts"], 4)
        self.assertEqual(text["num_experts_per_tok"], 2)
        self.assertEqual(text["n_shared_experts"], 1)
        self.assertEqual(text["hidden_act"], "swigluoai")
        self.assertEqual(text["scoring_func"], "sigmoid")
        self.assertTrue(text["use_routing_bias"])
        sparse = text["sparse_attention_config"]
        self.assertTrue(sparse["use_sparse_attention"])
        self.assertEqual(sparse["sparse_attention_freq"], [0, 0, 0, 1])
        self.assertEqual(sparse["sparse_disable_index_value"], [0, 0, 0, 1])
        self.assertEqual(sparse["sparse_index_dim"], 16)
        self.assertEqual(sparse["sparse_num_index_heads"], 1)
        self.assertEqual(sparse["sparse_block_size"], 128)
        vision = config["vision_config"]
        self.assertEqual(vision["hidden_size"], 32)
        self.assertEqual(vision["num_hidden_layers"], 2)
        self.assertEqual(vision["num_attention_heads"], 4)
        self.assertEqual(vision["projection_dim"], 32)
        self.assertEqual(vision["rope_mode"], "3d")
        self.assertEqual(vision["vision_segment_max_frames"], 4)
        self.assertEqual(
            vision["img_token_compression_config"],
            {
                "image_token_compression_method": "patch_merge",
                "spatial_merge_size": 2,
                "temporal_patch_size": 2,
            },
        )
        self.assertEqual(config["image_token_index"], 200025)
        self.assertEqual(config["video_token_index"], 200026)
        self.assertEqual(config["torch_dtype"], "float32")

        def walk(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertNotIn(
                        key, {"quantization", "quantization_config", "quant_config"}
                    )
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)

        walk(config)
        self.assertFalse(self.metadata["quantization_compatibility_claimed"])
        self.assertFalse(self.metadata["source_weights_used"])

    def test_native_weight_schema_finite_and_seeded(self) -> None:
        expected = harness.native_weight_specs(self.config)
        self.assertEqual(set(self.weights), set(expected))
        for name, value in self.weights.items():
            with self.subTest(tensor=name):
                self.assertEqual(tuple(value.shape), expected[name])
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(bool(torch.isfinite(value).all()))
        self.assertEqual(
            tuple(self.weights["language_model.model.embed_tokens.weight"].shape),
            (200064, 32),
        )
        self.assertEqual(
            tuple(self.weights["language_model.lm_head.weight"].shape),
            (200064, 32),
        )
        self.assertEqual(
            tuple(
                self.weights[
                    "language_model.model.layers.3.self_attn.qkv_proj.weight"
                ].shape
            ),
            (80, 32),
        )
        self.assertEqual(
            tuple(
                self.weights[
                    "language_model.model.layers.3.block_sparse_moe.experts.routed_experts.w13_weight"
                ].shape
            ),
            (4, 64, 32),
        )
        self.assertIn(
            "vision_tower.multi_modal_projector.linear_1.weight", self.weights
        )
        self.assertIn("vision_tower.patch_merge_mlp.linear_2.weight", self.weights)
        for name in (
            "language_model.model.embed_tokens.weight",
            "language_model.model.layers.3.self_attn.qkv_proj.weight",
            "language_model.model.layers.3.block_sparse_moe.experts.routed_experts.w2_weight",
            "vision_tower.multi_modal_projector.linear_1.weight",
        ):
            expected_value = harness.deterministic_parameter(name, expected[name])
            self.assertTrue(torch.equal(self.weights[name], expected_value), name)
        self.assertEqual(self.metadata["weight_tensors"], len(self.weights))
        self.assertEqual(
            self.metadata["parameters"],
            sum(value.numel() for value in self.weights.values()),
        )
        # Canonical safetensors bytes, not merely tensor values, must reproduce.
        with tempfile.TemporaryDirectory(prefix="minimax-p4-determinism-") as temp:
            rebuilt = Path(temp) / "model.safetensors"
            harness.save_deterministic_safetensors(self.weights, rebuilt)
            self.assertEqual(
                harness.sha256(rebuilt),
                harness.sha256(harness.FIXTURE / "model.safetensors"),
            )
            reloaded = load_file(str(rebuilt))
            self.assertEqual(set(reloaded), set(self.weights))
            for name in self.weights:
                self.assertTrue(torch.equal(reloaded[name], self.weights[name]), name)

    def test_full_original_tokenizer_vocab_and_special_ids(self) -> None:
        from transformers import AutoTokenizer

        source_tokenizer = AutoTokenizer.from_pretrained(
            harness.SOURCE, local_files_only=True, trust_remote_code=False
        )
        fixture_tokenizer = AutoTokenizer.from_pretrained(
            harness.FIXTURE, local_files_only=True, trust_remote_code=False
        )
        # The embedding has three reserved rows beyond the tokenizer's 200061
        # concrete entries; tokenizer length must equal the original exactly.
        self.assertEqual(len(source_tokenizer), 200061)
        self.assertEqual(len(fixture_tokenizer), len(source_tokenizer))
        self.assertEqual(self.config["text_config"]["vocab_size"], 200064)
        self.assertEqual(fixture_tokenizer.get_vocab(), source_tokenizer.get_vocab())
        for token, token_id in (
            ("]<]image[>[", 200025),
            ("]<]video[>[", 200026),
            ("]<]start of image[>[", 200029),
            ("]<]end of image[>[", 200030),
        ):
            self.assertEqual(fixture_tokenizer.convert_tokens_to_ids(token), token_id)
        prompt = "Image: ]<]image[>[ Video: ]<]video[>[\nJSON: {\"x\": 1}"
        self.assertEqual(
            fixture_tokenizer(prompt)["input_ids"],
            source_tokenizer(prompt)["input_ids"],
        )
        self.assertEqual(
            hashlib.sha256(
                (harness.FIXTURE / "tokenizer.json").read_bytes()
            ).hexdigest(),
            self.metadata["source_tokenizer_json_sha256"],
        )
        self.assertEqual(
            hashlib.sha256((harness.FIXTURE / "vocab.json").read_bytes()).hexdigest(),
            self.metadata["source_vocab_json_sha256"],
        )

    def test_real_pinned_processor_image_video_and_frame_boundaries(self) -> None:
        evidence = harness.processor_evidence(harness.FIXTURE)
        self.assertEqual(
            evidence["status"], "PASS", json.dumps(evidence, ensure_ascii=False)
        )
        self.assertEqual(evidence["image_grid_thw"], [[1, 4, 4]])
        self.assertEqual(evidence["video_grid_thw"], [[6, 4, 4]])
        self.assertEqual(evidence["pixel_values_shape"], [16, 1176])
        self.assertEqual(evidence["pixel_values_videos_shape"], [96, 1176])
        self.assertEqual(evidence["image_token_count"], 4)
        self.assertEqual(evidence["video_token_count"], 24)
        self.assertEqual(evidence["vision_start_token_count"], 7)
        self.assertEqual(evidence["vision_end_token_count"], 7)
        self.assertEqual(evidence["native_video_temporal_frames"], 6)
        self.assertTrue(evidence["finite_processed_tensors"])
        self.assertTrue(evidence["deterministic_repeat_equal"])
        self.assertFalse(evidence["pinned_files_edited"])

    def test_sha256_manifest_complete_and_valid(self) -> None:
        rows = self.manifest["files"]
        self.assertEqual(self.manifest["algorithm"], "sha256")
        self.assertTrue(self.manifest["manifest_excludes_itself"])
        self.assertEqual(self.manifest["file_count"], len(rows))
        paths = [row["path"] for row in rows]
        self.assertEqual(len(paths), len(set(paths)))
        actual = {
            path.name
            for path in harness.FIXTURE.iterdir()
            if path.is_file() and path.name != "sha256-manifest.json"
        }
        self.assertEqual(set(paths), actual)
        total = 0
        for row in rows:
            with self.subTest(file=row["path"]):
                path = harness.FIXTURE / row["path"]
                self.assertEqual(path.stat().st_size, row["bytes"])
                self.assertEqual(harness.sha256(path), row["sha256"])
                total += path.stat().st_size
        self.assertEqual(total, self.manifest["total_bytes"])
        self.assertIn("model.safetensors", paths)
        self.assertIn("config.json", paths)
        self.assertIn("tokenizer.json", paths)
        self.assertIn("preprocessor_config.json", paths)


class MiniMaxCPUFunctionalMoETests(unittest.TestCase):
    """Independent reference and fail-closed tests for the real expert backend."""

    E = 3
    H = 5  # Deliberately not CPU grouped-GEMM aligned.
    I = 7
    LIMIT = 7.0
    ALPHA = 1.702
    BETA = 0.35

    def _config(
        self,
        topk=2,
        dtype=torch.float32,
        limit=LIMIT,
        activation=None,
        hidden=None,
        intermediate=None,
    ):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            FusedMoEConfig,
            FusedMoEParallelConfig,
            RoutingMethodType,
        )

        if activation is None:
            activation = MoEActivation.SWIGLUOAI_UNINTERLEAVE
        functional = activation == MoEActivation.SWIGLUOAI_UNINTERLEAVE
        return FusedMoEConfig(
            num_experts=self.E,
            experts_per_token=topk,
            hidden_dim=self.H if hidden is None else hidden,
            intermediate_size=self.I if intermediate is None else intermediate,
            num_local_experts=self.E,
            num_logical_experts=self.E,
            moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
            activation=activation,
            in_dtype=dtype,
            device="cpu",
            routing_method=RoutingMethodType.MiniMax2,
            has_bias=False,
            swiglu_limit=limit if functional else None,
            swiglu_alpha=self.ALPHA if functional else None,
            swiglu_beta=self.BETA if functional else None,
        )

    def _make_experts(self, config, use_bias):
        from vllm.model_executor.layers.fused_moe.config import (
            biased_moe_quant_config,
        )
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUUnquantizedExperts,
        )

        generator = torch.Generator().manual_seed(90210)
        x = torch.randn(4, self.H, generator=generator, dtype=torch.float32)
        w13 = torch.randn(
            self.E, 2 * self.I, self.H, generator=generator
        ) / self.H**0.5
        w2 = torch.randn(
            self.E, self.H, self.I, generator=generator
        ) / self.I**0.5
        layer = torch.nn.Module()
        layer.w13_weight = torch.nn.Parameter(w13, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2, requires_grad=False)
        if use_bias:
            w13_bias = torch.randn(self.E, 2 * self.I, generator=generator) * 0.1
            # Force both gate/up clamp boundaries and exercise nonzero beta.
            w13_bias[:, 0] = 20.0
            w13_bias[:, 1] = -20.0
            w13_bias[:, self.I] = -20.0
            w13_bias[:, self.I + 1] = 20.0
            w2_bias = torch.randn(self.E, self.H, generator=generator) * 0.1
            layer.w13_bias = torch.nn.Parameter(w13_bias, requires_grad=False)
            layer.w2_bias = torch.nn.Parameter(w2_bias, requires_grad=False)
        else:
            layer.w13_bias = None
            layer.w2_bias = None
        quant = biased_moe_quant_config(
            layer.w13_bias,
            layer.w2_bias,
            gemm1_alpha=self.ALPHA,
            gemm1_beta=self.BETA,
            gemm1_clamp_limit=config.swiglu_limit,
        )
        experts = CPUUnquantizedExperts(config, quant)
        w13_parameter = layer.w13_weight
        w2_parameter = layer.w2_weight
        w13_before = w13_parameter.detach().clone()
        w2_before = w2_parameter.detach().clone()
        experts.process_weights_after_loading(layer)
        self.assertIs(layer.w13_weight, w13_parameter)
        self.assertIs(layer.w2_weight, w2_parameter)
        self.assertTrue(torch.equal(layer.w13_weight, w13_before))
        self.assertTrue(torch.equal(layer.w2_weight, w2_before))
        ids = torch.tensor([[0, 2], [1, 1], [2, 2], [0, 0]], dtype=torch.int64)
        weights = torch.tensor(
            [[0.25, 0.75], [0.4, 0.6], [0.8, 0.2], [0.5, 0.5]],
            dtype=torch.float32,
        )
        return experts, layer, x, ids, weights

    @staticmethod
    def _apply(experts, layer, x, ids, weights, on_input=False, **overrides):
        # The modular prepare stage has already weighted hidden_states when
        # apply_router_weight_on_input=True. Do not weight it a second time.
        hidden = x * weights if on_input and weights.size(1) == 1 else x
        arguments = dict(
            output=torch.full((x.size(0), x.size(1)), float("nan")),
            hidden_states=hidden,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            topk_weights=weights,
            topk_ids=ids,
            activation=experts.moe_config.activation,
            global_num_experts=layer.w13_weight.size(0),
            expert_map=None,
            a1q_scale=None,
            a2_scale=None,
            workspace13=torch.empty(0),
            workspace2=torch.empty(0),
            expert_tokens_meta=None,
            apply_router_weight_on_input=on_input,
        )
        arguments.update(overrides)
        experts.apply(**arguments)
        return arguments["output"]

    def _reference(self, x, layer, ids, weights, on_input):
        """Independent token/slot PyTorch implementation, including no routes."""
        result = torch.zeros(x.size(0), self.H, dtype=torch.float32)
        intermediate = self.I
        for token in range(x.size(0)):
            for slot in range(ids.size(1)):
                expert = int(ids[token, slot])
                route_input = x[token]
                if on_input:
                    route_input = route_input * weights[token, slot]
                projected = (
                    route_input @ layer.w13_weight[expert].detach().transpose(0, 1)
                )
                if layer.w13_bias is not None:
                    projected = projected + layer.w13_bias[expert].detach()
                gate = projected[:intermediate].clamp(max=self.LIMIT)
                up = projected[intermediate:].clamp(min=-self.LIMIT, max=self.LIMIT)
                glu = gate * torch.sigmoid(self.ALPHA * gate)
                activated = (up + self.BETA) * glu
                route_output = activated @ layer.w2_weight[expert].detach().transpose(0, 1)
                if layer.w2_bias is not None:
                    route_output = route_output + layer.w2_bias[expert].detach()
                if not on_input:
                    route_output = route_output * weights[token, slot]
                result[token] += route_output
        return result

    def test_functional_uninterleave_matches_independent_reference(self):
        for use_bias in (False, True):
            for on_input in (False, True):
                with self.subTest(use_bias=use_bias, on_input=on_input):
                    topk = 1 if on_input else 2
                    config = self._config(topk=topk)
                    config.has_bias = use_bias
                    experts, layer, x, ids, weights = self._make_experts(
                        config, use_bias
                    )
                    ids = ids[:, :topk].contiguous()
                    weights = weights[:, :topk].contiguous()
                    actual = self._apply(
                        experts, layer, x, ids, weights, on_input=on_input
                    )
                    expected = self._reference(x, layer, ids, weights, on_input)
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_functional_uninterleave_empty_and_duplicate_boundaries(self):
        config = self._config(topk=2)
        config.has_bias = True
        experts, layer, x, ids, weights = self._make_experts(config, True)
        empty_x = x[:0]
        empty_ids = ids[:0]
        empty_weights = weights[:0]
        actual = self._apply(experts, layer, empty_x, empty_ids, empty_weights)
        self.assertEqual(actual.shape, (0, self.H))
        # Experts 1 and 2 receive no routes; expert 0 receives duplicates.
        ids = torch.zeros_like(ids)
        actual = self._apply(experts, layer, x, ids, weights)
        expected = self._reference(x, layer, ids, weights, False)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    def test_existing_cpu_cpp_activations_unchanged(self):
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import (
            biased_moe_quant_config,
        )
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUUnquantizedExperts,
        )

        generator = torch.Generator().manual_seed(7719)
        x = torch.randn(3, 32, generator=generator) / 4
        w13 = torch.randn(self.E, 64, 32, generator=generator) / 8
        w2 = torch.randn(self.E, 32, 32, generator=generator) / 8
        w13_bias = torch.randn(self.E, 64, generator=generator) / 16
        w2_bias = torch.randn(self.E, 32, generator=generator) / 16
        ids = torch.tensor([[0, 1], [1, 2], [2, 0]], dtype=torch.int32)
        weights = torch.tensor([[0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
        for activation in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
        ):
            with self.subTest(activation=activation):
                config = self._config(activation=activation, hidden=32, intermediate=32)
                config.has_bias = True
                layer = torch.nn.Module()
                layer.w13_weight = torch.nn.Parameter(w13.clone(), requires_grad=False)
                layer.w2_weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
                layer.w13_bias = torch.nn.Parameter(w13_bias.clone(), requires_grad=False)
                layer.w2_bias = torch.nn.Parameter(w2_bias.clone(), requires_grad=False)
                layer.use_grouped_topk = False
                layer.renormalize = False
                layer.scoring_func = "softmax"
                layer.custom_routing_function = None
                quant = biased_moe_quant_config(layer.w13_bias, layer.w2_bias)
                experts = CPUUnquantizedExperts(config, quant)
                self.assertFalse(experts._functional_uninterleave)
                experts.process_weights_after_loading(layer)
                actual = self._apply(experts, layer, x, ids, weights)

                expected = torch.zeros(3, 32)
                for token in range(3):
                    for slot in range(2):
                        expert = int(ids[token, slot])
                        projected = (
                            x[token] @ w13[expert].transpose(0, 1) + w13_bias[expert]
                        )
                        if activation == MoEActivation.SWIGLUOAI:
                            gate = projected[::2].clamp(max=7.0)
                            up = projected[1::2].clamp(min=-7.0, max=7.0)
                            activated = (up + 1) * gate * torch.sigmoid(1.702 * gate)
                        else:
                            gate, up = projected[:32], projected[32:]
                            if activation == MoEActivation.SILU:
                                nonlinearity = torch.nn.functional.silu(gate)
                            elif activation == MoEActivation.GELU:
                                nonlinearity = torch.nn.functional.gelu(gate)
                            else:
                                nonlinearity = torch.nn.functional.gelu(
                                    gate, approximate="tanh"
                                )
                            activated = nonlinearity * up
                        route = activated @ w2[expert].transpose(0, 1) + w2_bias[expert]
                        expected[token] += route * weights[token, slot]
                torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)

    def test_functional_uninterleave_fail_closed_and_selection_isolated(self):
        import vllm.model_executor.layers.fused_moe.modular_kernel as mk
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.experts.cpu_moe import (
            CPUUnquantizedExperts,
            X86CPUUnquantizedExperts,
        )

        for dtype, limit in ((torch.bfloat16, self.LIMIT), (torch.float32, None)):
            with self.subTest(dtype=dtype, limit=limit):
                config = self._config(dtype=dtype, limit=limit)
                supported, reason = CPUUnquantizedExperts.is_supported_config(
                    CPUUnquantizedExperts, config, None, None,
                    mk.FusedMoEActivationFormat.Standard,
                )
                self.assertFalse(supported)
                self.assertIsNotNone(reason)
        self.assertFalse(
            X86CPUUnquantizedExperts._supports_activation(
                MoEActivation.SWIGLUOAI_UNINTERLEAVE
            )
        )
        for activation in (
            MoEActivation.SILU,
            MoEActivation.SWIGLUOAI,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
        ):
            config = self._config(activation=activation)
            config.hidden_dim = 32
            config.intermediate_size_per_partition = 32
            supported, reason = CPUUnquantizedExperts.is_supported_config(
                CPUUnquantizedExperts, config, None, None,
                mk.FusedMoEActivationFormat.Standard,
            )
            self.assertTrue(supported, (activation, reason))

        experts, layer, x, ids, weights = self._make_experts(self._config(), False)
        with self.assertRaisesRegex(NotImplementedError, "expert maps"):
            self._apply(
                experts, layer, x, ids, weights,
                expert_map=torch.arange(self.E, dtype=torch.int32),
            )
        with self.assertRaisesRegex(NotImplementedError, "topk=1"):
            self._apply(experts, layer, x, ids, weights, on_input=True)
        invalid_ids = ids.clone()
        invalid_ids[0, 0] = self.E
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            self._apply(experts, layer, x, invalid_ids, weights)


if __name__ == "__main__":
    unittest.main()
