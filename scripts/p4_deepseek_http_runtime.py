"""Scoped DeepSeek P4 HTTP process adapters and tensor-level evidence hooks.

No model result, processor result, sampler result, or HTTP route is replaced.
The mixed-side Engram normalization map alone uses the bound native tokenizer;
its public request/output tokenizer remains the trusted mixed deployment.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

_EVENT = "P4_DEEPSEEK_EVIDENCE "
_INSTALLED = False
_COUNTER = 0


def _shape(value):
    try:
        return list(value.shape)
    except (AttributeError, TypeError):
        return None


def _sha(value):
    if value is None:
        return None
    if isinstance(value, str):
        return hashlib.sha256(value.encode()).hexdigest()
    try:
        import torch
        tensor = value.detach().cpu().contiguous()
        return hashlib.sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()
    except (AttributeError, TypeError, RuntimeError):
        return None


def _emit(kind: str, **fields) -> None:
    global _COUNTER
    _COUNTER += 1
    line = _EVENT + json.dumps(
        {"sequence": _COUNTER, "kind": kind, "pid": os.getpid(), **fields},
        sort_keys=True, separators=(",", ":"),
    ) + "\n"
    os.write(2, line.encode())


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    mode = os.environ.get("P4_DEEPSEEK_HTTP")
    if mode not in {"native", "mixed"}:
        return
    _INSTALLED = True
    if mode == "mixed":
        from types import MappingProxyType
        from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
        original_mixed_tokenizer_init = MixedVllmTokenizer.__init__

        def media_tokenizer_init(self, *args, **kwargs):
            original_mixed_tokenizer_init(self, *args, **kwargs)
            if self.mixed.smolvlm_media is not None or self.mixed.smolvlm_video is not None:
                raise RuntimeError("DeepSeek adapter encountered a non-DeepSeek media profile")
            # Reuse the reviewed single-image envelope decoder with this exact
            # fixture's native image placeholder; all canonical RGB/hash checks
            # and native processor/ViT execution remain unchanged.
            controls = MappingProxyType({"image_token_id": 129264})
            self.mixed.smolvlm_media = controls
            self.smolvlm_media = controls
            _emit(
                "media_adapter", image_token_id=129264,
                profile_id=self.mixed.profile_id,
                artifact_sha256=self.mixed.artifact_digest,
            )

        MixedVllmTokenizer.__init__ = media_tokenizer_init

        from vllm.models.deepseek_v41.common.engram import NgramHashState
        original_hash_init = NgramHashState.__init__
        native_tokenizer = os.environ.get("P4_DEEPSEEK_NATIVE_TOKENIZER")
        mixed_tokenizer = os.environ.get("P4_DEEPSEEK_MIXED_TOKENIZER")
        if not native_tokenizer or not mixed_tokenizer:
            raise RuntimeError("mixed DeepSeek Engram tokenizer binding is missing")

        from transformers import AutoTokenizer
        from vllm.models.deepseek_v41.common import mm_preprocess
        native_image_tokenizer = AutoTokenizer.from_pretrained(
            native_tokenizer, local_files_only=True
        )
        original_image_validation = mm_preprocess.validate_image_sentinel_ids

        def image_validation(tokenizer):
            if isinstance(tokenizer, MixedVllmTokenizer):
                original_image_validation(native_image_tokenizer)
                _emit(
                    "image_tokenizer_binding", native_path=native_tokenizer,
                    image_token_id=129264,
                )
                return
            original_image_validation(tokenizer)

        mm_preprocess.validate_image_sentinel_ids = image_validation
        original_placeholder_id = mm_preprocess.DeepseekV4VLProcessingInfo.get_image_placeholder_token_id

        def placeholder_id(info):
            if isinstance(info.get_tokenizer(), MixedVllmTokenizer):
                token_id = native_image_tokenizer.convert_tokens_to_ids(
                    mm_preprocess.IMAGE_PLACEHOLDER
                )
                configured = info.get_hf_config().image_token_id
                if token_id is None or token_id != configured or token_id != 129264:
                    raise RuntimeError("native/mixed DeepSeek image-token binding mismatch")
                return token_id
            return original_placeholder_id(info)

        mm_preprocess.DeepseekV4VLProcessingInfo.get_image_placeholder_token_id = placeholder_id

        def hash_init(self, vllm_config, *args, **kwargs):
            model_config = vllm_config.model_config
            configured = str(Path(model_config.tokenizer).resolve())
            if configured != str(Path(mixed_tokenizer).resolve()):
                raise RuntimeError("unexpected DeepSeek mixed tokenizer binding")
            original = model_config.tokenizer
            model_config.tokenizer = native_tokenizer
            try:
                _emit("engram_tokenizer_binding", native_path=native_tokenizer)
                original_hash_init(self, vllm_config, *args, **kwargs)
            finally:
                model_config.tokenizer = original

        NgramHashState.__init__ = hash_init

    from vllm.models.deepseek_v4.common.vision import DeepseekV4Aligner, DeepseekV4ViT
    from vllm.models.deepseek_v41 import DeepseekV41ForCausalLM
    from vllm.models.deepseek_v41.common.mm_preprocess import DeepseekV4VLProcessor
    from vllm.multimodal.cache.lru import LruKeyReplicatedSenderCache
    import vllm.models.deepseek_v41.cpu_functional as cpu_functional

    for helper_name in ("cpu_attention_with_sink",):
        original_helper = getattr(cpu_functional, helper_name)

        def shape_probe(*args, __original=original_helper, __name=helper_name, **kwargs):
            q, keys = args[0], args[1]
            if q.ndim != 2 or keys.ndim != 2:
                _emit(
                    "cpu_attention_shape_anomaly", function=__name,
                    q_shape=_shape(q), keys_shape=_shape(keys),
                    positional_count=len(args), keyword_keys=sorted(kwargs),
                )
            return __original(*args, **kwargs)

        setattr(cpu_functional, helper_name, shape_probe)

    original_processor = DeepseekV4VLProcessor.__call__

    def processor(self, *args, **kwargs):
        output = original_processor(self, *args, **kwargs)
        images = kwargs.get("images")
        if images is None and len(args) > 1:
            images = args[1]
        image = images[0] if images else None
        _emit(
            "processor", image_size=list(image.size) if image is not None else None,
            output_keys=sorted(output), patches_shape=_shape(output.get("patches")),
            types=_shape(output.get("types")),
        )
        return output

    DeepseekV4VLProcessor.__call__ = processor
    original_vit = DeepseekV4ViT.forward

    def vit(self, *args, **kwargs):
        output = original_vit(self, *args, **kwargs)
        _emit("vit", output_shape=_shape(output), output_sha256=_sha(output))
        return output

    DeepseekV4ViT.forward = vit
    original_aligner = DeepseekV4Aligner.forward

    def aligner(self, *args, **kwargs):
        output = original_aligner(self, *args, **kwargs)
        _emit("aligner_projector", output_shape=_shape(output), output_sha256=_sha(output))
        return output

    DeepseekV4Aligner.forward = aligner
    original_embed = DeepseekV41ForCausalLM.embed_multimodal

    def embed(self, **kwargs):
        output = original_embed(self, **kwargs)
        _emit(
            "embed_multimodal", batch_size=len(output),
            output_shapes=[_shape(item) for item in output],
            output_sha256=[_sha(item) for item in output],
        )
        return output

    DeepseekV41ForCausalLM.embed_multimodal = embed
    original_forward = DeepseekV41ForCausalLM.forward

    def forward(self, input_ids, positions, *args, **kwargs):
        inputs_embeds = kwargs.get("inputs_embeds")
        output = original_forward(self, input_ids, positions, *args, **kwargs)
        _emit(
            "language_forward", input_count=len(input_ids),
            image_count=int((input_ids == 129264).sum()),
            positions=[int(positions[0]), int(positions[-1])] if len(positions) else [],
            has_inputs_embeds=inputs_embeds is not None,
            output_shape=_shape(output), output_sha256=_sha(output)
        )
        return output

    DeepseekV41ForCausalLM.forward = forward
    original_logits = DeepseekV41ForCausalLM.compute_logits

    def logits(self, hidden_states, *args, **kwargs):
        output = original_logits(self, hidden_states, *args, **kwargs)
        _emit("logits", output_shape=_shape(output), output_sha256=_sha(output))
        return output

    DeepseekV41ForCausalLM.compute_logits = logits
    original_cache = LruKeyReplicatedSenderCache.get_and_update_item

    def cache(self, mm_item, mm_hash):
        output = original_cache(self, mm_item, mm_hash)
        hit = isinstance(output, tuple) and output[0] is None
        _emit("mm_processor_cache", hit=hit, hash_prefix=mm_hash[:16])
        return output

    LruKeyReplicatedSenderCache.get_and_update_item = cache
    _emit("adapter_installed", mode=mode)
