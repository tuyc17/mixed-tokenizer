"""Register an opt-in tokenizer and renderer without patching vLLM core."""


def register() -> None:
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    TokenizerRegistry.register(
        "mixed_bytes", "mixed_tokenizer.vllm_tokenizer", "MixedVllmTokenizer"
    )
    RENDERER_REGISTRY.register(
        "mixed_bytes", "mixed_tokenizer.vllm_renderer", "MixedRenderer"
    )
