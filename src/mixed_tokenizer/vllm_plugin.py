"""Register opt-in mixed tokenizer, renderer and native-parser adaptations."""


def register() -> None:
    from vllm.reasoning.abs_reasoning_parsers import ReasoningParserManager
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry
    from vllm.tool_parsers import ToolParserManager

    TokenizerRegistry.register(
        "mixed_bytes", "mixed_tokenizer.vllm_tokenizer", "MixedVllmTokenizer"
    )
    RENDERER_REGISTRY.register(
        "mixed_bytes", "mixed_tokenizer.vllm_renderer", "MixedRenderer"
    )
    parsers = {
        "mixed_qwen3": ("MixedQwen3ReasoningAdapter", "MixedQwen3ToolAdapter"),
        "mixed_glm47": ("MixedGlm47MoeReasoningAdapter", "MixedGlm47MoeToolAdapter"),
        "mixed_deepseek_v4": (
            "MixedDeepSeekV4ReasoningAdapter",
            "MixedDeepSeekV4ToolAdapter",
        ),
        "mixed_deepseek_v41": (
            "MixedDeepSeekV41ReasoningAdapter",
            "MixedDeepSeekV41ToolAdapter",
        ),
        "mixed_kimi_k2": ("MixedKimiK2ReasoningAdapter", "MixedKimiK2ToolAdapter"),
    }
    for name, module, class_name in (
        ("mixed_kimi_k3", "mixed_tokenizer.vllm_kimi_k3", "MixedKimiK3ReasoningParser"),
        ("mixed_minimax_m3", "mixed_tokenizer.vllm_minimax_m3", "MixedMiniMaxM3ReasoningParser"),
    ):
        ReasoningParserManager.register_lazy_module(name, module, class_name)
    ToolParserManager.register_lazy_module(
        "mixed_kimi_k3",
        "mixed_tokenizer.vllm_kimi_k3_tools",
        "MixedKimiK3ToolParser",
    )
    ToolParserManager.register_lazy_module(
        "mixed_minimax_m3",
        "mixed_tokenizer.vllm_minimax_m3_tools",
        "MixedMinimaxM3ToolAdapter",
    )
    for name, (reasoning_class, tool_class) in parsers.items():
        ReasoningParserManager.register_lazy_module(
            name, "mixed_tokenizer.vllm_reasoning", reasoning_class
        )
        ToolParserManager.register_lazy_module(
            name, "mixed_tokenizer.vllm_reasoning", tool_class
        )
