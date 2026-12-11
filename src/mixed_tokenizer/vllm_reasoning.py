"""Carrier-aware adaptations of native ParserEngine model families."""

from __future__ import annotations

from dataclasses import replace

from vllm.parser.deepseek_v4 import DeepSeekV4Parser
from vllm.parser.deepseek_v41 import DeepSeekV41Parser
from vllm.parser.engine.adapters import make_adapters
from vllm.parser.glm47_moe import Glm47MoeParser
from vllm.parser.kimi_k2 import KimiK2Parser
from vllm.parser.qwen3 import Qwen3Parser

from .carrier_parsers import (
    fix_carrier_arg_types,
    kimi_tool_id_and_name,
    make_deepseek_arg_converter,
    make_glm_arg_converter,
    make_qwen_arg_converter,
)
from .transport import bytes_to_carrier


def _binding(tokenizer, name: str):
    envelope = getattr(tokenizer, "parser_terminal_bindings", {})
    return envelope.get("configs", {}).get(name)


def _carrier(mixed, token_id: int) -> str:
    return bytes_to_carrier(mixed.token_bytes(token_id))


class MixedParserEngineCarrier:
    """Replace native literals with trusted carrier/ID-only deployment data."""

    def _carrier_syntax(self):
        name = self.parser_engine_config.name
        return _binding(self.model_tokenizer, name)["syntax_carriers"]

    def _carrier_whitespace(self):
        syntax = self._carrier_syntax()
        return "".join(syntax[f"json_{codepoint}"] for codepoint in (32, 9, 10, 13))

    def _fix_arg_types(self, args_json: str, func_name: str) -> str:
        return fix_carrier_arg_types(
            args_json, self._tools, func_name, self._carrier_syntax()
        )

    def _strip_content_whitespace(self, content: str, tools_called: bool):
        whitespace = " \t\n\r" + self._carrier_whitespace()
        if tools_called:
            if self.parser_engine_config.strip_content_whitespace_with_tools:
                content = content.strip(whitespace)
            elif (
                self.parser_engine_config.drop_whitespace_only_content_before_tools
                and not content.strip(whitespace)
            ):
                content = ""
        return content or None

    def _transform_parser_config(self, config):
        binding = _binding(self.model_tokenizer, config.name)
        if binding is None:
            if config.name == "qwen3" and getattr(self, "_legacy_qwen3", False):
                return config
            raise ValueError(f"{config.name}: mixed parser requires terminal bindings")
        mixed = getattr(self.model_tokenizer, "mixed", None)
        if mixed is None:
            raise ValueError("carrier parser requires a mixed tokenizer")

        native_terminals = config.terminals
        bound_terminals = binding["terminals"]
        if not set(native_terminals).issubset(bound_terminals):
            raise ValueError(f"{config.name}: missing terminal binding")
        terminals = {}
        for role, native_value in native_terminals.items():
            bound_value = bound_terminals[role]
            if isinstance(native_value, tuple):
                if not isinstance(bound_value, list) or len(bound_value) != len(
                    native_value
                ):
                    raise ValueError(f"{role}: terminal alias shape mismatch")
                terminals[role] = tuple(bound_value)
            elif type(bound_value) is not str:
                raise ValueError(f"{role}: terminal shape mismatch")
            else:
                terminals[role] = bound_value

        token_id_terminals = {}
        bound_singletons = binding["token_id_terminals"]
        for role in config.token_id_terminals:
            token_id = bound_singletons.get(role)
            if token_id is not None:
                token_id_terminals[role] = _carrier(mixed, token_id)

        end_terminals = self._reasoning_end_terminals(config)
        if end_terminals is None:
            raise ValueError(f"{config.name}: unsafe reasoning transition config")
        bound_sequences = binding["token_id_terminal_sequences"]
        sequences = {}
        for role in end_terminals:
            if role not in bound_sequences:
                raise ValueError(f"{role}: missing reasoning-end sequence binding")
            native_literals = native_terminals[role]
            native_count = 1 if isinstance(native_literals, str) else len(native_literals)
            if len(bound_sequences[role]) != native_count:
                raise ValueError(f"{role}: reasoning-end alias count mismatch")
            sequences[role] = tuple(
                tuple(sequence) for sequence in bound_sequences[role]
            )

        bound_boundaries = binding["turn_boundary_token_ids"]
        if len(bound_boundaries) != len(config.turn_boundary_tokens):
            raise ValueError(f"{config.name}: turn-boundary count mismatch")
        boundaries = frozenset(_carrier(mixed, token_id) for token_id in bound_boundaries)
        if len(boundaries) != len(bound_boundaries):
            raise ValueError(f"{config.name}: duplicate turn-boundary carrier")
        syntax = binding["syntax_carriers"]
        json_syntax = {
            "quote": syntax["json_34"],
            "escape": syntax["json_92"],
            "object_open": syntax["json_123"],
            "object_close": syntax["json_125"],
            "array_open": syntax["json_91"],
            "array_close": syntax["json_93"],
            "comma": syntax["json_44"],
            "whitespace": "".join(
                syntax[f"json_{codepoint}"] for codepoint in (32, 9, 10, 13)
            ),
        }
        arg_structural_chars = (
            None
            if config.arg_structural_chars is None
            else frozenset(
                syntax[f"json_{ord(char)}"] for char in config.arg_structural_chars
            )
        )
        arg_converter = config.arg_converter
        if config.name == "qwen3":
            arg_converter = make_qwen_arg_converter(terminals, syntax)
        elif config.name == "glm47_moe":
            arg_converter = make_glm_arg_converter(terminals, syntax)
        elif config.name in {"deepseek_v4", "deepseek_v41"}:
            arg_converter = make_deepseek_arg_converter(terminals, syntax)

        return replace(
            config,
            terminals=terminals,
            token_id_terminals=token_id_terminals,
            token_id_terminal_sequences=sequences,
            turn_boundary_tokens=boundaries,
            arg_converter=arg_converter,
            arg_structural_chars=arg_structural_chars,
            json_syntax=json_syntax,
        )


class MixedQwen3Parser(MixedParserEngineCarrier, Qwen3Parser):
    """Run Qwen3 with generic bindings or the historical four-ID fallback."""

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        mixed = getattr(tokenizer, "mixed", None)
        ids = getattr(tokenizer, "qwen3_reasoning_token_ids", None)
        binding = _binding(tokenizer, "qwen3")
        if mixed is None or (binding is None and not ids):
            raise ValueError("mixed_qwen3 requires bound Qwen3 semantic token IDs")
        self._legacy_qwen3 = binding is None
        if self._legacy_qwen3:
            self.THINK_START = _carrier(mixed, ids["think_start"])
            self.THINK_END = _carrier(mixed, ids["think_end"])
            self.TURN_BOUNDARIES = frozenset(
                (_carrier(mixed, ids["im_start"]), _carrier(mixed, ids["im_end"]))
            )
        else:
            terminals = binding["terminals"]
            self.THINK_START = terminals["THINK_START"]
            self.THINK_END = terminals["THINK_END"]
            self.TOOL_START = terminals["TOOL_START"]
            self.TOOL_END = terminals["TOOL_END"]
            self.TURN_BOUNDARIES = frozenset(
                _carrier(mixed, token_id)
                for token_id in binding["turn_boundary_token_ids"]
            )
        super().__init__(tokenizer, tools, **kwargs)
        if self._legacy_qwen3:
            expected_start = ids["think_start"]
            expected_end = ids["think_end"]
            expected_boundaries = frozenset((ids["im_start"], ids["im_end"]))
        else:
            expected_start = binding["token_id_terminals"]["THINK_START"]
            expected_end = binding["token_id_terminals"]["THINK_END"]
            expected_boundaries = frozenset(binding["turn_boundary_token_ids"])
            if ids:
                if (
                    ids["think_start"] != expected_start
                    or ids["think_end"] != expected_end
                    or expected_boundaries != frozenset((ids["im_start"], ids["im_end"]))
                ):
                    raise ValueError("legacy and generic Qwen3 IDs disagree")
        if (
            self._reasoning_start_token_id != expected_start
            or self._reasoning_end_token_id != expected_end
            or self._turn_boundary_token_ids != expected_boundaries
        ):
            raise ValueError("carrier terminals do not resolve to their bound token IDs")


class MixedGlm47MoeParser(MixedParserEngineCarrier, Glm47MoeParser):
    def _whitespace(self):
        return "".join(
            _binding(self.model_tokenizer, "glm47_moe")["syntax_carriers"][
                f"json_{codepoint}"
            ]
            for codepoint in (32, 9, 10, 13)
        )

    def _emit_name_delta(self, idx, deltas, name):
        super()._emit_name_delta(
            idx, deltas, None if name is None else name.strip(self._whitespace())
        )

    def _handle_tool_end(self, event, deltas):
        if 0 <= event.tool_index < len(self._tool_slots):
            self._tool_slots[event.tool_index].name = self._tool_slots[
                event.tool_index
            ].name.strip(self._whitespace())
        super()._handle_tool_end(event, deltas)

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        binding = _binding(tokenizer, "glm47_moe")
        chat_kwargs = dict(kwargs.get("chat_template_kwargs", {}) or {})
        if (
            binding is not None
            and binding["always_thinks"]
            and (
                chat_kwargs.get("thinking") is False
                or chat_kwargs.get("enable_thinking") is False
            )
        ):
            # The trusted builder derived this boolean with the native
            # _glm53_always_thinks predicate; no chat template reaches cloud.
            chat_kwargs.pop("thinking", None)
            chat_kwargs.pop("enable_thinking", None)
            kwargs["chat_template_kwargs"] = chat_kwargs
        super().__init__(tokenizer, tools, **kwargs)


class MixedDeepSeekV4Parser(MixedParserEngineCarrier, DeepSeekV4Parser):
    pass


class MixedDeepSeekV41Parser(MixedParserEngineCarrier, DeepSeekV41Parser):
    pass


class MixedKimiK2Parser(MixedParserEngineCarrier, KimiK2Parser):
    def _extract_tool_id_and_name(self, header):
        return kimi_tool_id_and_name(
            header,
            _binding(self.model_tokenizer, "kimi_k2")["syntax_carriers"],
        )

    def _extract_args_json(self, raw_args, func_name):
        syntax = _binding(self.model_tokenizer, "kimi_k2")["syntax_carriers"]
        whitespace = "".join(
            syntax[f"json_{codepoint}"] for codepoint in (32, 9, 10, 13)
        )
        return raw_args.strip(whitespace) or "{}"

    def __init__(self, tokenizer, tools=None, **kwargs) -> None:
        super().__init__(tokenizer, tools, **kwargs)
        terminals = self.parser_engine_config.token_id_terminals
        self._start_token_id = self.vocab.get(terminals.get("THINK_START"))
        self._end_token_id = self.vocab.get(terminals.get("THINK_END"))
        self._tool_section_start_token_id = self.vocab.get(
            terminals.get("TOOL_SECTION_START")
        )


MixedQwen3ReasoningAdapter, _MixedQwen3ToolAdapterBase = make_adapters(MixedQwen3Parser)


class MixedQwen3ToolAdapter(_MixedQwen3ToolAdapterBase):
    def __init__(self, tokenizer, *args, **kwargs) -> None:
        if _binding(tokenizer, "qwen3") is None:
            raise ValueError("legacy Qwen3 bundles do not include tool bindings")
        super().__init__(tokenizer, *args, **kwargs)


MixedGlm47MoeReasoningAdapter, MixedGlm47MoeToolAdapter = make_adapters(
    MixedGlm47MoeParser
)
MixedDeepSeekV4ReasoningAdapter, MixedDeepSeekV4ToolAdapter = make_adapters(
    MixedDeepSeekV4Parser
)
MixedDeepSeekV41ReasoningAdapter, MixedDeepSeekV41ToolAdapter = make_adapters(
    MixedDeepSeekV41Parser
)
MixedKimiK2ReasoningAdapter, MixedKimiK2ToolAdapter = make_adapters(MixedKimiK2Parser)
