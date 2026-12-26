"""Opaque native-parser terminal bindings for mixed tokenizer deployments.

The trusted builder alone sees native literals, original tokenizers and the
byte permutation. Deployments contain only semantic role names, carrier
strings and original integer token IDs/sequences.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING

from .codec import canonical_json
from .runtime import MixedTokenizer
from .transport import bytes_to_carrier, carrier_to_bytes

if TYPE_CHECKING:
    from .reference import ReferenceTokenizer

PARSER_BINDINGS_FORMAT = "mixed-parser-terminal-bindings-v1"
PARSER_ENGINE_CONFIGS = frozenset(
    {"qwen3", "glm47_moe", "deepseek_v4", "deepseek_v41", "kimi_k2", "minimax_m3"}
)
_ROLE = re.compile(r"[A-Z][A-Z0-9_]*\Z")
_CONFIG_KEYS = frozenset(
    {
        "terminals",
        "token_id_terminals",
        "token_id_terminal_sequences",
        "turn_boundary_token_ids",
        "always_thinks",
        "syntax_carriers",
    }
)

_JSON_CHARACTERS = frozenset(
    '{}[],":\\-+eE0123456789abcdefABCDEFtRueFalsNn =>\t\r\n'
).union(chr(codepoint) for codepoint in range(32))
_SYNTAX_LITERALS = {
    **{f"json_{ord(char)}": char for char in sorted(_JSON_CHARACTERS)},
    "functions_prefix": "functions.",
    "attr_name": "name",
    "attr_string": "string",
    "attr_true": "true",
    "attr_false": "false",
    "attr_null": "null",
    "minimax_namespace": "]<]minimax[>[",
    "minimax_element_start": "]<]minimax[>[<",
    "minimax_element_end_start": "]<]minimax[>[</",
    "minimax_mixed_text_field": "$text",
}


def _literals(value):
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return ()


def _carrier(runtime: MixedTokenizer, permutation, literal: str) -> str:
    return bytes_to_carrier(permutation.apply(literal.encode("utf-8")))


def _sequence_carrier(runtime: MixedTokenizer, sequence) -> str:
    return "".join(bytes_to_carrier(runtime.token_bytes(token_id)) for token_id in sequence)


def validate_parser_terminal_bindings(
    runtime: MixedTokenizer, value: object
) -> dict:
    """Validate and copy the exact JSON-compatible opaque binding schema."""
    if not isinstance(value, dict) or set(value) != {"format", "configs"}:
        raise ValueError("invalid parser terminal binding envelope")
    if value["format"] != PARSER_BINDINGS_FORMAT:
        raise ValueError("unsupported parser terminal binding format")
    configs = value["configs"]
    if not isinstance(configs, dict) or not configs:
        raise ValueError("parser terminal bindings require at least one config")
    if not set(configs).issubset(PARSER_ENGINE_CONFIGS):
        raise ValueError("unknown parser engine binding")

    for name, config in configs.items():
        if not isinstance(config, dict) or set(config) != _CONFIG_KEYS:
            raise ValueError(f"{name}: invalid parser binding fields")
        terminals = config["terminals"]
        singleton_ids = config["token_id_terminals"]
        sequences = config["token_id_terminal_sequences"]
        boundaries = config["turn_boundary_token_ids"]
        syntax_carriers = config["syntax_carriers"]
        if not isinstance(syntax_carriers, dict) or set(syntax_carriers) != set(
            _SYNTAX_LITERALS
        ):
            raise ValueError(f"{name}: syntax carrier set mismatch")
        for role, carrier in syntax_carriers.items():
            if not isinstance(carrier, str) or not carrier:
                raise ValueError(f"{name}: invalid syntax carrier")
            try:
                carrier_to_bytes(carrier)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name}: invalid syntax carrier") from exc
        if type(config["always_thinks"]) is not bool:
            raise ValueError(f"{name}: always_thinks must be boolean")
        if not isinstance(terminals, dict) or not terminals:
            raise ValueError(f"{name}: terminals must be a nonempty object")
        if (
            not isinstance(singleton_ids, dict)
            or not isinstance(sequences, dict)
            or not isinstance(boundaries, list)
        ):
            raise ValueError(f"{name}: invalid binding container")

        for role, literal_value in terminals.items():
            if not isinstance(role, str) or _ROLE.fullmatch(role) is None:
                raise ValueError(f"{name}: invalid terminal role")
            literals = _literals(literal_value)
            if isinstance(literal_value, (tuple, list)) and (
                not literal_value or any(type(item) is not str for item in literal_value)
            ):
                raise ValueError(f"{name}: invalid terminal aliases")
            if not literals:
                raise ValueError(f"{name}: empty terminal")
            for literal in literals:
                if type(literal) is not str or not literal:
                    raise ValueError(f"{name}: empty/non-string terminal")
                try:
                    carrier_to_bytes(literal)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name}: terminal is not valid carrier") from exc

        if not set(singleton_ids).issubset(terminals) or not set(sequences).issubset(
            terminals
        ):
            raise ValueError(f"{name}: ID binding references an unknown terminal")
        singleton_values = []
        for role, token_id in singleton_ids.items():
            if type(token_id) is not int or token_id not in runtime.vocab_bytes:
                raise ValueError(f"{name}: invalid singleton token ID")
            if type(terminals[role]) is not str:
                raise ValueError(f"{name}: singleton ID cannot bind an alias set")
            if bytes_to_carrier(runtime.token_bytes(token_id)) != terminals[role]:
                raise ValueError(f"{name}: singleton ID/carrier mismatch")
            singleton_values.append(token_id)
        if len(set(singleton_values)) != len(singleton_values):
            raise ValueError(f"{name}: duplicate singleton token IDs")

        for role, bound_sequences in sequences.items():
            if not isinstance(bound_sequences, (list, tuple)):
                raise ValueError(f"{name}: invalid sequence aliases")
            literals = _literals(terminals[role])
            if len(bound_sequences) != len(literals):
                raise ValueError(f"{name}: sequence alias count mismatch")
            for sequence, literal in zip(bound_sequences, literals, strict=True):
                if not isinstance(sequence, (list, tuple)) or not sequence:
                    raise ValueError(f"{name}: empty token sequence")
                if any(type(token_id) is not int for token_id in sequence) or any(
                    token_id not in runtime.vocab_bytes for token_id in sequence
                ):
                    raise ValueError(f"{name}: invalid token ID sequence")
                if _sequence_carrier(runtime, sequence) != literal:
                    raise ValueError(f"{name}: sequence/carrier mismatch")

        if any(type(token_id) is not int for token_id in boundaries) or any(
            token_id not in runtime.vocab_bytes for token_id in boundaries
        ):
            raise ValueError(f"{name}: invalid turn boundary IDs")
        if boundaries != sorted(set(boundaries)):
            raise ValueError(f"{name}: turn boundaries must be sorted and unique")

    # Return a fresh tree so callers cannot mutate a cached native config or
    # a dict retained by a deployment builder.
    return json.loads(canonical_json(value))


def native_parser_engine_config(name: str):
    """Construct the native thinking-enabled config used as binding authority."""
    if name == "qwen3":
        from vllm.parser.qwen3 import Qwen3Parser, qwen3_config

        return qwen3_config(
            thinking=True, turn_boundary_tokens=Qwen3Parser.TURN_BOUNDARIES
        )
    if name == "glm47_moe":
        from vllm.parser.glm47_moe import glm47_moe_config

        return glm47_moe_config(thinking=True)
    if name == "deepseek_v4":
        from vllm.parser.deepseek_v4 import deepseek_v4_config

        return deepseek_v4_config(thinking=True)
    if name == "deepseek_v41":
        from vllm.parser.deepseek_v41 import deepseek_v41_config

        return deepseek_v41_config(thinking=True)
    if name == "kimi_k2":
        from vllm.parser.kimi_k2 import kimi_k2_config

        return kimi_k2_config(thinking=True)
    if name == "minimax_m3":
        from vllm.parser.minimax_m3 import minimax_m3_config

        return minimax_m3_config()
    raise ValueError(f"unsupported native parser config: {name}")


def _reasoning_end_terminal_roles(config) -> dict:
    """Terminal roles that end reasoning, derived from the config itself.

    Mirrors the engine's own derivation (ParserEngine
    ._derive_reasoning_end_token_ids): a REASONING-state terminal whose
    transition emits REASONING_END is a reasoning end; any other transition
    that leaves REASONING without that event makes the end implicit, so no
    complete binding exists. Works for every ParserEngineConfig family
    instead of a per-model list.
    """
    from vllm.parser.engine.events import EventType
    from vllm.parser.engine.parser_engine_config import ParserState

    end_terminals: dict[str, str] = {}
    for (state, terminal), transition in config.transitions.items():
        if state != ParserState.REASONING:
            continue
        if EventType.REASONING_END in transition.events:
            end_terminals.setdefault(terminal, transition.next_state)
        elif transition.next_state != ParserState.REASONING:
            return {}
    return end_terminals


def build_parser_terminal_bindings(
    reference: ReferenceTokenizer,
    runtime: MixedTokenizer,
    permutation,
    native_parser: str,
    chat_template: str | None = None,
) -> dict:
    """Bind one native parser family using trusted original-tokenizer data."""
    config = native_parser_engine_config(native_parser)
    if config.name != native_parser:
        raise ValueError("native parser name changed without a binding review")
    if reference.effective_tokenizer_json is None:
        raise ValueError("ParserEngine binding requires an effective native tokenizer")
    if reference.native_tiktoken_model is not None:
        from .tiktoken_native import native_tiktoken_encoding

        original = native_tiktoken_encoding(reference)

        def encode_literal(literal):
            return tuple(original.encode(literal, allowed_special="all"))

        def exact_singleton(literal):
            sequence = encode_literal(literal)
            return sequence[0] if len(sequence) == 1 else None

        def decode_sequence(sequence):
            return original.decode(list(sequence))

    else:
        from tokenizers import Tokenizer

        original = Tokenizer.from_str(
            reference.effective_tokenizer_json.decode("utf-8")
        )
        original_vocab = original.get_vocab()

        def encode_literal(literal):
            return tuple(original.encode(literal, add_special_tokens=False).ids)

        def exact_singleton(literal):
            return original_vocab.get(literal)

        def decode_sequence(sequence):
            return original.decode(list(sequence), skip_special_tokens=False)

    terminals = {}
    for role, native_value in config.terminals.items():
        native_literals = _literals(native_value)
        carrier_literals = [
            _carrier(runtime, permutation, literal) for literal in native_literals
        ]
        terminals[role] = (
            carrier_literals[0] if isinstance(native_value, str) else carrier_literals
        )

    singleton_ids = {}
    for role, literal in config.token_id_terminals.items():
        token_id = exact_singleton(literal)
        if token_id is None:
            continue
        if _sequence_carrier(runtime, (token_id,)) != _carrier(
            runtime, permutation, literal
        ):
            raise ValueError(f"{role}: original/mixed singleton mismatch")
        singleton_ids[role] = token_id

    end_terminals = _reasoning_end_terminal_roles(config)
    if not end_terminals and native_parser != "minimax_m3":
        raise ValueError("native parser has no complete reasoning-end configuration")
    sequence_bindings = {}
    for role in end_terminals:
        native_literals = _literals(config.terminals[role])
        bound_sequences = []
        for literal in native_literals:
            singleton = exact_singleton(literal)
            if singleton is not None:
                sequence = (singleton,)
            else:
                sequence = encode_literal(literal)
            if not sequence or decode_sequence(sequence) != literal:
                raise ValueError(f"{role}: native literal lacks an exact ID sequence")
            if _sequence_carrier(runtime, sequence) != _carrier(
                runtime, permutation, literal
            ):
                raise ValueError(f"{role}: original/mixed sequence mismatch")
            bound_sequences.append(list(sequence))
        sequence_bindings[role] = bound_sequences

    boundary_ids = []
    for literal in config.turn_boundary_tokens:
        token_id = exact_singleton(literal)
        if token_id is None:
            raise ValueError("turn boundary must be an exact singleton token")
        if _sequence_carrier(runtime, (token_id,)) != _carrier(
            runtime, permutation, literal
        ):
            raise ValueError("original/mixed turn-boundary mismatch")
        boundary_ids.append(token_id)

    syntax_carriers = {
        role: _carrier(runtime, permutation, literal)
        for role, literal in _SYNTAX_LITERALS.items()
    }
    always_thinks = bool(
        native_parser == "glm47_moe"
        and isinstance(chat_template, str)
        and "[gMASK]<sop>" in chat_template
        and "Reasoning Effort:" in chat_template
        and "enable_thinking" not in chat_template
        and "<tool_call>" in chat_template
        and "<arg_key>" in chat_template
        and "<arg_value>" in chat_template
    )
    value = {
        "format": PARSER_BINDINGS_FORMAT,
        "configs": {
            native_parser: {
                "terminals": terminals,
                "token_id_terminals": singleton_ids,
                "token_id_terminal_sequences": sequence_bindings,
                "turn_boundary_token_ids": sorted(set(boundary_ids)),
                "always_thinks": always_thinks,
                "syntax_carriers": syntax_carriers,
            }
        },
    }
    return validate_parser_terminal_bindings(runtime, value)
