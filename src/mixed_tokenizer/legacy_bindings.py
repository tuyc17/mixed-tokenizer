"""Validated ID-sequence roles for legacy Kimi-K3 and MiniMax-M3 parsers."""

from __future__ import annotations

import json

from .codec import canonical_json
from .runtime import MixedTokenizer
from .transport import bytes_to_carrier, carrier_to_bytes

LEGACY_BINDINGS_FORMAT = "mixed-legacy-parser-bindings-v1"
LEGACY_ROLES = {
    "kimi_k3": frozenset(
        {
            "think_open",
            "think_close",
            "response_open",
            "response_close",
            "message_close",
        }
    ),
    "minimax_m3": frozenset({"think_start", "think_end"}),
}
KIMI_K3_TOOL_ROLES = frozenset(
    {
        "tools_open",
        "tools_close",
        "call_open",
        "call_close",
        "argument_open",
        "argument_close",
        "attribute_tool",
        "attribute_key",
        "attribute_type",
        "attribute_assignment",
        "attribute_quote_entity",
        "attribute_amp_entity",
        "type_string",
        "xml_whitespace",
        "json_alphabet",
    }
)


def _legacy_role_sets(parser: str) -> tuple[frozenset[str], ...]:
    base = LEGACY_ROLES[parser]
    if parser == "kimi_k3":
        return base, base | KIMI_K3_TOOL_ROLES
    return (base,)


def validate_legacy_parser_bindings(runtime: MixedTokenizer, value: object) -> dict:
    if not isinstance(value, dict) or set(value) != {"format", "configs"}:
        raise ValueError("invalid legacy parser binding envelope")
    if value["format"] != LEGACY_BINDINGS_FORMAT:
        raise ValueError("unsupported legacy parser binding format")
    configs = value["configs"]
    if not isinstance(configs, dict) or set(configs) != {"kimi_k3", "minimax_m3"} & set(
        configs
    ):
        raise ValueError("invalid legacy parser config set")
    if not configs or not set(configs).issubset(LEGACY_ROLES):
        raise ValueError("unknown legacy parser binding")
    for parser, expected_roles in LEGACY_ROLES.items():
        if parser not in configs:
            continue
        config = configs[parser]
        if not isinstance(config, dict) or set(config) != {"roles", "carriers"}:
            raise ValueError(f"{parser}: invalid legacy binding fields")
        roles = config["roles"]
        carriers = config["carriers"]
        if not isinstance(roles, dict) or set(roles) not in _legacy_role_sets(parser):
            raise ValueError(f"{parser}: legacy role set mismatch")
        if not isinstance(carriers, dict) or set(carriers) != set(roles):
            raise ValueError(f"{parser}: legacy carrier role set mismatch")
        for role, sequence in roles.items():
            carrier = carriers[role]
            if not isinstance(carrier, str):
                raise ValueError(f"{parser}.{role}: invalid carrier")
            if not isinstance(sequence, (list, tuple)) or not sequence:
                raise ValueError(f"{parser}.{role}: empty token sequence")
            if any(type(token_id) is not int for token_id in sequence) or any(
                token_id not in runtime.vocab_bytes for token_id in sequence
            ):
                raise ValueError(f"{parser}.{role}: invalid token ID")
            actual = bytes_to_carrier(
                b"".join(runtime.token_bytes(token_id) for token_id in sequence)
            )
            if actual != carrier:
                raise ValueError(f"{parser}.{role}: carrier/ID mismatch")
    for config in configs.values():
        sequences = [tuple(sequence) for sequence in config["roles"].values()]
        if len(set(sequences)) != len(sequences):
            raise ValueError("complete legacy marker sequences must be distinct")
    return json.loads(canonical_json(value))


class LegacyLiteralBinder:
    """Expose only validated integer sequences and their carrier spellings."""

    def __init__(self, tokenizer, parser: str):
        self._mixed = getattr(tokenizer, "mixed", None)
        envelope = getattr(tokenizer, "legacy_parser_bindings", {})
        config = envelope.get("configs", {}).get(parser)
        if self._mixed is None or config is None:
            raise ValueError(f"mixed_{parser} requires legacy token-sequence bindings")
        self._roles = {
            role: tuple(sequence) for role, sequence in config["roles"].items()
        }
        if set(self._roles) not in _legacy_role_sets(parser):
            raise ValueError(f"{parser}: legacy role set mismatch")
        carriers = config.get("carriers")
        if not isinstance(carriers, dict) or set(carriers) != set(self._roles):
            raise ValueError(f"{parser}: legacy carrier role set mismatch")
        self._carriers = {}
        for role, carrier in carriers.items():
            if not isinstance(carrier, str) or carrier != "".join(
                bytes_to_carrier(self._mixed.token_bytes(token_id))
                for token_id in self.ids(role)
            ):
                raise ValueError(f"{parser}.{role}: carrier/ID mismatch")
            self._carriers[role] = carrier

    def ids(self, role: str) -> tuple[int, ...]:
        return self._roles[role]

    def carrier(self, role: str) -> str:
        return self._carriers[role]

    def atomic_id(self, role: str) -> int:
        sequence = self.ids(role)
        if len(sequence) != 1:
            raise ValueError(f"{role} is not an atomic token")
        return sequence[0]

    def encode_carrier(self, text: str) -> tuple[int, ...]:
        """Tokenize already-carrier text; plaintext never enters this API."""
        return tuple(self._mixed.encode_segment(carrier_to_bytes(text)))


def build_legacy_parser_bindings(
    runtime: MixedTokenizer,
    permutation,
    parser: str,
    literals: dict[str, str],
    encode,
    decode,
) -> dict:
    """Trusted builder; encode/decode must be the pinned original tokenizer."""
    if parser not in LEGACY_ROLES or set(literals) not in _legacy_role_sets(parser):
        raise ValueError(f"{parser}: invalid legacy literal roles")
    roles = {}
    carriers = {}
    for role, literal in literals.items():
        sequence = tuple(encode(literal))
        if not sequence or decode(list(sequence)) != literal:
            raise ValueError(f"{parser}.{role}: inexact native token sequence")
        expected = bytes_to_carrier(permutation.apply(literal.encode("utf-8")))
        actual = "".join(
            bytes_to_carrier(runtime.token_bytes(token_id)) for token_id in sequence
        )
        if actual != expected:
            raise ValueError(f"{parser}.{role}: original/mixed sequence mismatch")
        roles[role] = list(sequence)
        carriers[role] = actual
    return validate_legacy_parser_bindings(
        runtime,
        {
            "format": LEGACY_BINDINGS_FORMAT,
            "configs": {parser: {"roles": roles, "carriers": carriers}},
        },
    )
