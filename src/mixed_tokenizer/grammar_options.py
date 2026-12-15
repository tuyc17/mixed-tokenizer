"""Explicit semantic-frontend options, separate from compiler thread/cache policy.

These options alter the language, so the artifact checksum must include them.
In particular, native vLLM's disable_any_whitespace=False maps to True here;
changing only the service flag cannot repair a Grammar already built compact.
"""

from __future__ import annotations

EXACT_GUIDANCE_SEMANTICS = "exact-native-token-v1"
RELAXED_GUIDANCE_SEMANTICS = "relaxed-mixed-token-v1"

NATIVE_JSON_OPTIONS = {
    "any_whitespace": True,
    "indent": None,
    "separators": None,
    "strict_mode": True,
    "max_whitespace_cnt": None,
    "any_order": False,
}
# Empty options deliberately retain the historical literal-trigger contract and
# its artifact digest. The native-special mode is opt-in and Guidance-only.
STRUCTURAL_TAG_OPTIONS = {"trigger_mode": "literal", "native_raw_auto": False}
STRUCTURAL_TAG_TRIGGER_MODES = frozenset(("literal", "native-special"))
LEGACY_JSON_OPTIONS = {
    **NATIVE_JSON_OPTIONS,
    "any_whitespace": False,
    "separators": [",", ":"],
}


def normalize_frontend_options(kind: str, options: dict | None = None) -> dict:
    """Resolve exact native options without silently ignoring unknown fields.

    None preserves the reviewed tight-JSON Python API for old callers. An
    explicit dict uses native defaults; {} therefore means native default
    whitespace. CLI callers can select the native vLLM switch explicitly.
    Non-JSON sources carry their own options in their native source language.
    """
    if kind == "structural_tag":
        if options is None:
            return {}
        if not isinstance(options, dict) or options.keys() - STRUCTURAL_TAG_OPTIONS:
            raise ValueError("unknown structural tag frontend option")
        result = dict(options)
        if type(result.get("native_raw_auto", False)) is not bool:
            raise ValueError("native_raw_auto must be a bool")
        mode = result.get("trigger_mode", "literal")
        if type(mode) is not str or mode not in STRUCTURAL_TAG_TRIGGER_MODES:
            raise ValueError("trigger_mode must be literal or native-special")
        return result
    if kind not in {"json_schema", "json_object"}:
        if options not in (None, {}):
            raise ValueError("frontend options apply only to JSON sources")
        return {}
    if options is not None and (
        not isinstance(options, dict) or options.keys() - NATIVE_JSON_OPTIONS.keys()
    ):
        raise ValueError("unknown semantic frontend option")
    result = dict(LEGACY_JSON_OPTIONS if options is None else NATIVE_JSON_OPTIONS)
    result.update(options or {})
    for name in ("any_whitespace", "strict_mode", "any_order"):
        if type(result[name]) is not bool:
            raise ValueError(f"{name} must be a bool")
    for name, minimum in (("indent", 0), ("max_whitespace_cnt", 1)):
        value = result[name]
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError(f"invalid {name}")
    separators = result["separators"]
    if separators is not None:
        if (
            not isinstance(separators, (tuple, list))
            or len(separators) != 2
            or not all(isinstance(value, str) for value in separators)
        ):
            raise ValueError("separators must contain two strings")
        result["separators"] = list(separators)
    return result


def frontend_options_from_vllm(disable_any_whitespace: bool) -> dict:
    """Use the same pair of arguments as native backend_xgrammar.compile_grammar."""
    if type(disable_any_whitespace) is not bool:
        raise ValueError("disable_any_whitespace must be a bool")
    return normalize_frontend_options(
        "json_schema",
        {
            "any_whitespace": not disable_any_whitespace,
            "separators": [",", ":"] if disable_any_whitespace else None,
        },
    )
