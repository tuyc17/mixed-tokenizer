"""Trusted LLGuidance Scheme-3 artifact construction.

This module is never imported by the deployed runtime. It is the only stage-3
LLGuidance path that can read the source tokenizer, original grammar, or byte
permutation. Publication contains only the stage-2 prepared deployment bytes.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from .build import load_trusted_mapping
from .codec import parse_json, read_bounded_bytes
from .grammar_options import (
    EXACT_GUIDANCE_SEMANTICS,
    RELAXED_GUIDANCE_SEMANTICS,
    normalize_frontend_options,
)
from .grammar_build import (
    _gzip_diagnostics_enabled,
    lower_extended_structural_tag,
    lower_qwen_structural_tag,
    uses_extended_native_structural_tag,
)
from .reference import load_reference
from .runtime import MixedTokenizer

LGRAM_PREFIX = "lgram_"
LGRAM_FORMAT = "llguidance-mixed-prepared-grammar-v1"
LGRAM_RELAXED_FORMAT = "llguidance-mixed-relaxed-prepared-grammar-v1"
DIRECT_TAIL_STATES_ENV = "MIXED_LLG_DIRECT_TAIL_MAX_STATES"
DIRECT_TAIL_DEPTH_ENV = "MIXED_LLG_DIRECT_TAIL_MAX_DEPTH"


def _direct_tail_integer(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name, str(default))
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be an integer") from None
    if str(value) != raw or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be a canonical integer in [{minimum}, {maximum}]")
    return value


def direct_tail_prepare_limits():
    """Return explicit, serializable trusted-prepare limits and provenance."""
    import llguidance

    values = {
        "max_direct_tail_states": _direct_tail_integer(
            DIRECT_TAIL_STATES_ENV, 4096, 1, 1_000_000
        ),
        "max_direct_tail_depth": _direct_tail_integer(
            DIRECT_TAIL_DEPTH_ENV, 16, 0, 64
        ),
    }
    return llguidance.LLParserLimits(**values), values


def _write_new_bytes(path: Path, raw: bytes) -> None:
    """Atomically create one immutable prepared artifact, never replace it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".lgram-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def _publish_lgram(path: Path, raw: bytes) -> None:
    """Idempotently publish exact prepared bytes, including concurrent losers."""
    if path.exists():
        if read_bounded_bytes(path) != raw:
            raise ValueError("existing grammar handle has different content")
        return
    try:
        _write_new_bytes(path, raw)
    except FileExistsError as error:
        if read_bounded_bytes(path) != raw:
            raise ValueError("existing grammar handle has different content") from error


def _strict_additional_properties(value: object) -> None:
    """Match the reviewed native Guidance strict-object frontend recursively."""
    if isinstance(value, dict):
        for key in (
            "properties",
            "patternProperties",
            "$defs",
            "definitions",
            "dependentSchemas",
            "dependencies",
        ):
            children = value.get(key)
            if isinstance(children, dict):
                for child in children.values():
                    _strict_additional_properties(child)
        for key in (
            "additionalProperties",
            "unevaluatedProperties",
            "propertyNames",
            "contains",
            "additionalItems",
            "unevaluatedItems",
            "not",
            "if",
            "then",
            "else",
            "contentSchema",
            "items",
            "prefixItems",
            "allOf",
            "anyOf",
            "oneOf",
        ):
            child = value.get(key)
            if isinstance(child, (dict, list)):
                _strict_additional_properties(child)
        if "additionalProperties" not in value and (
            isinstance(value.get("properties"), dict)
            or isinstance(value.get("patternProperties"), dict)
        ):
            value["additionalProperties"] = False
    elif isinstance(value, list):
        for child in value:
            _strict_additional_properties(child)


def _json_object(source: object, label: str) -> dict:
    if isinstance(source, str):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as error:
            raise ValueError(f"{label} must be valid JSON") from error
    if not isinstance(source, dict):
        raise TypeError(f"{label} must be an object")
    return json.loads(json.dumps(source, ensure_ascii=False, allow_nan=False))


def _json_schema(source: object, options: dict) -> dict:
    source = _json_object(source, "JSON schema")
    if options["strict_mode"]:
        _strict_additional_properties(source)
    return source


def validate_source_nesting(kind: str, source: object) -> None:
    """Apply native admission limits before recursive schema rewriting."""
    if kind not in {"json_schema", "json_object", "structural_tag"}:
        return
    from vllm.sampling_params import check_json_nesting

    document = {"type": "object"} if kind == "json_object" else source
    check_json_nesting(document, structural_tag=kind == "structural_tag")


def _lower_minimax_triggered_tags(source: dict) -> dict:
    """Lower MiniMax auto tools to exact zero/one-tag modern AST branches."""
    root_format = source.get("format")
    if not isinstance(root_format, dict) or root_format.get("type") != "triggered_tags":
        return source
    tags = root_format.get("tags")
    if not isinstance(tags, list) or not tags or not all(
        isinstance(tag, dict)
        and isinstance(tag.get("content"), dict)
        and tag["content"].get("style") == "minimax_m3_xml"
        for tag in tags
    ):
        return source
    from vllm.tool_parsers.structural_tag_registry import (
        _MINIMAX_M3_NAMESPACE,
        _MINIMAX_M3_NAMESPACE_TOKEN,
        _MINIMAX_M3_TOOL_CALL_END_TOKEN,
        _MINIMAX_M3_TOOL_CALL_START_TOKEN,
        _MINIMAX_M3_TOOL_TRIGGER,
    )

    allowed = {"type", "triggers", "tags", "at_least_one", "stop_after_first", "excludes"}
    if set(root_format) - allowed:
        raise ValueError("MiniMax triggered_tags contains unsupported fields")
    triggers = root_format.get("triggers")
    excludes = root_format.get("excludes", [])
    if triggers != [_MINIMAX_M3_TOOL_TRIGGER]:
        raise ValueError("MiniMax triggered_tags has an unexpected tool trigger")
    if not isinstance(excludes, list) or any(
        not isinstance(item, str) or not item for item in excludes
    ):
        raise ValueError("MiniMax triggered_tags requires literal excludes")
    at_least_one = root_format.get("at_least_one", False)
    if type(at_least_one) is not bool or root_format.get("stop_after_first") is not True:
        raise ValueError("MiniMax triggered_tags lowering requires stop_after_first=true")

    pinned_tags = []
    final_marker = _MINIMAX_M3_NAMESPACE + "</tool_call>"
    for tag in tags:
        begin = tag.get("begin")
        end = tag.get("end")
        if (
            tag.get("type") != "tag"
            or not isinstance(begin, str)
            or not begin.startswith(_MINIMAX_M3_TOOL_TRIGGER + "\n" + _MINIMAX_M3_NAMESPACE)
            or not isinstance(end, str)
            or not end.endswith(final_marker)
            or not end[: -len(final_marker)].endswith("\n")
        ):
            raise ValueError("MiniMax auto tag has unexpected outer tool markers")
        # Once the call branch is selected, use the same reviewed native outer
        # token boundaries as required/named. Free-text branches retain their
        # exact string-trigger exclusions, so auto still admits no tool call.
        pinned_tags.append(
            {
                "type": "tag",
                "begin": {"type": "token", "token": _MINIMAX_M3_NAMESPACE_TOKEN},
                "content": {
                    "type": "sequence",
                    "elements": [
                        {"type": "token", "token": _MINIMAX_M3_TOOL_CALL_START_TOKEN},
                        {
                            "type": "const_string",
                            "value": begin[len(_MINIMAX_M3_TOOL_TRIGGER) :],
                        },
                        tag["content"],
                        {
                            "type": "const_string",
                            "value": end[: -len(final_marker)],
                        },
                        {"type": "token", "token": _MINIMAX_M3_NAMESPACE_TOKEN},
                    ],
                },
                "end": {"type": "token", "token": _MINIMAX_M3_TOOL_CALL_END_TOKEN},
            }
        )

    def free_text():
        return {
            "type": "any_text",
            "excludes": list(dict.fromkeys([*triggers, *excludes])),
        }

    choice = (
        pinned_tags[0]
        if len(pinned_tags) == 1
        else {"type": "or", "elements": pinned_tags}
    )
    call = {"type": "sequence", "elements": [free_text(), choice, free_text()]}
    branches = [call] if at_least_one else [free_text(), call]
    return {
        "type": "structural_tag",
        "format": {"type": "or", "elements": branches},
    }





def _contains_native_literal_token_union(node) -> bool:
    if isinstance(node, dict):
        if node.get("type") == "or":
            elements = node.get("elements")
            if (
                isinstance(elements, list)
                and len(elements) == 2
                and {item.get("type") for item in elements if isinstance(item, dict)}
                == {"const_string", "token"}
            ):
                return True
        return any(_contains_native_literal_token_union(value) for value in node.values())
    if isinstance(node, list):
        return any(_contains_native_literal_token_union(value) for value in node)
    return False


def _enable_native_model_tokenization(grammar: str) -> str:
    """Mark explicit native model tokenization separately from direct-ID support."""
    prefix = "%llguidance "
    if grammar.startswith(prefix):
        header, body = grammar.split("\n", 1)
        options = json.loads(header[len(prefix):])
    else:
        options, body = {}, grammar
    options["no_forcing"] = True
    options["model_tokenization"] = True
    return prefix + json.dumps(options, sort_keys=True, separators=(",", ":")) + "\n" + body


def _serialize_kimi3_response_tools(
    source: dict,
    native_decoded_vocab,
    *,
    scheme3_transport: bool = False,
    native_special_token_ids=None,
    native_terminal_token_ids=None,
) -> str | None:
    """Bind Kimi3 response text to its native close token before tool AST."""
    root = source.get("format")
    elements = root.get("elements") if isinstance(root, dict) and root.get("type") == "sequence" else None
    if not isinstance(elements, list) or len(elements) != 4:
        return None
    initial, response, tools, final = elements
    if not (
        initial.get("type") == "optional"
        and initial.get("content") == {"type": "const_string", "value": "<|open|>response<|sep|>"}
        and response.get("type") == "tag"
        and response.get("begin") == ""
        and response.get("end") == "<|close|>response<|sep|>"
        and isinstance(response.get("content"), dict)
        and response["content"].get("type") == "any_text"
        and final.get("type") == "optional"
        and final.get("content") == {"type": "const_string", "value": "<|close|>message<|sep|>"}
    ):
        return None
    if tools.get("type") == "optional":
        tools = tools.get("content")
    if not isinstance(tools, dict) or tools.get("type") != "tag" or not str(tools.get("begin", "")).startswith("<|open|>tools<|sep|>"):
        return None
    if native_decoded_vocab is None:
        raise ValueError("Kimi3 response lowering requires native decoded vocabulary")

    def marker_id(marker: str) -> int:
        raw = marker.encode("utf-8")
        matches = [index for index, value in enumerate(native_decoded_vocab) if value == raw]
        if len(matches) != 1:
            raise ValueError("Kimi3 response marker token binding is ambiguous")
        return matches[0]

    open_id = marker_id("<|open|>")
    separator_id = marker_id("<|sep|>")
    close_id = marker_id("<|close|>")
    side_root = {"type": "structural_tag", "format": {"type": "sequence", "elements": [
        {"type": "const_string", "value": "response"},
        {"type": "token", "token": separator_id},
        elements[2],
        final,
    ]}}
    side_root = lower_extended_structural_tag(side_root, native_decoded_vocab)
    import llguidance
    from vllm.v1.structured_output.structural_tag import serialize_modern_structural_tag

    side_lark = serialize_modern_structural_tag(side_root)
    if side_lark is None or not side_lark.startswith("%llguidance {}\n"):
        raise ValueError("Kimi3 response side grammar did not lower to modern AST")
    side_lark = side_lark[len("%llguidance {}\n"):]
    tag = llguidance.StructTag(
        trigger="<|close|>", begin="<|close|>", grammar=side_lark, end=""
    )
    serialized = llguidance.StructTag.to_grammar([tag], assume_special=True)
    document = json.loads(serialized)
    main = document["grammars"][0]["lark_grammar"]
    if "start: (tag_0)* tag_end" not in main or f"<|close|>" not in main:
        raise ValueError("Kimi3 response trigger grammar has an unexpected shape")
    main = main.replace(
        "start: (tag_0)* tag_end", "start: initial? tag_0 tag_end", 1
    )
    main += f'\ninitial: <[{open_id}]> "response" <[{separator_id}]>\n'
    if scheme3_transport:
        # Native XGrammar any_text exposes arbitrary token IDs, including
        # invalid UTF-8, 0xFF, and added/special tokens. Stock LLGuidance's
        # Unicode TAG_TEXT plus direct structural markers omits those paths.
        # Add them only to the deployed Scheme-3 transport grammar; the stock
        # native parser and the original native XGrammar AST stay unchanged.
        if native_special_token_ids is None or native_terminal_token_ids is None:
            raise ValueError("Kimi3 Scheme-3 response requires bound native token IDs")
        ff_ids = [index for index, value in enumerate(native_decoded_vocab) if value == b"\xff"]
        if len(ff_ids) != 1:
            raise ValueError("Kimi3 native 0xFF token binding is ambiguous")
        excluded = set(native_terminal_token_ids) | {open_id, close_id}
        direct_ids = sorted(
            (set(native_special_token_ids) - excluded) | set(ff_ids)
        )
        if not direct_ids:
            raise ValueError("Kimi3 native any-text direct-ID set is empty")
        ranges = []
        start = previous = direct_ids[0]
        for token_id in direct_ids[1:]:
            if token_id == previous + 1:
                previous = token_id
                continue
            ranges.append(str(start) if start == previous else f"{start}-{previous}")
            start = previous = token_id
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        old_tag = "tag_0: TAG_TEXT <|close|>  @tag_0_grm"
        if main.count(old_tag) != 1:
            raise ValueError("Kimi3 native response text rule is unavailable")
        response_rule = f"""tag_0: response_text <|close|>  @tag_0_grm
response_text: TAG_TEXT | native_invalid_response | native_direct_response
native_invalid_response: @native_invalid_response
native_direct_response: (TAG_TEXT | native_invalid_response) <[{','.join(ranges)}]> response_text"""
        main = main.replace(old_tag, response_rule, 1)
        document["grammars"].append({
            "name": "native_invalid_response",
            "lark_grammar": (
                "start: NATIVE_INVALID_RESPONSE\n"
                "NATIVE_INVALID_RESPONSE: ~/(?s:.*)/ & "
                "~/(?s:.*)<\\|close\\|>(?s:.*)/\n"
            ),
        })
        main = _enable_native_model_tokenization(main)
    # The literal trigger is resolved by native StructTag; retain an explicit
    # assertion that it is the same unique native ID used by the side tokens.
    if close_id < 0:
        raise ValueError("invalid Kimi3 close token")
    document["grammars"][0]["lark_grammar"] = main
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))

def _serialize_deepseek_lazy_auto(source: dict, native_decoded_vocab) -> str | None:
    """Use native lazy triggers for non-special DSML BPE marker sequences."""
    root = source.get("format")
    if not isinstance(root, dict) or root.get("type") != "triggered_tags":
        return None
    triggers = root.get("triggers")
    tags = root.get("tags")
    if not isinstance(triggers, list) or not isinstance(tags, list) or not tags:
        return None
    is_deepseek = True
    for outer in tags:
        content = outer.get("content", {}) if isinstance(outer, dict) else {}
        nested = content.get("tags") if content.get("type") == "tags_with_separator" else None
        if not isinstance(nested, list) or not nested or any(
            not isinstance(inner, dict)
            or not isinstance(inner.get("content"), dict)
            or inner["content"].get("style") not in {"deepseek_xml", "deepseek_v4_1_xml"}
            for inner in nested
        ):
            is_deepseek = False
            break
    if not is_deepseek:
        return None
    if (
        not triggers
        or any(not isinstance(item, str) or not item for item in triggers)
        or root.get("stop_after_first") is not True
        or type(root.get("at_least_one", False)) is not bool
        or set(root.get("excludes", [])) - {"<think>", "</think>"}
    ):
        raise ValueError("DeepSeek lazy auto has unsupported trigger semantics")
    import llguidance
    from vllm.v1.structured_output.structural_tag import serialize_modern_structural_tag

    struct_tags = []
    for outer in tags:
        if set(outer) != {"type", "begin", "content", "end"} or outer.get("type") != "tag":
            raise ValueError("DeepSeek lazy auto outer tag is invalid")
        begin = outer["begin"]
        matches = [item for item in triggers if isinstance(begin, str) and begin.startswith(item)]
        if len(matches) != 1 or not isinstance(outer["end"], str):
            raise ValueError("DeepSeek lazy auto trigger binding is ambiguous")
        side_root = {"type": "structural_tag", "format": outer["content"]}
        side_root = lower_extended_structural_tag(side_root, native_decoded_vocab)
        side_lark = serialize_modern_structural_tag(side_root)
        if side_lark is None or not side_lark.startswith("%llguidance {}\n"):
            raise ValueError("DeepSeek lazy auto inner grammar did not lower to modern AST")
        side_lark = side_lark[len("%llguidance {}\n"):]
        struct_tags.append(llguidance.StructTag(
            trigger=matches[0], begin=begin, grammar=side_lark, end=outer["end"]
        ))
    serialized = llguidance.StructTag.to_grammar(struct_tags, assume_special=False)
    document = json.loads(serialized)
    main = document["grammars"][0]["lark_grammar"]
    suffix = ")? tag_end" if not root.get("at_least_one", False) else ") tag_end"
    if ")* tag_end" not in main:
        raise ValueError("DeepSeek lazy auto start rule has an unexpected shape")
    main = main.replace(")* tag_end", suffix, 1)
    document["grammars"][0]["lark_grammar"] = main
    return json.dumps(document, ensure_ascii=False, separators=(",", ":"))

def serialize_llguidance_grammar(
    kind: str,
    source: str | dict | list,
    options: dict,
    *,
    qwen_tool_token_ids: tuple[int, int] | None = None,
    native_decoded_vocab=None,
    scheme3_transport: bool = False,
    native_special_token_ids=None,
    native_terminal_token_ids=None,
) -> str:
    """Serialize through LLGuidance's native frontends, never XGrammar IR."""
    validate_source_nesting(kind, source)
    import llguidance

    if kind in {"json_schema", "json_object"}:
        if options["indent"] is not None or options["max_whitespace_cnt"] is not None:
            raise ValueError("LLGuidance has no equivalent indented JSON frontend")
        if options["any_order"]:
            raise ValueError("LLGuidance has no equivalent XGrammar any_order mode")
        schema = (
            _json_schema(source, options)
            if kind == "json_schema"
            else _json_schema({"type": "object"}, options)
        )
        defaults = {"whitespace_flexible": options["any_whitespace"]}
        separators = options["separators"]
        if separators is not None:
            defaults["item_separator"], defaults["key_separator"] = separators
        return llguidance.LLMatcher.grammar_from_json_schema(schema, defaults=defaults)
    if kind != "structural_tag" and options != {}:
        raise ValueError("frontend options apply only to JSON sources")
    if kind == "regex":
        return llguidance.grammar_from("regex", source)
    if kind in {"lark", "ebnf", "grammar"}:
        return llguidance.grammar_from(kind, source)
    if kind == "choice":
        return llguidance.grammar_from("choice", source)
    if kind == "structural_tag":
        options = normalize_frontend_options(kind, options)
        if options.get("native_raw_auto", False):
            raise ValueError("native_raw_auto is an XGrammar-only frontend option")
        trigger_mode = options.get("trigger_mode", "literal")
        source = _json_object(source, "structural tag")
        from vllm.v1.structured_output.structural_tag import (
            serialize_modern_structural_tag,
        )

        source = _lower_minimax_triggered_tags(source)
        source = lower_qwen_structural_tag(source, qwen_tool_token_ids)
        kimi3_response = _serialize_kimi3_response_tools(
            source,
            native_decoded_vocab,
            scheme3_transport=scheme3_transport,
            native_special_token_ids=native_special_token_ids,
            native_terminal_token_ids=native_terminal_token_ids,
        )
        if kimi3_response is not None:
            return kimi3_response
        deepseek_lazy = _serialize_deepseek_lazy_auto(source, native_decoded_vocab)
        if deepseek_lazy is not None:
            return deepseek_lazy
        extended_native = uses_extended_native_structural_tag(source)
        if extended_native:
            source = lower_extended_structural_tag(
                source, native_decoded_vocab, guidance_auto=True
            )
        modern = serialize_modern_structural_tag(source)
        if modern is not None:
            if extended_native:
                prefix = "%llguidance {}\n"
                if not modern.startswith(prefix):
                    raise ValueError("extended native Guidance grammar lacks options header")
                if _contains_native_literal_token_union(source):
                    modern = _enable_native_model_tokenization(modern)
            if trigger_mode != "literal":
                raise ValueError("trigger_mode applies only to legacy structural tags")
            return modern
        triggers = source["triggers"]
        structures = source["structures"]
        if not isinstance(triggers, list) or not isinstance(structures, list):
            raise ValueError("invalid structural tag source")
        tags = []
        native_stock_schema = trigger_mode == "native-special"
        schema_options = normalize_frontend_options(
            "json_schema",
            {
                "strict_mode": not native_stock_schema,
                "any_whitespace": native_stock_schema,
                "separators": None if native_stock_schema else [",", ":"],
            },
        )
        for structure in structures:
            begin = structure["begin"]
            trigger = next((item for item in triggers if begin.startswith(item)), None)
            if trigger is None:
                raise ValueError("structural tag begin has no matching trigger")
            schema = _json_schema(structure["schema"], schema_options)
            grammar = schema
            if native_stock_schema:
                # Reproduce stock vLLM's internal _process_schema exactly,
                # including its serialized {"grammars": ...} wrapper. Native
                # consequently ignores wrapped schema constraints; parity must
                # not "repair" that behavior. Legacy literal remains the
                # explicit direct-schema strict/compact compatibility path.
                grammar = llguidance.LLMatcher.grammar_from_json_schema(
                    schema, defaults={"whitespace_flexible": True}
                )
            tags.append(
                llguidance.StructTag(
                    trigger=trigger,
                    begin=begin,
                    grammar=grammar,
                    end=structure["end"],
                )
            )
        if not tags:
            raise ValueError("structural tag requires at least one structure")
        # Legacy/default calls retain literal bytes. Opt-in native-special mode
        # reproduces stock vLLM's StructTag.to_grammar(tags) default exactly:
        # angle-bracket triggers are direct token IDs; other triggers retain the
        # native literal fallback rather than silently changing their meaning.
        text_regex = source.get("text_regex", r"(.|\n)*")
        if not isinstance(text_regex, str):
            raise ValueError("structural tag text_regex must be a string")
        serialized = llguidance.StructTag.to_grammar(
            tags,
            assume_special=trigger_mode == "native-special",
            text_regex=text_regex,
        )
        required_structure = source.get("required_structure", False)
        if type(required_structure) is not bool:
            raise ValueError("required_structure must be a boolean")
        if required_structure:
            if len(tags) != 1:
                raise ValueError("required_structure currently requires one tag")
            marker = "start: (tag_0)* tag_end"
            if marker not in serialized:
                raise ValueError("required_structure expects the direct StructTag grammar")
            serialized = serialized.replace(marker, "start: tag_0 tag_end", 1)
        try:
            document = json.loads(serialized)
        except json.JSONDecodeError:
            document = None
        if isinstance(document, dict) and "grammars" in document:
            return serialized
        return llguidance.LLMatcher.grammar_from_lark(serialized)
    raise ValueError("unsupported grammar source kind")


def _llguidance_native_metadata(reference):
    """Build immutable native vocab data once for a trusted model context."""
    added = {
        entry["id"]: entry["content"].encode("utf-8")
        for entry in reference.tokenizer.get("added_tokens", [])
        if isinstance(entry, dict) and isinstance(entry.get("id"), int)
    }
    decoded = tuple(
        reference.vocab.get(token_id, added.get(token_id, b""))
        for token_id in range(reference.vocab_size)
    )
    return decoded, tuple(sorted(added)), tuple(reference.stop_token_ids)


def build_llguidance_grammar(
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    kind: str,
    source: str | dict | list,
    output_dir: Path,
    *,
    frontend_options: dict | None = None,
    selection: str = "explicit",
    fallback_reason: str | None = None,
    model_profile=None,
    native_options=None,
    _context=None,
    _semantics=LGRAM_FORMAT,
) -> dict:
    """Compile and publish exactly one prepared LLGuidance deployment artifact."""
    if _semantics not in {LGRAM_FORMAT, LGRAM_RELAXED_FORMAT}:
        raise ValueError("unknown LLGuidance prepared-grammar semantics")
    if _semantics == LGRAM_RELAXED_FORMAT and _context is None:
        raise ValueError("relaxed prototype requires a reusable TrustedBuildContext")
    start = time.perf_counter()
    options = normalize_frontend_options(kind, frontend_options)
    if _context is None:
        mixed = MixedTokenizer.from_file(artifact)
        reference = load_reference(source_dir, model_profile, native_options=native_options)
        if mixed.model_vocab_size != reference.vocab_size:
            raise ValueError("model vocabulary width differs from the source")
        permutation = load_trusted_mapping(
            trusted_map,
            profile_id=mixed.profile_id,
            artifact_digest=mixed.artifact_digest,
            permutation_commitment=mixed.permutation_commitment,
        )
    else:
        mixed = _context.mixed
        reference = _context.reference
        permutation = _context.permutation
    qwen_tool_token_ids = None
    if kind == "structural_tag" and '"qwen_xml"' in json.dumps(source):
        added = reference.tokenizer.get("added_tokens", [])
        resolved = []
        for marker in ("<tool_call>", "</tool_call>"):
            matches = [
                entry.get("id")
                for entry in added
                if isinstance(entry, dict) and entry.get("content") == marker
            ]
            if len(matches) != 1 or type(matches[0]) is not int:
                raise ValueError("Qwen native tool marker token binding is ambiguous")
            resolved.append(matches[0])
        qwen_tool_token_ids = (resolved[0], resolved[1])
    native_decoded_vocab = None
    native_special_token_ids = None
    native_terminal_token_ids = None
    if kind == "structural_tag":
        if _context is None:
            metadata = _llguidance_native_metadata(reference)
        else:
            metadata = _context.llguidance_native_metadata()
        native_decoded_vocab, native_special_token_ids, native_terminal_token_ids = metadata
    grammar = serialize_llguidance_grammar(
        kind,
        source,
        options,
        qwen_tool_token_ids=qwen_tool_token_ids,
        native_decoded_vocab=native_decoded_vocab,
        scheme3_transport=True,
        native_special_token_ids=native_special_token_ids,
        native_terminal_token_ids=native_terminal_token_ids,
    )
    prepare_limits, prepare_limit_values = direct_tail_prepare_limits()

    if _context is not None:
        if _semantics == LGRAM_RELAXED_FORMAT:
            prepared = _context.llguidance().prepare_relaxed_grammar(
                grammar, limits=prepare_limits
            )
        else:
            prepared = _context.llguidance().prepare_grammar(grammar, limits=prepare_limits)
    else:
        native_tokenizer_json = reference.effective_tokenizer_json or read_bounded_bytes(
            Path(source_dir) / "tokenizer.json"
        )
        mixed_artifact = read_bounded_bytes(artifact)
        if reference.native_tiktoken_model is not None:
            from llguidance import prepare_scheme3_grammar_tiktoken

            prepared = prepare_scheme3_grammar_tiktoken(
                grammar,
                native_tokenizer_json,
                reference.native_tiktoken_model,
                mixed_artifact,
                permutation.table,
                limits=prepare_limits,
            )
        else:
            from llguidance import prepare_scheme3_grammar

            prepared = prepare_scheme3_grammar(
                grammar,
                native_tokenizer_json,
                mixed_artifact,
                permutation.table,
                limits=prepare_limits,
            )
    document = parse_json(prepared)
    if not isinstance(document, dict) or document.get("format") != _semantics:
        raise ValueError("invalid prepared LLGuidance deployment artifact")
    digest = hashlib.sha256(prepared).hexdigest()
    handle = LGRAM_PREFIX + digest
    path = Path(output_dir) / (handle + ".json")
    _publish_lgram(path, prepared)
    result = {
        "backend": "guidance",
        "selection": selection,
        "handle": handle,
        "path": str(path.resolve()),
        "diagnostic_only": False,
        "experimental_unproven": False,
        "semantics": (
            RELAXED_GUIDANCE_SEMANTICS
            if _semantics == LGRAM_RELAXED_FORMAT
            else EXACT_GUIDANCE_SEMANTICS
        ),
        "effective_frontend_options": options,
        "prepared": {
            "raw_bytes": len(prepared),
            "gzip9_bytes": len(gzip.compress(prepared, compresslevel=9, mtime=0))
            if _gzip_diagnostics_enabled()
            else None,
        },
        "prepared_payload_sha256": document["payload_sha256"],
        "prepare_and_export_seconds": time.perf_counter() - start,
        "prepare_limits": prepare_limit_values,
    }
    if fallback_reason is not None:
        result["fallback_reason"] = fallback_reason
    return result


def build_relaxed_llguidance_grammar(*args, **kwargs) -> dict:
    """Build the relaxed mixed-token artifact with explicit prepared semantics."""
    if "_semantics" in kwargs:
        raise TypeError("relaxed wrapper fixes the prepared-grammar semantics")
    kwargs["_semantics"] = LGRAM_RELAXED_FORMAT
    return build_llguidance_grammar(*args, **kwargs)
