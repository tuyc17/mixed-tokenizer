"""Trusted scheme-3 frontend and byte-Grammar artifact builder.

Only this offline module reads the original tokenizer, schema and permutation.
The service imports grammar_runtime instead. A profile is shared by all schemas;
each schema artifact carries optimized byte IR and a native query plan, never a
reference CompiledGrammar or its token masks. The candidate builds those itself.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import tempfile
import time
from pathlib import Path

from .build import load_trusted_mapping
from .codec import canonical_json, digest_json, load_json, require_keys
from .grammar_ir import (
    COMPILE_OPTIONS,
    GRAMMAR_FORMAT,
    PROFILE_FORMAT,
    SERIALIZER_VERSION,
    XGRAMMAR_COMMIT,
    layout_digest,
    translate_compilation_plan,
    translate_optimized_grammar,
    translate_tokenizer_info,
)
from .reference import load_reference
from .runtime import MixedTokenizer


def _write_new(path: Path, value: dict) -> None:
    """Publish a complete immutable file, and refuse an accidental replacement.

    link() is an atomic create-if-absent on the destination filesystem. A failed
    process can leave a hidden temporary file, but never a ready partial JSON.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".grammar-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(canonical_json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


def _trusted_context(source_dir: Path, artifact: Path, trusted_map: Path):
    """Bind original assets and the private mapping to the T01 artifact."""
    import xgrammar as xgr
    from transformers import AutoTokenizer

    reference = load_reference(source_dir)
    mixed = MixedTokenizer.from_file(artifact)
    if mixed.model_vocab_size != reference.vocab_size:
        raise ValueError("model vocabulary width differs from the source")
    permutation = load_trusted_mapping(
        trusted_map,
        profile_id=mixed.profile_id,
        artifact_digest=mixed.artifact_digest,
        permutation_commitment=mixed.permutation_commitment,
    )
    tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
    info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=reference.vocab_size
    )
    original_info = json.loads(info.serialize_json())
    translated_info = translate_tokenizer_info(original_info, permutation)
    # Check every actual ID, including added/control tokens. Padding is a native
    # classification, not a text token; it stays excluded by TokenizerInfo.
    for token_id, text in enumerate(translated_info["decoded_vocab"]):
        if token_id in mixed.vocab_bytes and text.encode(
            "latin-1"
        ) != mixed.token_bytes(token_id):
            raise ValueError(f"mixed TokenizerInfo byte mismatch at ID {token_id}")
    return xgr, mixed, permutation, info, translated_info


def build_profile(
    source_dir: Path, artifact: Path, trusted_map: Path, tokenizer_dir: Path
) -> dict:
    """Write the frozen vocabulary layout next to the deployed mixed tokenizer."""
    from .deployment import load_deployment

    _, mixed, _, _, info = _trusted_context(source_dir, artifact, trusted_map)
    deployment, _ = load_deployment(tokenizer_dir)
    if deployment["artifact_sha256"] != mixed.artifact_digest:
        raise ValueError("profile target uses a different tokenizer artifact")
    payload = {
        "format": PROFILE_FORMAT,
        "backend_commit": XGRAMMAR_COMMIT,
        "serializer_version": SERIALIZER_VERSION,
        "profile_id": mixed.profile_id,
        "tokenizer_artifact_sha256": mixed.artifact_digest,
        "tokenizer_layout_digest": layout_digest(info),
        "tokenizer_info": info,
        "compile_options": dict(COMPILE_OPTIONS),
        "model_vocab_size": mixed.model_vocab_size,
    }
    envelope = {"payload": payload, "sha256": digest_json(payload)}
    path = Path(tokenizer_dir) / "grammar_profile.json"
    _write_new(path, envelope)
    return {
        "profile_path": str(path.resolve()),
        "sha256": envelope["sha256"],
        **size_record(envelope),
    }


def source_grammar(kind: str, source: str | dict):
    """Use the fixed native semantic frontend; never permute schema syntax."""
    import xgrammar as xgr

    if kind == "regex":
        from vllm.v1.structured_output.utils import compile_regex_with_timeout

        if "\x00" in source:
            raise ValueError("regex contains an explicit NUL character")
        return compile_regex_with_timeout(
            lambda pattern: xgr.Grammar.from_regex(pattern, print_converted_ebnf=False),
            source,
        )
    if kind == "ebnf":
        return xgr.Grammar.from_ebnf(source)
    if kind != "json_schema":
        raise ValueError("unsupported schema kind")
    return xgr.Grammar.from_json_schema(
        json.dumps(source, ensure_ascii=False) if isinstance(source, dict) else source,
        any_whitespace=False,
        indent=None,
        separators=(",", ":"),
        strict_mode=True,
        max_whitespace_cnt=None,
        print_converted_ebnf=False,
        any_order=False,
    )


def validate_source_schema(kind: str, source: str | dict) -> None:
    """Reject a known frontend loss before it disappears from optimized IR.

    XGrammar 0.2.8 ignores minLength/maxLength when pattern is present (F15).
    Byte relabeling cannot reconstruct an omitted semantic constraint. Walk
    actual schema positions only: an enum value or property *name* containing
    these strings is data, not a schema keyword combination.
    """
    if kind != "json_schema":
        return
    from vllm.sampling_params import check_json_nesting
    from vllm.v1.structured_output.backend_xgrammar import (
        has_xgrammar_unsupported_json_features,
    )

    # The new offline route bypasses the HTTP validator. Retain its native
    # admission predicate, rather than admitting silently ignored uniqueItems,
    # multipleOf, multi-branch allOf or unsupported property-name combinations.
    check_json_nesting(source)
    document = json.loads(source) if isinstance(source, str) else source
    if has_xgrammar_unsupported_json_features(document):
        raise ValueError(
            "schema contains features rejected by native vLLM XGrammar validation"
        )
    stack = [document]
    single = {
        "items",
        "additionalProperties",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "propertyNames",
        "unevaluatedProperties",
        "unevaluatedItems",
    }
    arrays = {"allOf", "anyOf", "oneOf", "prefixItems"}
    maps = {
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    }
    while stack:
        node = stack.pop()
        if isinstance(node, bool):
            continue
        if not isinstance(node, dict):
            raise TypeError("invalid JSON Schema node")
        # Also reject the lossy pattern/format combination when the schema
        # omits an explicit type; native's predicate is type-conditional.
        if ({"pattern", "format"} & node.keys()) and (
            {"minLength", "maxLength"} & node.keys()
        ):
            raise ValueError(
                "F15: native pattern plus length constraints are not jointly enforced"
            )
        stack.extend(node[key] for key in single & node.keys())
        for key in arrays & node.keys():
            if not isinstance(node[key], list):
                raise TypeError("invalid JSON Schema keyword array")
            stack.extend(node[key])
        for key in maps & node.keys():
            if not isinstance(node[key], dict):
                raise TypeError("invalid JSON Schema keyword map")
            stack.extend(node[key].values())


def size_record(value: object) -> dict:
    raw = canonical_json(value)
    return {
        "raw_bytes": len(raw),
        "gzip9_bytes": len(gzip.compress(raw, compresslevel=9, mtime=0)),
    }


def build_grammar(
    source_dir: Path,
    artifact: Path,
    trusted_map: Path,
    profile: Path,
    kind: str,
    source: str | dict,
    output_dir: Path,
    *,
    dumps_dir: Path | None = None,
    diagnostic_only: bool = False,
) -> dict:
    """Produce a bound, sanitized byte artifact for native cache reconstruction.

    diagnostic_only is an offline test capability, never a service flag. The
    online loader rejects that marker unconditionally, even for a valid hash.
    """
    from .grammar_gate import semantic_gate

    start = time.perf_counter()
    if not diagnostic_only:
        validate_source_schema(kind, source)
    xgr, mixed, permutation, original_info, mixed_info = _trusted_context(
        source_dir, artifact, trusted_map
    )
    envelope = require_keys(
        load_json(profile), {"payload", "sha256"}, "profile envelope"
    )
    payload = envelope["payload"]
    if envelope["sha256"] != digest_json(payload):
        raise ValueError("profile checksum mismatch")
    if (
        payload["profile_id"] != mixed.profile_id
        or payload["tokenizer_artifact_sha256"] != mixed.artifact_digest
        or payload["tokenizer_info"] != mixed_info
        or payload["compile_options"] != COMPILE_OPTIONS
        or payload["backend_commit"] != XGRAMMAR_COMMIT
        or payload["serializer_version"] != SERIALIZER_VERSION
    ):
        raise ValueError("grammar build/profile binding mismatch")
    compiler = xgr.GrammarCompiler(original_info, **COMPILE_OPTIONS)
    prepared = json.loads(compiler.prepare_byte_grammar(source_grammar(kind, source)))
    original_grammar = json.loads(prepared["grammar_json"])
    original_plan = json.loads(prepared["plan_json"])
    if not diagnostic_only:
        semantic_gate(original_grammar)
    grammar = translate_optimized_grammar(original_grammar, permutation)
    plan = translate_compilation_plan(original_plan, permutation)
    grammar_payload = {
        "format": GRAMMAR_FORMAT,
        "backend_commit": XGRAMMAR_COMMIT,
        "serializer_version": SERIALIZER_VERSION,
        "profile_id": mixed.profile_id,
        "profile_sha256": envelope["sha256"],
        "tokenizer_layout_digest": layout_digest(mixed_info),
        "compile_options_digest": digest_json(COMPILE_OPTIONS),
        "grammar_json": grammar,
        "plan_json": plan,
        "capability_manifest": {
            "mode": "fsm-r3-strict-v1",
            "semantic_gate": "diagnostic-only" if diagnostic_only else "passed",
            "max_threads": 1,
            "cache_enabled": False,
        },
    }
    digest = digest_json(grammar_payload)
    artifact_envelope = {"payload": grammar_payload, "sha256": digest}
    handle = "mgram_" + digest
    artifact_path = Path(output_dir) / (handle + ".json")
    # Idempotent regeneration may encounter the same immutable content. Verify
    # the entire object; never overwrite an artifact already used by a request.
    if artifact_path.exists():
        if load_json(artifact_path) != artifact_envelope:
            raise ValueError("existing grammar handle has different content")
    else:
        _write_new(artifact_path, artifact_envelope)
    result = {
        "handle": handle,
        "path": str(artifact_path.resolve()),
        "diagnostic_only": diagnostic_only,
        "grammar": size_record(grammar),
        "plan": size_record(plan),
        "envelope": size_record(artifact_envelope),
        "prepare_and_export_seconds": time.perf_counter() - start,
    }
    if dumps_dir is not None:
        # Trusted report evidence is intentionally outside the online directory.
        _write_new(
            Path(dumps_dir) / "original_optimized_grammar.json", original_grammar
        )
        _write_new(Path(dumps_dir) / "mixed_optimized_grammar.json", grammar)
        _write_new(Path(dumps_dir) / "original_compilation_plan.json", original_plan)
        _write_new(Path(dumps_dir) / "mixed_compilation_plan.json", plan)
        _write_new(Path(dumps_dir) / "measurements.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("profile", "grammar"):
        sub = commands.add_parser(name)
        sub.add_argument("--source-dir", type=Path, required=True)
        sub.add_argument("--artifact", type=Path, required=True)
        sub.add_argument("--trusted-map", type=Path, required=True)
        if name == "profile":
            sub.add_argument("--tokenizer-dir", type=Path, required=True)
        else:
            sub.add_argument("--profile", type=Path, required=True)
            sub.add_argument(
                "--kind", choices=("regex", "ebnf", "json_schema"), required=True
            )
            sub.add_argument("--source-file", type=Path, required=True)
            sub.add_argument("--output-dir", type=Path, required=True)
            sub.add_argument("--dumps-dir", type=Path)
            sub.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()
    common = (args.source_dir, args.artifact, args.trusted_map)
    if args.command == "profile":
        result = build_profile(*common, args.tokenizer_dir)
    else:
        source = args.source_file.read_text(encoding="utf-8")
        if args.kind == "json_schema":
            source = json.loads(source)
        result = build_grammar(
            *common,
            args.profile,
            args.kind,
            source,
            args.output_dir,
            dumps_dir=args.dumps_dir,
            diagnostic_only=args.diagnostic_only,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
