"""Prepare isolated T04-C constraints without changing approved T03/T04-A assets."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.grammar_build import build_grammar


def prepare(manifest_path: Path, output: Path) -> dict:
    import xgrammar as xgr
    from transformers import AutoTokenizer

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = json.loads(manifest_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        source["source_dir"], local_files_only=True
    )
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=248320)
    # Prove the lower bound from every actual vocabulary entry, not from an
    # assumed relation between string length and generated token count.
    digit_tokens = [
        (tid, len(raw))
        for tid, raw in enumerate(info.decoded_vocab)
        if raw and set(raw) == {ord("0")}
    ]
    maximum = max(length for _, length in digit_tokens)
    minimum_bytes = maximum * 1000 + 1
    added = [
        (
            "W01",
            "json_schema",
            {
                "type": "object",
                "properties": {
                    "tool": {"enum": ["read_file", "run_tests"]},
                    "approved": {"type": "boolean"},
                },
                "required": ["tool", "approved"],
                "additionalProperties": False,
            },
        ),
        ("W02", "regex", r"(read_file|run_tests):(ok|error)"),
        (
            "W03",
            "json_schema",
            {
                "type": "object",
                "properties": {
                    "result": {"enum": ["通过", "失败"]},
                    "retry": {"enum": [0, 1]},
                },
                "required": ["result", "retry"],
                "additionalProperties": False,
            },
        ),
        ("W04", "regex", r"tests/(unit|integration)\.py:(PASS|FAIL)"),
        ("LONG", "regex", "0{" + str(minimum_bytes) + "}"),
        ("SHORT", "regex", "0{3}"),
    ]
    cases = [dict(case, handles=dict(case["handles"])) for case in source["cases"]]
    cases += [
        {
            "fixture": name,
            "source_kind": kind,
            "source": constraint,
            "handles": {},
            "prompts": ["Return the constrained tool result."],
        }
        for name, kind, constraint in added
    ]
    profiles = {}
    measurements = {}
    for profile, original in source["profiles"].items():
        target = output / profile
        target.mkdir()
        grammar_dir = target / "grammars"
        shutil.copytree(original["grammar_directory"], grammar_dir)
        profiles[profile] = original | {"grammar_directory": str(grammar_dir)}
        deployment = Path(original["deployment"])
        for name, kind, constraint in added:
            measured = build_grammar(
                Path(source["source_dir"]),
                deployment / "tokenizer/mixed_tokenizer.json",
                Path(original["trusted_map"]),
                deployment / "tokenizer/grammar_profile.json",
                kind,
                constraint,
                grammar_dir,
                dumps_dir=target / "trusted-dumps" / name,
            )
            next(case for case in cases if case["fixture"] == name)["handles"][
                profile
            ] = measured["handle"]
            measurements[f"{profile}/{name}"] = measured
            print(
                f"PREPARED {profile}/{name}: {measured['envelope']['raw_bytes']} bytes",
                flush=True,
            )
    result = {
        "source_dir": source["source_dir"],
        "native_model": source["native_model"],
        "profiles": profiles,
        "cases": cases,
        "unconstrained_prompts": source["unconstrained_prompts"],
        "long_decode_proof": {
            "repeat_byte": 48,
            "matching_token_ids_and_lengths": digit_tokens,
            "maximum_bytes_per_token": maximum,
            "minimum_accepted_bytes": minimum_bytes,
            "minimum_nonempty_output_tokens": (minimum_bytes + maximum - 1) // maximum,
            "target_actual_decode_tokens": 1000,
            "vocabulary_entries_examined": len(info.decoded_vocab),
        },
    }
    # JSON Schema property declaration order affects the pinned backend when
    # any_order=False. Keep the exact preparation order for the native oracle;
    # sorting manifest keys would accidentally change only the reference path.
    (output / "manifest.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    (output / "measurements.json").write_bytes(canonical_json(measurements))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=ROOT / "artifacts/t04a/e2e-run2/inputs.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source_manifest, args.output)
