#!/usr/bin/env python3
"""Build isolated P4/P6 service inputs and the reproducible T03 E2E manifest.

P4/P6 are PUBLIC S3 test permutations, not production secrets. Original assets,
maps and report dumps stay in trusted subdirectories; each service gets only
its own deployment and registered mixed Grammar artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from task03_fixtures import grammar_fixture, test_permutation

from mixed_tokenizer.build import build_bundle
from mixed_tokenizer.codec import canonical_json, load_json
from mixed_tokenizer.grammar_build import build_grammar, build_profile
from mixed_tokenizer.service import build_service_bundle


def prepare(source_dir: Path, model: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    cases = []
    for name in ("F05", "F07", "F11", "F12", "F01"):
        fixture = grammar_fixture(name)
        prompts = [
            f"请按照指定格式输出结果。案例 {name}，输入：运行测试并报告结果。",
            f"Return a result conforming to the supplied constraint. Case {name}.",
            f"约束输出验证 {name}：测试路径 tests/unit.py，状态 success。",
        ]
        cases.append(
            {
                "fixture": name,
                "source_kind": fixture["format"],
                "source": fixture["source"],
                "handles": {},
                "prompts": prompts if name != "F01" else prompts[:1],
            }
        )
    manifest = {
        "source_dir": str(source_dir.resolve()),
        "native_model": str(model.resolve()),
        "profiles": {},
        "cases": cases,
        "unconstrained_prompts": [
            "Hello world",
            "请输出测试结果",
            "é 中 😀",
            "tests/unit.py\nstatus:",
        ],
        "max_tokens": 128,
    }
    measurements = {}
    for profile_id in ("P4", "P6"):
        directory = output / profile_id
        directory.mkdir(exist_ok=True)
        bundle = directory / "trusted-bundle"
        if not bundle.exists():
            build_bundle(source_dir, bundle, permutation=test_permutation(profile_id))
        artifact = bundle / "runtime/mixed_tokenizer.json"
        mapping = bundle / "trusted/byte_permutation.json"
        deployment = directory / "service"
        if not deployment.exists():
            build_service_bundle(model, artifact, deployment)
        profile_path = deployment / "tokenizer/grammar_profile.json"
        profile_evidence = directory / "trusted-profile-measurements.json"
        if not profile_path.exists():
            evidence = build_profile(
                source_dir, artifact, mapping, deployment / "tokenizer"
            )
            profile_evidence.write_bytes(canonical_json(evidence))
        measurements[profile_id] = {
            "profile": load_json(profile_evidence),
            "grammars": {},
        }
        grammar_directory = directory / "grammars"
        diagnostic = None
        for name in ("F05", "F07", "F11", "F12", "F01", "F13"):
            fixture = grammar_fixture(name)
            dumps = directory / "trusted-dumps" / name
            evidence_path = dumps / "measurements.json"
            if evidence_path.exists():
                evidence = load_json(evidence_path)
                if not Path(evidence["path"]).is_file():
                    raise ValueError("missing previously prepared immutable grammar")
            else:
                evidence = build_grammar(
                    source_dir,
                    artifact,
                    mapping,
                    profile_path,
                    fixture["format"],
                    fixture["source"],
                    grammar_directory,
                    dumps_dir=dumps,
                    diagnostic_only=name == "F13",
                )
            measurements[profile_id]["grammars"][name] = evidence
            if name == "F13":
                diagnostic = evidence["handle"]
            else:
                next(case for case in cases if case["fixture"] == name)["handles"][
                    profile_id
                ] = evidence["handle"]
            print(
                f"prepared {profile_id}/{name}: {evidence['envelope']['raw_bytes']} bytes",
                flush=True,
            )
        manifest["profiles"][profile_id] = {
            "deployment": str(deployment.resolve()),
            "grammar_directory": str(grammar_directory.resolve()),
            "trusted_map": str(mapping.resolve()),
            "diagnostic_handle": diagnostic,
        }
    (output / "e2e-manifest.json").write_bytes(canonical_json(manifest))
    (output / "artifact-measurements.json").write_bytes(canonical_json(measurements))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source_dir, args.model, args.output)
    print(json.dumps({"manifest": str((args.output / "e2e-manifest.json").resolve())}))


if __name__ == "__main__":
    main()
