"""Build and verify a Stage-4 deployment-only distribution bundle."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
from pathlib import Path

import xgrammar as xgr

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 248320


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest_entries(root):
    entries = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(
                f"distribution contains a symlink: {path.relative_to(root)}"
            )
        relative = path.relative_to(root).as_posix()
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"distribution contains a non-regular file: {relative}")
        if relative == "manifest.json":
            continue
        entries.append(
            {
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
        )
    return entries


def verify_manifest(root, manifest):
    expected = {
        entry["path"]: (entry["bytes"], entry["sha256"]) for entry in manifest["files"]
    }
    actual = {
        entry["path"]: (entry["bytes"], entry["sha256"])
        for entry in manifest_entries(root)
    }
    if actual != expected:
        raise ValueError("distribution manifest mismatch")


def main():
    if not __debug__:
        raise RuntimeError("Stage-4 distribution evidence requires assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--functional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    functional_path = args.functional.resolve()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("distribution output must be empty")
    output.mkdir(parents=True, exist_ok=True)
    functional = json.loads(functional_path.read_text())
    if not (
        functional.get("status") == "PASS"
        and functional.get("validation_scope") == "all"
        and functional.get("matrix_scope") == "non-destructive-functional"
        and functional.get("complete_non_destructive_matrix") is True
        and functional.get("destructive_enginecore_included") is False
        and functional.get("resource_cleanup_gate_open") is False
    ):
        raise ValueError(
            "distribution requires a complete Stage-4 all-matrix PASS "
            "of the non-destructive scope with clean resource cleanup"
        )
    release = output / "release"
    shutil.copytree(
        ROOT / "artifacts/t03/e2e/P6/service/tokenizer", release / "tokenizer"
    )
    (release / "grammars").mkdir()
    selected = {}
    for case in ("mgram_regex", "lgram_number", "lgram_structural"):
        built = functional["builds"][case]
        source = Path(built["path"])
        expected = "mgram_" if built["backend"] == "xgrammar" else "lgram_"
        if not built["handle"].startswith(expected):
            raise ValueError("selected handle/backend mismatch")
        if source.name != built["handle"] + ".json":
            raise ValueError("selected artifact filename does not match its handle")
        destination = release / "grammars" / source.name
        shutil.copyfile(source, destination)
        if digest(source) != digest(destination):
            raise ValueError("selected artifact copy digest mismatch")
        selected[case] = {
            "backend": built["backend"],
            "handle": built["handle"],
            "prepared_sha256": digest(destination),
            "prepared_bytes": destination.stat().st_size,
        }
    manifest = {
        "format": "scheme3-stage4-deployment-v1",
        "authentication": "requires-authenticated-distribution-channel",
        "sha256_role": "integrity-and-binding-not-provenance",
        "selected": selected,
        "files": [],
    }
    manifest["files"] = manifest_entries(release)
    (release / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_manifest(release, manifest)
    (release / "CHANNEL-REQUIREMENTS.md").write_text(
        "# Trusted distribution requirement\n\n"
        "SHA-256 binds the exact mixed and prepared bytes; it does not authenticate "
        "their origin. Distribute this manifest and all referenced files over an "
        "authenticated channel and verify the manifest before deployment.\n"
    )
    manifest["files"] = manifest_entries(release)
    (release / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    verify_manifest(release, manifest)

    report = {
        "task": "SCHEME3_STAGE4_DISTRIBUTION",
        "status": "RUNNING",
        "functional_source": str(functional_path),
        "functional_source_sha256": digest(functional_path),
        "driver_sha256": digest(Path(__file__)),
        "release": str(release),
        "selected": selected,
        "authenticated_channel_established_by_test": False,
        "authenticated_channel_required": True,
        "source_resource_cleanup_gate_open": functional["resource_cleanup_gate_open"],
        "production_rollout_approval": False,
        "privacy_probe_hits": [],
        "acceptance": [],
    }
    old_directory = os.environ.get("MIXED_GRAMMAR_DIRECTORY")
    old_debug = os.environ.get("MIXED_GRAMMAR_DEBUG_VALIDATION")
    try:
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(release / "grammars")
        os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = "0"
        adapter = MixedVllmTokenizer(release / "tokenizer")
        runtime = MixedTokenizer.from_file(release / "tokenizer/mixed_tokenizer.json")
        bundle = ROOT / "artifacts/t03/e2e/P6"
        mapping = load_trusted_mapping(
            bundle / "trusted-bundle/trusted/byte_permutation.json",
            profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest,
            permutation_commitment=runtime.permutation_commitment,
        )
        documents = {
            "mgram_regex": "abd",
            "lgram_number": "1.25",
            "lgram_structural": '<tool>{"value":1}</tool>',
        }
        for case, text in documents.items():
            ids = runtime.encode_segment(text.encode().translate(mapping.table))
            handle = selected[case]["handle"]
            if handle.startswith("mgram_"):
                compiler = MixedGrammarCompiler(adapter, VOCAB_SIZE)
                compiled = compiler.compile_handle(handle)
                matcher = xgr.GrammarMatcher(compiled)
                accepted = all(matcher.accept_token(token) for token in ids)
                accepting = accepted and matcher.is_completed()
            else:
                compiler = MixedLLGuidanceCompiler(adapter, VOCAB_SIZE)
                matcher = compiler.create_matcher(handle)
                accepted = matcher.consume_tokens(list(ids))
                accepting = bool(accepted) and matcher.is_accepting()
            if not accepting:
                raise ValueError(f"release matcher rejected controlled history: {case}")
            report["acceptance"].append(
                {"case": case, "token_count": len(ids), "accepting": True}
            )
            verify_manifest(release, manifest)

        native_source = ROOT / "artifacts/t03/source-qwen38-27b/tokenizer.json"
        native_bytes = native_source.read_bytes()
        mapping_json = json.loads(
            (bundle / "trusted-bundle/trusted/byte_permutation.json").read_text()
        )
        permutation = base64.b64decode(mapping_json["table_base64"], validate=True)
        for path in release.rglob("*"):
            relative = str(path.relative_to(release))
            if path.is_symlink():
                raise ValueError(f"release contains a symlink: {relative}")
            lowered = relative.lower()
            if any(
                marker in lowered
                for marker in (
                    "byte_permutation",
                    "source-qwen38-27b",
                    "trusted-bundle",
                )
            ):
                raise ValueError(
                    f"release path exposes trusted source metadata: {relative}"
                )
            if not path.is_file():
                continue
            data = path.read_bytes()
            if data == native_bytes or b"source-qwen38-27b" in data:
                raise ValueError(
                    f"release exposes trusted native source data: {relative}"
                )
            if path.name != "mixed_tokenizer.json" and native_bytes in data:
                raise ValueError(f"release embeds native tokenizer bytes: {relative}")
            if permutation in data:
                raise ValueError(f"release embeds the permutation table: {relative}")
        number_prepared = (
            release / "grammars" / (selected["lgram_number"]["handle"] + ".json")
        ).read_bytes()
        if b'"multipleOf"' in number_prepared:
            raise ValueError(
                "prepared number grammar exposes original schema vocabulary"
            )
        original_number_schema = b'{"type":"number","multipleOf":0.25}'
        if original_number_schema in number_prepared:
            raise ValueError("prepared number grammar embeds the original schema")
        structural_prepared = (
            release / "grammars" / (selected["lgram_structural"]["handle"] + ".json")
        ).read_bytes()
        original_structural_schema = json.dumps(
            {
                "triggers": ["<tool>"],
                "structures": [
                    {
                        "begin": "<tool>",
                        "schema": {
                            "type": "object",
                            "properties": {"value": {"type": "integer"}},
                            "required": ["value"],
                            "additionalProperties": False,
                        },
                        "end": "</tool>",
                    }
                ],
            },
            separators=(",", ":"),
        ).encode()
        if original_structural_schema in structural_prepared:
            raise ValueError("prepared StructTag embeds the original schema envelope")

        report["tampered_manifest_rejected"] = []
        for case, selected_case in selected.items():
            tampered_release = output / "manifest-tamper" / case
            shutil.copytree(release, tampered_release)
            relative = Path("grammars") / (selected_case["handle"] + ".json")
            tampered_file = tampered_release / relative
            changed_manifest_bytes = bytearray(tampered_file.read_bytes())
            changed_manifest_bytes[-1] ^= 1
            tampered_file.write_bytes(changed_manifest_bytes)
            try:
                verify_manifest(tampered_release, manifest)
            except ValueError:
                report["tampered_manifest_rejected"].append(case)
            else:
                raise AssertionError(f"manifest accepted tampered grammar: {case}")

        tamper = output / "tamper/grammars"
        tamper.mkdir(parents=True)
        handle = selected["lgram_number"]["handle"]
        original = (release / "grammars" / (handle + ".json")).read_bytes()
        # Trailing JSON whitespace preserves valid syntax but changes the exact
        # prepared bytes and therefore must fail the lgram handle digest.
        changed = original + b"\n"
        tampered_path = tamper / (handle + ".json")
        tampered_path.write_bytes(changed)
        json.loads(tampered_path.read_text())
        tampered_digest = digest(tampered_path)
        if tampered_digest == handle.removeprefix("lgram_"):
            raise AssertionError("tamper did not change the prepared-byte digest")
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(tamper)
        # Initialize a new adapter/registry only after switching roots. Any
        # constructor failure escapes; the caught ValueError below is therefore
        # from create_matcher's prepared read/verification, not rebinding.
        tamper_adapter = MixedVllmTokenizer(release / "tokenizer")
        tamper_compiler = MixedLLGuidanceCompiler(tamper_adapter, VOCAB_SIZE)
        try:
            tamper_compiler.create_matcher(handle)
        except ValueError:
            report["tampered_prepared_rejected"] = True
            report["tampered_prepared_evidence"] = {
                "case": "lgram_number",
                "mutation": "valid-json-trailing-newline",
                "fresh_adapter_initialized_at_tamper_root": True,
                "compiler_initialized_at_tamper_root": True,
                "original_sha256": handle.removeprefix("lgram_"),
                "tampered_sha256": tampered_digest,
                "rejection_type": "ValueError",
            }
        else:
            raise AssertionError("tampered prepared bytes were accepted")
        os.environ["MIXED_GRAMMAR_DIRECTORY"] = str(release / "grammars")
        verify_manifest(release, manifest)
        report["status"] = "PASS"
    except Exception as exc:
        report["status"] = "FAIL"
        report["error_type"] = type(exc).__name__
        raise
    finally:
        if old_directory is None:
            os.environ.pop("MIXED_GRAMMAR_DIRECTORY", None)
        else:
            os.environ["MIXED_GRAMMAR_DIRECTORY"] = old_directory
        if old_debug is None:
            os.environ.pop("MIXED_GRAMMAR_DEBUG_VALIDATION", None)
        else:
            os.environ["MIXED_GRAMMAR_DEBUG_VALIDATION"] = old_debug
        (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": "PASS", "report": str(output / "results.json")}))


if __name__ == "__main__":
    main()
