"""Prepare, then explicitly run 45 real CPU HTTP character-budget regressions.

This report-only script uses Scheme3 production interfaces, not Scheme3.1.
The prepare action creates immutable Grammar artifacts but never starts vLLM.
The run action starts native/P4/P6 services for character budgets, arbitrary
JSON whitespace, then compact JSON. Every phase uses five source constraints,
the same model weights and greedy sampling. No witness or output ID is forced.
The historical base must remain an ancestor, but the current HEAD may advance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SCHEME3_PROTOTYPE", str(HERE.parents[2] / "prototype"))).resolve()
BASE_COMMIT = "431f482608a354d5ef8f3c494738ec44d4a03f6c"
sys.path[:0] = [str(ROOT / name) for name in ("scripts", "src", "tests")]
PHASES = {"character_budget": {},
          "any_whitespace": {"any_whitespace": True, "separators": None},
          "compact": {"any_whitespace": False, "separators": [",", ":"]}}
VOCAB_SIZE = 248320


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    """Bind adapters, service helpers and native source rather than HEAD alone."""
    paths = list((ROOT / "src/mixed_tokenizer").glob("*.py"))
    paths += [ROOT / "artifacts/t03/vendor/vllm/vllm/v1/structured_output/backend_xgrammar.py"]
    paths += [ROOT / "scripts" / name for name in
              ("run_task02_e2e.py", "run_task03_e2e.py", "benchmark_task03_rule_cache.py")]
    native = ROOT / "artifacts/t03/vendor/xgrammar"
    for name, patterns in (("cpp", ("*.cc", "*.h")), ("include", ("*.h",)),
                           ("python/xgrammar", ("*.py",))):
        for pattern in patterns:
            paths.extend((native / name).rglob(pattern))
    return {str(path): sha(path) for path in sorted(paths)}


def check_checkout():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", BASE_COMMIT, commit], cwd=ROOT)
    if ancestor.returncode:
        raise RuntimeError(f"Current HEAD {commit} is not a descendant of Scheme3 base {BASE_COMMIT}")
    assert __debug__, "Assertions must remain enabled"
    return commit


def prepare(args):
    """Build 30 artifacts without loading model weights or opening a server."""
    import xgrammar  # noqa: F401 -- load the actual library before attestation
    from benchmark_task03_rule_cache import actual_native_library
    from mixed_tokenizer.grammar_build import build_grammar
    from mixed_tokenizer.grammar_options import normalize_frontend_options

    commit = check_checkout()
    whitespace_cases = [case for case in json.loads(args.cases.read_text()) if case["id"].startswith("WS")]
    character_cases = [case for case in json.loads(args.character_cases.read_text()) if case["id"].startswith("CHAR")]
    assert [case["id"] for case in whitespace_cases] == [f"WS{n:02}" for n in range(1, 6)]
    assert [case["id"] for case in character_cases] == [f"CHAR{n:02}" for n in range(1, 6)]
    manifest = json.loads(args.manifest.read_text())
    destination = args.prepared.resolve()
    if destination.exists():
        raise FileExistsError(f"Refuse to overwrite prepared inputs: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    prepared = {"base_commit": BASE_COMMIT, "build_commit": commit,
                "source_manifest": str(args.manifest.resolve()),
                "source_cases": {str(args.cases.resolve()): sha(args.cases),
                                 str(args.character_cases.resolve()): sha(args.character_cases)},
                "source_dir": manifest["source_dir"],
                "native_model": manifest["native_model"], "profiles": manifest["profiles"],
                "build_source_sha256": source_hashes(), "phases": {},
                "build_library": actual_native_library(),
                "status": "PREPARING", "services_started": 0}
    write(destination, prepared)
    for phase, options in PHASES.items():
        cases = character_cases if phase == "character_budget" else whitespace_cases
        phase_info = {"frontend_options": normalize_frontend_options(cases[0]["native_kind"], options),
                      "disable_any_whitespace": not options.get("any_whitespace", True),
                      "cases": cases, "profiles": {}}
        prepared["phases"][phase] = phase_info
        for profile in ("P4", "P6"):
            original = manifest["profiles"][profile]
            tokenizer_dir = Path(original["deployment"]) / "tokenizer"
            grammar_dir = destination.parent / "grammars" / phase / profile
            profile_info = {"grammar_directory": str(grammar_dir), "handles": {}, "builds": {}}
            phase_info["profiles"][profile] = profile_info
            for case in cases:
                built = build_grammar(Path(manifest["source_dir"]), tokenizer_dir / "mixed_tokenizer.json",
                    Path(original["trusted_map"]), tokenizer_dir / "grammar_profile.json",
                    case.get("scheme_kind", case["native_kind"]),
                    case["source"], grammar_dir, frontend_options=options, experimental_unproven=True)
                envelope = json.loads(Path(built["path"]).read_text())
                assert envelope["payload"]["frontend_options"]["options"] == phase_info["frontend_options"]
                assert envelope["payload"].get("experimental_unproven") is True
                profile_info["handles"][case["id"]] = built["handle"]
                profile_info["builds"][case["id"]] = built | {"file_sha256": sha(built["path"])}
                write(destination, prepared)
                print("PREPARED", phase, profile, case["id"], flush=True)
    for profile in ("P4", "P6"):
        for case in whitespace_cases:
            assert prepared["phases"]["any_whitespace"]["profiles"][profile]["handles"][case["id"]] != \
                   prepared["phases"]["compact"]["profiles"][profile]["handles"][case["id"]]
    assert prepared["build_source_sha256"] == source_hashes(), "Source changed during artifact preparation"
    assert prepared["build_library"] == actual_native_library(), "Native library changed during preparation"
    prepared["status"] = "READY_NOT_RUN"
    prepared["artifact_count"] = 30
    write(destination, prepared)
    print("READY_NOT_RUN", destination, flush=True)


class NativeOracle:
    """Independently compile the exact vLLM native request contract."""
    def __init__(self, source_dir, cases, options):
        import xgrammar as xgr
        from transformers import AutoTokenizer
        self.xgr = xgr
        self.tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
        self.vocab_size = VOCAB_SIZE
        self.tokenizer_info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=VOCAB_SIZE)
        self.raw_vocab = self.tokenizer_info.decoded_vocab
        compiler = xgr.GrammarCompiler(self.tokenizer_info, max_threads=1, cache_enabled=False)
        # Deliberately do not use run_task03_e2e.ReplayOracle: it hard-codes compact JSON.
        self.native = {}
        for case in cases:
            kind, source = case["native_kind"], case["source"]
            if kind == "json_schema":
                compiled = compiler.compile_json_schema(json.dumps(source, ensure_ascii=False), **options)
            elif kind == "lark":
                compiled = compiler.compile_lark(source)
            elif kind == "structural_tag":
                compiled = compiler.compile_structural_tag(json.dumps(source, ensure_ascii=False))
            else:
                raise ValueError(f"Unsupported native HTTP case kind: {kind}")
            self.native[case["id"]] = compiled

    def prompt_ids(self, prompt):
        return self.tokenizer.encode(prompt, add_special_tokens=False)


def replay(oracle, case_id, ids, candidate, stops):
    """Compare every meaningful full bitmap and the actual returned token history."""
    import torch
    xgr = oracle.xgr
    left = xgr.GrammarMatcher(oracle.native[case_id], override_stop_tokens=stops)
    right = xgr.GrammarMatcher(candidate, override_stop_tokens=stops)
    a, b = [xgr.allocate_token_bitmask(1, VOCAB_SIZE) for _ in range(2)]
    checkpoints = []
    def masks(position):
        apply_a, apply_b = left.fill_next_token_bitmask(a), right.fill_next_token_bitmask(b)
        assert apply_a == apply_b, (case_id, position, "mask application differs")
        if not apply_a:
            a.fill_(-1)
            b.fill_(-1)
        if not torch.equal(a, b):
            differing = []
            for word in torch.nonzero(a[0] != b[0]).flatten().tolist():
                delta = (int(a[0, word]) ^ int(b[0, word])) & 0xFFFFFFFF
                differing.extend(word * 32 + bit for bit in range(32) if delta & (1 << bit))
                if len(differing) >= 16:
                    break
            raise AssertionError({"case": case_id, "position": position, "kind": "full_mask_diff",
                                  "prefix_ids": ids[:position], "example_different_ids": differing[:16]})
        return {"position": position, "need_apply": apply_a, "mask_sha256": hashlib.sha256(a.numpy().tobytes()).hexdigest()}
    for position, token in enumerate(ids):
        assert not left.is_terminated() and not right.is_terminated()
        point = masks(position)
        assert 0 <= token < VOCAB_SIZE and int(a[0, token // 32]) & (1 << (token % 32))
        assert left.accept_token(token) and right.accept_token(token)
        assert (left.is_completed(), left.is_terminated()) == (right.is_completed(), right.is_terminated())
        point.update(token_id=token, completed=left.is_completed(), terminated=left.is_terminated())
        checkpoints.append(point)
    following = None if left.is_terminated() else masks(len(ids))
    return {"mask_width": VOCAB_SIZE, "full_mask_comparisons": len(checkpoints) + int(following is not None),
            "token_checkpoints": checkpoints, "next_mask": following,
            "completed": left.is_completed(), "terminated": left.is_terminated()}


def semantics(case, raw):
    """Check source membership separately from native/mixed mask equality.

    Python str length counts Unicode code points, not UTF-8 bytes or graphemes.
    These checks intentionally do not read candidate compiler state or byte maps.
    A valid UTF-8 suffix split between tokens is accepted only as an unfinished
    prefix; actual byte-prefix validity still requires successful mask replay.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.reason == "unexpected end of data" and exc.end == len(raw):
            return {"complete_member": False, "prefix_possible": None, "unfinished_utf8": True}
        raise
    if case["native_kind"] in {"lark", "structural_tag"}:
        import regex
        if case["native_kind"] == "lark":
            budget = {"CHAR01": 5, "CHAR02": 3, "CHAR03": 2, "CHAR04": 2}[case["id"]]
            body = "[a-z]" if case["id"] == "CHAR01" else r"[\s\S]"
            pattern = body + "{0," + str(budget) + "}!"
            content = text[:-1] if text.endswith("!") else text
        else:
            format_spec = case["source"]["format"]
            assert format_spec["type"] == "tag" and format_spec["content"]["type"] == "any_text"
            begin, end = format_spec["begin"], format_spec["end"]
            budget = format_spec["content"]["max_chars"]
            pattern = regex.escape(begin) + r"[\s\S]{0," + str(budget) + "}" + regex.escape(end)
            content = text[len(begin):-len(end)] if text.startswith(begin) and text.endswith(end) else None
        matched = regex.fullmatch(pattern, text, partial=True)
        complete = matched is not None and not matched.partial
        return {"complete_member": complete, "prefix_possible": matched is not None,
                "count_unit": "Unicode code point", "max_chars": budget,
                "content_code_points": len(content) if complete else None,
                "content_utf8_bytes": len(content.encode("utf-8")) if complete else None}
    from jsonschema import Draft202012Validator
    try:
        value = json.loads(text)
    except ValueError:
        return {"complete_member": False, "prefix_possible": None, "unfinished_json": True}
    return {"complete_member": Draft202012Validator(case["source"]).is_valid(value), "prefix_possible": None}


def native_constraint(case):
    """Use the real vLLM fields, rather than supplying preaccepted token IDs."""
    kind = case["native_kind"]
    if kind == "lark":
        return {"grammar": case["source"]}
    field = {"json_schema": "json", "structural_tag": "structural_tag"}[kind]
    return {field: json.dumps(case["source"], ensure_ascii=False)}


def self_check(args):
    """Exercise oracle boundary checks only; never compile or launch a service."""
    cases = [case for case in json.loads(args.character_cases.read_text()) if case["id"].startswith("CHAR")]
    assert len(cases) == 5
    for case in cases:
        assert semantics(case, case["witness"].encode("utf-8"))["complete_member"], case["id"]
        assert not semantics(case, case["invalid_witness"].encode("utf-8"))["complete_member"], case["id"]
        assert semantics(case, b"")["prefix_possible"], case["id"]
        assert len(native_constraint(case)) == 1
    assert semantics(cases[2], "🦋".encode("utf-8")[:-1])["unfinished_utf8"]
    assert semantics(cases[3], "x\u0301!".encode("utf-8"))["content_code_points"] == 2
    assert semantics(cases[4], "<summary>OK中</summary>".encode("utf-8"))["content_code_points"] == 3
    print("SELF_CHECK_PASS: five positive/negative contracts, partial UTF-8, combining mark and tag exclusion")


def configure_service(command, disable_any_whitespace):
    command = list(command)
    if "--structured-outputs-config" in command:
        index = command.index("--structured-outputs-config")
        del command[index:index + 2]
    return command + ["--structured-outputs-config", json.dumps({"backend": "xgrammar",
                          "disable_any_whitespace": disable_any_whitespace})]


def run(args):
    """Run explicitly only after the coordinator releases the CPU test window."""
    import xgrammar  # noqa: F401 -- load the actual tested library before attestation
    import run_task03_e2e as legacy
    from benchmark_task03_rule_cache import actual_native_library
    from run_task02_e2e import completion, free_port, request_json, server
    from mixed_tokenizer.build import load_trusted_mapping
    from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
    from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
    from mixed_tokenizer.runtime import MixedTokenizer
    from mixed_tokenizer.service import service_command, service_environment
    from mixed_tokenizer.tiny_model import verify_tiny_model
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    actual = check_checkout()
    prepared = json.loads(args.prepared.read_text())
    assert prepared["status"] == "READY_NOT_RUN"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    bound_sources = source_hashes()
    bound_library = actual_native_library()
    report = {"base_commit": BASE_COMMIT, "tested_commit": actual,
              "prepared_commit": prepared["build_commit"], "script_sha256": sha(__file__),
              "source_sha256": bound_sources, "prepared_sha256": sha(args.prepared),
              "actual_native_library": bound_library,
              "model": verify_tiny_model(Path(prepared["native_model"])),
              "model_or_sampler_mocked": False, "witness_forced": False,
              "max_tokens": 64, "temperature": 0, "ignore_eos": False,
              "context_length": 8192, "async_enabled": False, "MTP_enabled": False,
              "status": "RUNNING", "services": [], "records": [], "comparisons": [], "phase_comparisons": []}
    def persist(): write(output / "summary.json", report)
    persist()
    phase_native = {}
    try:
        assert prepared["build_source_sha256"] == bound_sources, "Source differs from prepared artifacts; rebuild with prepare"
        assert prepared["build_library"] == bound_library, "Native library differs from prepared artifacts; rebuild with prepare"
        for phase in PHASES:
            phase_info = prepared["phases"][phase]
            cases = phase_info["cases"]
            options = phase_info["frontend_options"]
            oracle = NativeOracle(Path(prepared["source_dir"]), cases, options)
            contexts = {}
            for profile in ("P4", "P6"):
                config = prepared["profiles"][profile]
                built = phase_info["profiles"][profile]
                deployment = Path(config["deployment"])
                assert sha(deployment / "model/model.safetensors") == sha(Path(prepared["native_model"]) / "model.safetensors")
                for case in cases:
                    record = built["builds"][case["id"]]
                    assert sha(record["path"]) == record["file_sha256"]
                runtime = MixedTokenizer.from_file(deployment / "tokenizer/mixed_tokenizer.json")
                mapping = load_trusted_mapping(Path(config["trusted_map"]), profile_id=runtime.profile_id,
                    artifact_digest=runtime.artifact_digest, permutation_commitment=runtime.permutation_commitment)
                settings = {"MIXED_GRAMMAR_DIRECTORY": built["grammar_directory"], "MIXED_GRAMMAR_MAX_THREADS": "8",
                    "MIXED_GRAMMAR_RULE_CACHE": "0", "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                    "MIXED_GRAMMAR_CACHE_DIAGNOSTICS": "0", "MIXED_GRAMMAR_EXPERIMENTAL_UNPROVEN": "1"}
                os.environ.update(settings)
                compiler = MixedGrammarCompiler(MixedVllmTokenizer(deployment / "tokenizer"), VOCAB_SIZE)
                frontend = TrustedFrontend(Path(prepared["source_dir"]), mapping, profile_id=runtime.profile_id,
                    artifact_digest=runtime.artifact_digest, permutation_commitment=runtime.permutation_commitment)
                contexts[profile] = {"runtime": runtime, "mapping": mapping, "settings": settings, "frontend": frontend,
                    "candidates": {case["id"]: compiler.compile_handle(built["handles"][case["id"]]) for case in cases}}
            phase_native[phase] = {}
            for mode, profile in (("native", "P4"), ("mixed", "P4"), ("mixed", "P6")):
                context = contexts[profile]
                config = prepared["profiles"][profile]
                built = phase_info["profiles"][profile]
                env = service_environment() | context["settings"]
                port = free_port()
                if mode == "native":
                    env["MIXED_GRAMMAR_REFERENCE"] = "1"
                    command = legacy._native_command(prepared["native_model"], port)
                    command[command.index("--max-model-len") + 1] = "8192"
                else:
                    env.pop("MIXED_GRAMMAR_REFERENCE", None)
                    command = service_command(Path(config["deployment"]), port, max_model_len=8192,
                                              max_num_batched_tokens=512, max_num_seqs=4)
                command = configure_service(command, phase_info["disable_any_whitespace"])
                log = output / f"{phase}-{mode}-{profile}.log"
                service_record = {"phase": phase, "mode": mode, "profile": profile if mode == "mixed" else None,
                                  "frontend_options": options, "command": command, "environment": context["settings"], "log": str(log),
                                  "compiler_policy": {"threads": 1 if mode == "native" else 8, "rule_cache_enabled": False,
                                      "basis": "native approved reference mode" if mode == "native" else "mixed runtime settings"}}
                report["services"].append(service_record)
                persist()
                print("START", phase, mode, profile, flush=True)
                with server(command, env, log) as (url, pid):
                    service_record["pid"] = pid
                    service_record["models"] = request_json(url, "/v1/models")
                    assert service_record["models"]["data"][0]["max_model_len"] == 8192
                    for case in cases:
                        # Identical across phases and profiles; this is a prompt, not an output template.
                        prompt = "Return a result conforming to the supplied constraint. Case " + case["id"] + "."
                        submitted = prompt if mode == "native" else serialize_envelope(context["frontend"].prepare_text(prompt))
                        constraint = native_constraint(case) if mode == "native" else \
                                     {"serialized_grammar_handle": built["handles"][case["id"]]}
                        result = completion(url, submitted, max_tokens=64, temperature=0, top_p=1.0, seed=20261116,
                            ignore_eos=False, return_token_ids=True, skip_special_tokens=False, structured_outputs=constraint)
                        # Persist the untouched response before any comparison. A
                        # failure must not erase the actual generated token history.
                        record = {"phase": phase, "id": case["id"], "scenario": case["scenario"], "mode": mode,
                            "profile": profile if mode == "mixed" else None, "prompt": prompt,
                            "request_constraint": constraint, "response": result, "status": "VERIFYING"}
                        report["records"].append(record)
                        persist()
                        assert result["prompt_ids"] == oracle.prompt_ids(prompt), "actual input IDs differ"
                        result["request_payload"] = {"ignore_eos": False}
                        restored = legacy._restoration(result, context["runtime"], context["mapping"], oracle, mixed=mode == "mixed")
                        traces = {p: replay(oracle, case["id"], result["ids"], contexts[p]["candidates"][case["id"]],
                                            contexts[p]["runtime"].control_ids["generation_eos"])
                                  for p in (("P4", "P6") if mode == "native" else (profile,))}
                        membership = semantics(case, bytes.fromhex(restored["original_bytes_hex"]))
                        if result["finish_reason"] == "stop":
                            assert all(t["completed"] and t["terminated"] for t in traces.values())
                            assert membership["complete_member"], (case["id"], membership)
                            status = "SCHEMA_SUCCESS"
                        else:
                            assert result["finish_reason"] == "length"
                            assert membership["prefix_possible"] is not False, (case["id"], membership)
                            status = "VALID_PREFIX_TRUNCATED"
                        record.update(restoration=restored, replay=traces, semantic=membership, status=status)
                        persist()
                        comparable = {"ids": result["ids"], "bytes": restored["original_bytes_hex"], "finish_reason": result["finish_reason"]}
                        if mode == "native":
                            phase_native[phase][case["id"]] = comparable
                        else:
                            equal = comparable == phase_native[phase][case["id"]]
                            report["comparisons"].append({"phase": phase, "id": case["id"], "profile": profile, "greedy_outputs_equal": equal})
                            assert equal, (phase, case["id"], profile, "greedy output mismatch")
                        print(phase, mode, profile, case["id"], status, len(result["ids"]), flush=True)
                        persist()
        for case in prepared["phases"]["any_whitespace"]["cases"]:
            report["phase_comparisons"].append({"id": case["id"],
                "same_native_output_across_options": phase_native["any_whitespace"][case["id"]] == phase_native["compact"][case["id"]],
                "note": "Different output across different whitespace languages is allowed; only same-option native/mixed equality is required."})
        assert len(report["records"]) == 45 and len(report["comparisons"]) == 30
        assert bound_sources == source_hashes(), "Source changed during HTTP experiment"
        assert bound_library == actual_native_library(), "Native library changed during HTTP experiment"
        report["counts"] = {phase: dict(Counter(r["status"] for r in report["records"] if r["phase"] == phase)) for phase in PHASES}
        report["full_mask_comparisons"] = sum(t["full_mask_comparisons"] for r in report["records"] for t in r["replay"].values())
        report["status"] = "PASS"
    except BaseException as exc:
        report["status"] = "FAIL"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        persist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "self-check"), help="prepare and self-check never launch a server; run requires an available CPU window")
    parser.add_argument("--cases", type=Path, default=HERE.parent / "scheme3_coverage/cases.json")
    parser.add_argument("--character-cases", type=Path, default=HERE.parent / "scheme3_coverage/supplementary_cases.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/t04c/inputs-v2/manifest.json")
    parser.add_argument("--prepared", type=Path, default=HERE / "http-prepared/inputs.json")
    parser.add_argument("--output", type=Path, default=HERE / "http-results")
    args = parser.parse_args()
    {"prepare": prepare, "run": run, "self-check": self_check}[args.action](args)


if __name__ == "__main__":
    main()
