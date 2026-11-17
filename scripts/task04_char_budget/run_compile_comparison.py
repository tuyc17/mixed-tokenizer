"""Post-fix isolated compilation of the unchanged 85-case coverage corpus.

Every candidate is built through the experimental artifact producer and actual
runtime importer. The native final cache is never an input to either. Defaults
are frozen by an explicit frontend-options document, then used on both sides.
No HTTP/model services are started. Run only after the experimental APIs and
native shared library have been finalized by the implementation owner.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("SCHEME3_PROTOTYPE", str(HERE.parents[2] / "prototype")))
HISTORICAL_BASE_COMMIT = "431f482608a354d5ef8f3c494738ec44d4a03f6c"
sys.path[:0] = [str(HERE), str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "tests"),
               str(ROOT / "artifacts/t03/vendor/vllm"), str(ROOT / "artifacts/t03/vendor/xgrammar/python")]
from comparison import cache_rows, compiled_comparison, comparison, json_value, replay_full_masks


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True, indent=2) + "\n")


def error(exc):
    return {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}


def snapshot():
    """Pin actual implementation and test files, including uncommitted patches."""
    # Freeze the actual matrix dependency closure, not unrelated report/HTTP
    # scripts in the same directory. Every executed worker uses this file.
    paths = list((ROOT / "src/mixed_tokenizer").glob("*.py")) + [
        HERE / "run_compile_comparison.py", HERE / "comparison.py",
        ROOT / "scripts/benchmark_task03_rule_cache.py",
    ]
    for folder in ("cpp", "include/xgrammar", "python/xgrammar"):
        parent = ROOT / "artifacts/t03/vendor/xgrammar" / folder
        paths.extend(p for p in parent.rglob("*") if p.is_file() and p.suffix in (".cc", ".h", ".py"))
    library = ROOT / "artifacts/t03/vendor/xgrammar/build/install/platlib/xgrammar"
    paths.extend(p for p in library.glob("*") if p.suffix in (".dylib", ".so"))
    return {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}


def frontend_options(case):
    # Native vLLM JSON options, made explicit rather than assuming that the
    # current builder happens to use the same defaults. Format-internal options
    # of structural_tag remain inside its source document on both sides.
    if case["native_kind"] not in ("json_schema", "json_object"):
        return dict(case.get("native_options", {}))
    options = {"any_whitespace": False, "indent": None, "separators": [",", ":"],
               "strict_mode": True, "max_whitespace_cnt": None, "any_order": False}
    options.update(case.get("native_options", {}))
    if options["any_whitespace"]:
        options["separators"] = None
    return options


def validate_native_request(case):
    from vllm.sampling_params import SamplingParams, StructuredOutputsParams
    from vllm.v1.structured_output.backend_xgrammar import validate_xgrammar_grammar
    field = {"json_schema": "json", "ebnf": "grammar", "lark": "grammar"}.get(case["native_kind"], case["native_kind"])
    validate_xgrammar_grammar(SamplingParams(structured_outputs=StructuredOutputsParams(**{field: case["source"]})))


def diagnose_exception(exc, stage):
    text = str(exc).lower()
    scope_phrases = ("outside the", "not supported", "unsupported", "requires a non-fsm proof", "rule budgets", "experimental")
    if stage in ("native_request", "native_frontend", "native_compile"):
        return "COMPILE_FAILED"
    if isinstance(exc, ValueError) and stage in ("experimental_artifact_build", "experimental_runtime_compile") and any(phrase in text for phrase in scope_phrases):
        return "NO_EXECUTION"
    if stage == "experimental_artifact_build":
        return "PREPARE_FAILED"
    if stage == "actual_full_mask_replay":
        return "REPLAY_FAILED"
    if stage == "compiled_artifact_comparison":
        return "COMPARISON_ERROR"
    return "COMPILE_FAILED"


def independent_semantics(case):
    if case["native_kind"] not in ("json_schema", "json_object"):
        return {"kind": "native_witness_path_only", "independent_value_check": None}
    import jsonschema
    try:
        value = json.loads(case["witness"])
        schema = {"type": "object"} if case["native_kind"] == "json_object" else case["source"]
        jsonschema.validate(value, schema)
        return {"kind": "jsonschema", "independent_value_check": True}
    except Exception as exc:
        return {"kind": "jsonschema", "independent_value_check": False, "error": error(exc)}


def worker(case, destination, args):
    import xgrammar as xgr
    from transformers import AutoTokenizer
    from mixed_tokenizer.grammar_build import source_grammar, build_grammar
    from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer
    from mixed_tokenizer.runtime import MixedTokenizer
    from mixed_tokenizer.build import load_trusted_mapping
    from benchmark_task03_rule_cache import actual_native_library

    destination.mkdir(parents=True, exist_ok=True)
    result = {"id": case["id"], "category": case["category"], "case": case,
              "population": case.get("population", "unproved_native"), "profiles": {},
              "experimental_unproven": True, "reference_cache_copied": False,
              "status": "RUNNING", "actual_native_library": actual_native_library()}
    persist = lambda: write(destination / "result.json", result)
    persist()
    # Do not silently fall back to old APIs and call a gate-only run a test.
    for function in (source_grammar, build_grammar, MixedGrammarCompiler,
                     xgr.GrammarCompiler.prepare_byte_grammar,
                     xgr.GrammarCompiler.compile_optimized_byte_grammar,
                     xgr.GrammarCompiler.inspect_compilation):
        expected = "frontend_options" if function is source_grammar else "experimental_unproven"
        if expected not in inspect.signature(function).parameters:
            raise RuntimeError(f"experimental API not ready: {function.__qualname__} lacks {expected}")
    manifest = json.loads(args.manifest.read_text())
    source_dir = Path(manifest["source_dir"])
    options = frontend_options(case)
    result["frontend_options"] = options
    write(destination / "frontend_options.json", options)
    tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
    info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=248320)
    compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
    start = time.perf_counter()
    stage = "native_request"
    try:
        validate_native_request(case)
        result["native_request_validated"] = True
        stage = "native_frontend"
        grammar = source_grammar(case["native_kind"], case["source"], frontend_options=options, tokenizer_info=info)
        (destination / "source_grammar.ebnf").write_text(str(grammar))
        stage = "native_compile"
        native = compiler.compile_grammar(grammar)
        result["native_compiled"] = True
        result["native_compile_elapsed_s"] = time.perf_counter() - start
        result["independent_semantics"] = independent_semantics(case)
    except Exception as exc:
        result.update(status=diagnose_exception(exc, stage), stage=stage, error=error(exc))
        persist()
        return result
    ids = case.get("witness_ids")
    if ids is None:
        ids = tokenizer.encode(case["witness"], add_special_tokens=False)
    result["witness_ids"] = ids
    # Self-replay deliberately records native mask-vs-accept disagreements.
    result["native_witness"] = replay_full_masks(native, native, ids, stop_ids=[248044, 248046], check_rollback=False)
    result["native_witness_valid"] = (result["native_witness"]["witness_all_accepted"] and
        result["native_witness"]["native_completed_before_eos"] and not result["native_witness"]["native_mask_accept_conflicts"]
        and result["independent_semantics"]["independent_value_check"] is not False)
    persist()
    for profile in args.profiles.split(","):
        attempt = {"status": "RUNNING", "compiled_artifact_status": "NO_EXECUTION", "mask_status": "NO_EXECUTION"}
        result["profiles"][profile] = attempt
        folder = destination / profile
        config = manifest["profiles"][profile]
        token_dir = Path(config["deployment"]) / "tokenizer"
        runtime = MixedTokenizer.from_file(token_dir / "mixed_tokenizer.json")
        mapping = load_trusted_mapping(Path(config["trusted_map"]), profile_id=runtime.profile_id,
            artifact_digest=runtime.artifact_digest, permutation_commitment=runtime.permutation_commitment)
        stage = "experimental_artifact_build"
        started = time.perf_counter()
        try:
            built = build_grammar(source_dir, token_dir / "mixed_tokenizer.json", Path(config["trusted_map"]),
                token_dir / "grammar_profile.json", case["native_kind"], case["source"], folder / "grammars",
                dumps_dir=folder / "dumps", experimental_unproven=True, frontend_options=options)
            attempt["artifact"] = built
            envelope = json.loads(Path(built["path"]).read_text())["payload"]
            original_plan = json.loads((folder / "dumps/original_compilation_plan.json").read_text())
            mixed_plan = json.loads((folder / "dumps/mixed_compilation_plan.json").read_text())
            original_grammar = json.loads((folder / "dumps/original_optimized_grammar.json").read_text())
            mixed_grammar = json.loads((folder / "dumps/mixed_optimized_grammar.json").read_text())
            attempt["effective_frontend_options"] = json.loads((folder / "dumps/effective_frontend_options.json").read_text())
            attempt["semantic_risks"] = envelope.get("semantic_risks", [])
            # Native and builder must lower the identical original language.
            observed_native = json_value(native.grammar)
            observed_native.pop("__VERSION__", None)
            expected_native = dict(original_grammar)
            expected_native.pop("__VERSION__", None)
            attempt["same_native_frontend"] = comparison(observed_native, expected_native)
            if not attempt["same_native_frontend"]["equal"]:
                attempt.update(status="NO_EXECUTION", no_execution_reason="FRONTEND_OPTIONS_MISMATCH")
                continue
            os.environ.update(MIXED_GRAMMAR_DIRECTORY=str((folder / "grammars").resolve()),
                MIXED_GRAMMAR_MAX_THREADS="1", MIXED_GRAMMAR_RULE_CACHE="0",
                MIXED_GRAMMAR_DEBUG_VALIDATION="0", MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0")
            stage = "experimental_runtime_compile"
            candidate_compiler = MixedGrammarCompiler(MixedVllmTokenizer(token_dir), 248320, experimental_unproven=True)
            candidate = candidate_compiler.compile_handle(built["handle"])
            attempt["candidate_compiled"] = True
            attempt["compile_elapsed_s"] = time.perf_counter() - started
            stage = "compiled_artifact_comparison"
            attempt["compiled"] = compiled_comparison(native, candidate, mapping,
                original_plan=original_plan, mixed_plan=mixed_plan, archive=folder / "comparison")
            attempt["compiled_artifact_status"] = "COMPILED_ARTIFACT_EQUAL" if attempt["compiled"]["all_equal"] else "COMPILED_ARTIFACT_MISMATCH"
            stage = "actual_full_mask_replay"
            attempt["replay"] = replay_full_masks(native, candidate, ids, stop_ids=[248044, 248046], permutation=mapping)
            attempt["mask_status"] = "MASK_EQUAL_ON_TRACE" if attempt["replay"]["equivalent_on_trace"] else "MASK_MISMATCH"
            if not attempt["replay"]["equivalent_on_trace"]:
                attempt["status"] = "MASK_MISMATCH"
            elif not attempt["compiled"]["all_equal"]:
                attempt["status"] = "COMPILED_ARTIFACT_MISMATCH"
            else:
                attempt["status"] = "COMPILED_ARTIFACT_EQUAL"
            if case["id"].startswith("CHAR"):
                # Preserve the original 85 positive traces unchanged, then add
                # independent negative/empty boundary observations. A rejected
                # witness is expected here, but native/mixed full masks must
                # still agree at every visited prefix.
                negative_texts = [case["invalid_witness"]]
                if case["id"] == "CHAR01":
                    negative_texts += ["return!", "fixeda!"]
                attempt["negative_boundaries"] = []
                for text in negative_texts:
                    negative_ids = tokenizer.encode(text, add_special_tokens=False)
                    replay = replay_full_masks(native, candidate, negative_ids,
                        stop_ids=[248044, 248046], permutation=mapping, check_rollback=False)
                    rejected = not replay["witness_all_accepted"]
                    row = {"text": text, "ids": negative_ids, "expected_rejected": True,
                           "both_rejected": rejected and replay["equivalent_on_trace"], "replay": replay}
                    attempt["negative_boundaries"].append(row)
                    if not replay["equivalent_on_trace"]:
                        attempt["status"] = "MASK_MISMATCH"
                    elif not rejected or replay["native_mask_accept_conflicts"]:
                        attempt["status"] = "NATIVE_SEMANTIC_DEFECT"
                empty_text = "<summary></summary>" if case["id"] == "CHAR05" else "!"
                empty_ids = tokenizer.encode(empty_text, add_special_tokens=False)
                attempt["empty_boundary"] = replay_full_masks(native, candidate, empty_ids,
                    stop_ids=[248044, 248046], permutation=mapping)
                if not attempt["empty_boundary"]["equivalent_on_trace"]:
                    attempt["status"] = "MASK_MISMATCH"
            if args.inspect:
                stage = "inspect_compilation"
                left = json.loads(compiler.inspect_compilation(grammar, experimental_unproven=True))
                native_b = xgr.GrammarCompiler(candidate.tokenizer_info, max_threads=1, cache_enabled=False)
                right = json.loads(native_b.inspect_compilation(xgr.Grammar.deserialize_json(json.dumps(mixed_grammar)),
                    json.dumps(mixed_plan), experimental_unproven=True))
                attempt["trace"] = comparison(left["trace"], right["trace"])
                attempt["inspect_does_not_change_native_cache"] = comparison(
                    cache_rows(json_value(native)), cache_rows(json_value(left["compiled_grammar_json"])))
                attempt["inspect_does_not_change_candidate_cache"] = comparison(
                    cache_rows(json_value(candidate)), cache_rows(json_value(right["compiled_grammar_json"])))
                write(folder / "comparison/trace.native.json", left["trace"])
                write(folder / "comparison/trace.mixed.json", right["trace"])
        except Exception as exc:
            attempt.update(status=diagnose_exception(exc, stage), stage=stage, error=error(exc))
        finally:
            persist()
    statuses = {value["status"] for value in result["profiles"].values()}
    result["status"] = next(iter(statuses)) if len(statuses) == 1 else "PROFILE_RESULTS_DIFFER"
    # Preserve A=B evidence even for an upstream defect: never relabel it a
    # valid semantic success, and never turn a scope gate into a divergence.
    if not result["native_witness_valid"]:
        result["native_semantic_warning"] = "The native witness has an acceptance/mask/completion issue; A=B does not certify business semantics."
        result["comparison_status_before_native_warning"] = result["status"]
        result["status"] = "NATIVE_SEMANTIC_DEFECT"
    result["elapsed_s"] = time.perf_counter() - start
    persist()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=HERE / "cases-final.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "artifacts/t04c/inputs-v2/manifest.json")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--case")
    parser.add_argument("--profiles", default="P4,P6")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--inspect", action="store_true", help="Extra real compiles for branch traces; not needed for full artifact/mask comparison")
    parser.add_argument("--inspect-first", action="store_true", help="Inspect only case IDs ending in 01")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1,
                        help="Independent case subprocesses; timings are diagnostic, not a performance comparison")
    parser.add_argument("--expected-commit", help="Optional exact HEAD check; actual HEAD is always archived")
    args = parser.parse_args()
    assert set(args.profiles.split(",")) <= {"P4", "P6"}
    cases = json.loads(args.cases.read_text())
    if args.case:
        selected = set(args.case.split(","))
        cases = [case for case in cases if case["id"] in selected]
    assert cases
    if args.worker:
        assert len(cases) == 1
        worker(cases[0], args.output / cases[0]["id"], args)
        return
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if args.expected_commit:
        assert actual == args.expected_commit, actual
    frozen = snapshot()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"base_commit": actual, "historical_base_commit": HISTORICAL_BASE_COMMIT,
              "character_budget_fix_under_test": True,
              "source_snapshot": frozen, "cases_sha256": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
              "cases": [], "note": "Scope failures are NOT_EXECUTED, not evidence of inconsistency; finite mask traces do not prove entire languages."}
    write(args.output / "snapshot.json", report)
    def execute_case(case):
        directory = args.output / case["id"]
        directory.mkdir()
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--cases", str(args.cases.resolve()),
                   "--manifest", str(args.manifest.resolve()), "--output", str(args.output.resolve()),
                   "--case", case["id"], "--profiles", args.profiles]
        if args.inspect or (args.inspect_first and case["id"].endswith("01")):
            command.append("--inspect")
        with (directory / "console.log").open("w") as log:
            try:
                process = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
                if process.returncode:
                    path = directory / "result.json"
                    row = json.loads(path.read_text()) if path.exists() else {"id": case["id"], "case": case}
                    row.update(status="WORKER_ERROR", returncode=process.returncode)
                    write(path, row)
            except subprocess.TimeoutExpired:
                path = directory / "result.json"
                row = json.loads(path.read_text()) if path.exists() else {"id": case["id"], "case": case}
                row.update(status="TIMEOUT_NOT_CONCLUDED", timeout_s=args.timeout)
                write(path, row)
        return json.loads((directory / "result.json").read_text())
    # A thread owns only subprocess coordination, never native compiler state.
    # Each case retains its own process timeout, profile artifacts and logs.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(execute_case, cases):
            report["cases"].append(row)
            report["counts"] = dict(Counter(value["status"] for value in report["cases"]))
            write(args.output / "summary.json", report)
            print(row["id"], row["status"], flush=True)
    report["source_snapshot_unchanged"] = frozen == snapshot()
    write(args.output / "summary.json", report)
    if not report["source_snapshot_unchanged"]:
        raise RuntimeError("Implementation changed during test; this run cannot attest one frozen version")


if __name__ == "__main__":
    main()
