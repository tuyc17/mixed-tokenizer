"""Measure T04 CPU stages and complete artifacts without changing production code.

``prepare`` creates immutable benchmark fixtures with a reused trusted context;
that dataset-building optimization is explicitly outside production timings.
``measure`` times actual native/mixed compilation, import, token operations and
serialization. Run it alone, after correctness services and tests have stopped.
No result is an estimate of 910B or edge/cloud performance.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import gzip
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

import psutil
from benchmark_task03_rule_cache import actual_native_library
from benchmark_task03_threads import coding_agent_schema
from benchmark_task03_validation import measured, summary

from mixed_tokenizer import grammar_build as gb
from mixed_tokenizer.codec import canonical_json, digest_json
from mixed_tokenizer.frontend import TrustedOutputDecoder
from mixed_tokenizer.grammar_ir import (
    COMPILE_OPTIONS,
    GRAMMAR_FORMAT,
    SERIALIZER_VERSION,
    XGRAMMAR_COMMIT,
    layout_digest,
    translate_compilation_plan,
    translate_optimized_grammar,
)
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler, _ArtifactRegistry
from mixed_tokenizer.transport import bytes_to_carrier
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def cases():
    typical = {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": ["read_file", "run_tests"]},
            "path": {"type": "string", "pattern": "^[a-zA-Z0-9_/.-]+$"},
            "status": {"type": "string", "enum": ["ok", "retry", "error"]},
        },
        "required": ["tool", "path", "status"],
        "additionalProperties": False,
    }
    variants = copy.deepcopy(typical)
    variants["properties"]["status"]["enum"][0] = "done"
    large = coding_agent_schema()
    large_b = copy.deepcopy(large)
    large_b["properties"]["decision"]["enum"][0] = "ready_for_review"
    return [
        {
            "name": "small",
            "kind": "ebnf",
            "A": 'root ::= "A:" path "!"\npath ::= [a-z_]+',
            "B": 'root ::= "B:" path "!"\npath ::= [a-z_]+',
        },
        {"name": "coding_agent", "kind": "json_schema", "A": typical, "B": variants},
        {"name": "large_report", "kind": "json_schema", "A": large, "B": large_b},
    ]


def context(base, profile):
    config = base["profiles"][profile]
    directory = Path(config["deployment"]) / "tokenizer"
    return directory, gb._trusted_context(
        Path(base["source_dir"]),
        directory / "mixed_tokenizer.json",
        Path(config["trusted_map"]),
    )


def fixture(base, profile, ctx, directory, kind, source, output, dumps=None):
    """Same producer payload as build_grammar, with already verified inputs.

    This is benchmark dataset preparation, not a new service API. Its first
    output is compared byte-for-byte with the unmodified production builder.
    """
    xgr, mixed, permutation, original_ti, mixed_info = ctx
    gb.validate_source_schema(kind, source)
    profile_envelope = json.loads((directory / "grammar_profile.json").read_text())
    original = json.loads(
        xgr.GrammarCompiler(original_ti, **COMPILE_OPTIONS).prepare_byte_grammar(
            gb.source_grammar(kind, source)
        )
    )
    original_grammar = json.loads(original["grammar_json"])
    original_plan = json.loads(original["plan_json"])
    from mixed_tokenizer.grammar_gate import semantic_gate

    semantic_gate(original_grammar)
    grammar = translate_optimized_grammar(original_grammar, permutation)
    plan = translate_compilation_plan(original_plan, permutation)
    payload = {
        "format": GRAMMAR_FORMAT,
        "backend_commit": XGRAMMAR_COMMIT,
        "serializer_version": SERIALIZER_VERSION,
        "profile_id": mixed.profile_id,
        "profile_sha256": profile_envelope["sha256"],
        "tokenizer_layout_digest": layout_digest(mixed_info),
        "compile_options_digest": digest_json(COMPILE_OPTIONS),
        "grammar_json": grammar,
        "plan_json": plan,
        "capability_manifest": {
            "mode": "fsm-r3-strict-v1",
            "semantic_gate": "passed",
            "max_threads": 1,
            "cache_enabled": False,
        },
    }
    checksum = digest_json(payload)
    handle = "mgram_" + checksum
    envelope = {"payload": payload, "sha256": checksum}
    gb._write_new(output / (handle + ".json"), envelope)
    if dumps:
        dumps.mkdir(parents=True)
        for name, value in (
            ("original_grammar", original_grammar),
            ("original_plan", original_plan),
            ("mixed_grammar", grammar),
            ("mixed_plan", plan),
        ):
            gb._write_new(dumps / (name + ".json"), value)
    return handle


def prepare(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    base = json.loads(args.manifest.read_text())
    report = {
        "base": base,
        "cases": cases(),
        "profiles": {},
        "http": [],
        "status": "RUNNING",
    }
    # Distinct sources yield distinct handles; each cold HTTP cell restarts its
    # service and sees each of these 60 sources once, avoiding fake cold hits.
    report["http"] = [
        {
            "name": f"cold_{i:03}",
            "kind": "ebnf",
            "source": f'root ::= "P{i:03}:" status\nstatus ::= "ok" | "no"',
            "handles": {},
        }
        for i in range(60)
    ]
    report["http"] += [
        {
            "name": "hot",
            "kind": "ebnf",
            "source": 'root ::= "HOT:" status\nstatus ::= "ok" | "no"',
            "handles": {},
        },
        {"name": "long", "kind": "regex", "source": "0{1001}", "handles": {}},
    ]
    for profile in ("P4", "P6"):
        directory, ctx = context(base, profile)
        grammar_dir = output / profile / "grammars"
        grammar_dir.mkdir(parents=True)
        report["profiles"][profile] = {
            "deployment": str(directory.parent),
            "grammar_directory": str(grammar_dir),
        }
        for case in report["cases"]:
            case.setdefault("handles", {})[profile] = {}
            for variant in ("A", "B"):
                handle = fixture(
                    base,
                    profile,
                    ctx,
                    directory,
                    case["kind"],
                    case[variant],
                    grammar_dir,
                    output / profile / "trusted-dumps" / (case["name"] + variant),
                )
                case["handles"][profile][variant] = handle
        first = report["cases"][0]
        control = gb.build_grammar(
            Path(base["source_dir"]),
            directory / "mixed_tokenizer.json",
            Path(base["profiles"][profile]["trusted_map"]),
            directory / "grammar_profile.json",
            first["kind"],
            first["A"],
            output / profile / "producer-control",
        )
        assert (
            grammar_dir / (first["handles"][profile]["A"] + ".json")
        ).read_bytes() == Path(control["path"]).read_bytes()
        for item in report["http"]:
            item["handles"][profile] = fixture(
                base, profile, ctx, directory, item["kind"], item["source"], grammar_dir
            )
        print(
            f"PREPARED {profile}: 68 distinct Grammar artifacts; producer control identical",
            flush=True,
        )
        write(output / "inputs.json", report)
    report["status"] = "PASS"
    report["producer_control_byte_equal"] = True
    write(output / "inputs.json", report)


def settings(directory, threads=8, enabled=False):
    os.environ.update(
        MIXED_GRAMMAR_DIRECTORY=str(directory),
        MIXED_GRAMMAR_MAX_THREADS=str(threads),
        MIXED_GRAMMAR_RULE_CACHE=str(int(enabled)),
        MIXED_GRAMMAR_DEBUG_VALIDATION="0",
        MIXED_GRAMMAR_CACHE_DIAGNOSTICS="0",
        MIXED_GRAMMAR_CACHE_LIMIT_BYTES="67108864",
    )


def stage(report, name, call, *args, **kwargs):
    timing, result = measured(call, *args, **kwargs)
    report.setdefault(name, []).append(timing)
    return result


def byte_measurement(name, raw, trials=3):
    values = {"name": name, "raw_bytes": len(raw), "samples": {}}
    for level in (1, 9):
        samples = []
        decompression = []
        for _ in range(trials):
            timing, packed = measured(gzip.compress, raw, compresslevel=level, mtime=0)
            samples.append(timing)
            timing, restored = measured(gzip.decompress, packed)
            decompression.append(timing)
            assert restored == raw
        values[f"gzip{level}_bytes"] = len(packed)
        values["samples"][f"gzip{level}"] = summary(samples)
        values["samples"][f"gunzip{level}"] = summary(decompression)
    values["json_parse"] = summary(
        [measured(json.loads, raw)[0] for _ in range(trials)]
    )
    return values


def cold_producer(args):
    """A fresh interpreter executes the unmodified full production producer."""
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    base = inputs["base"]
    case = next(row for row in inputs["cases"] if row["name"] == args.case)
    config = base["profiles"][args.profile]
    directory = Path(config["deployment"]) / "tokenizer"
    timing, built = measured(
        gb.build_grammar,
        Path(base["source_dir"]),
        directory / "mixed_tokenizer.json",
        Path(config["trusted_map"]),
        directory / "grammar_profile.json",
        case["kind"],
        case["A"],
        output / "grammars",
    )
    original = Path(inputs["profiles"][args.profile]["grammar_directory"]) / (
        case["handles"][args.profile]["A"] + ".json"
    )
    assert Path(built["path"]).read_bytes() == original.read_bytes()
    write(
        output / "cold.json",
        {
            "profile": args.profile,
            "case": args.case,
            "production_build_call": timing,
            "artifact_raw_bytes": Path(built["path"]).stat().st_size,
            "includes": "source/reference/TI initialization, semantic frontend, plan, translation, binding, durable write",
            "producer_control_equal": True,
            "peak_RSS_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        },
    )


def measure(args):
    import torch
    import xgrammar as xgr
    from test_task03_grammar import normalized_cache

    # Match the established CPU service's OMP budget for tensor-mask utilities;
    # XGrammar state-cache workers still use each explicitly tested 1/8 setting.
    torch.set_num_threads(2)

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    inputs = json.loads(args.inputs.read_text())
    base = inputs["base"]
    proc = psutil.Process()
    report = {
        "status": "RUNNING",
        "trials": args.trials,
        "platform": platform.platform(),
        "torch_num_threads": torch.get_num_threads(),
        "actual_native_library": actual_native_library(),
        "loadavg_start": os.getloadavg(),
        "phases": [],
        "cold_producer_processes": [],
        "compilation": [],
        "runtime": [],
        "online_import_diagnostics": [],
        "artifacts": [],
        "token_operations": [],
        "default_minimal_validation": True,
        "diagnostics_inside_timed_build": False,
        "sources": {
            str(p): sha(p)
            for p in [
                Path(__file__),
                *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
            ]
        },
        "RSS_scope": "current benchmark process, bytes; includes trusted oracle and live temporaries, not just service caches",
        "scope": "isolated local CPU only; not 910B, async, edge/cloud or TTFT target acceptance",
    }
    persist = lambda: write(output / "measurements.json", report)
    persist()
    try:
        for profile in ("P4", "P6"):
            initialization = {}
            directory, ctx = stage(
                initialization, "trusted_context_all", context, base, profile
            )
            _, mixed, permutation, original_ti, mixed_info = ctx
            mixed_ti = stage(
                initialization,
                "mixed_TI_deserialize",
                xgr.TokenizerInfo.deserialize_json,
                canonical_json(mixed_info).decode(),
            )
            stage(initialization, "tokenizer_load", MixedVllmTokenizer, directory)
            report["phases"].append(
                {
                    "profile": profile,
                    "case": "initialization",
                    "samples": initialization,
                }
            )
            grammar_dir = Path(inputs["profiles"][profile]["grammar_directory"])
            for case in inputs["cases"]:
                cold_dir = output / f"cold-{profile}-{case['name']}"
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "cold",
                    "--inputs",
                    str(args.inputs.resolve()),
                    "--output",
                    str(cold_dir),
                    "--profile",
                    profile,
                    "--case",
                    case["name"],
                ]
                timing, _ = measured(
                    subprocess.run,
                    command,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                report["cold_producer_processes"].append(
                    {
                        **json.loads((cold_dir / "cold.json").read_text()),
                        "fresh_interpreter_wall_including_imports": timing,
                        "parent_cpu_ms_is_not_child_CPU": True,
                    }
                )
                phases = {}
                for trial in range(args.trials):
                    original_grammar = stage(
                        phases,
                        "native_semantic_frontend",
                        gb.source_grammar,
                        case["kind"],
                        case["A"],
                    )
                    prep_compiler = xgr.GrammarCompiler(original_ti, **COMPILE_OPTIONS)
                    prepared = stage(
                        phases,
                        "optimized_Grammar_Plan_export",
                        prep_compiler.prepare_byte_grammar,
                        original_grammar,
                    )
                    parsed = stage(phases, "prepared_JSON_parse", json.loads, prepared)
                    og = json.loads(parsed["grammar_json"])
                    op = json.loads(parsed["plan_json"])
                    mg = stage(
                        phases,
                        "Grammar_byte_translation",
                        translate_optimized_grammar,
                        og,
                        permutation,
                    )
                    mp = stage(
                        phases,
                        "Plan_byte_translation",
                        translate_compilation_plan,
                        op,
                        permutation,
                    )
                    gr = stage(phases, "mixed_Grammar_serialize", canonical_json, mg)
                    plan = stage(phases, "mixed_Plan_serialize", canonical_json, mp)
                    mg_obj = stage(
                        phases,
                        "mixed_Grammar_deserialize",
                        xgr.Grammar.deserialize_json,
                        gr.decode(),
                    )
                    envelope_raw = (
                        grammar_dir / (case["handles"][profile]["A"] + ".json")
                    ).read_bytes()
                    stage(
                        phases,
                        "envelope_SHA256",
                        lambda raw: hashlib.sha256(raw).hexdigest(),
                        envelope_raw,
                    )
                    # Durable write includes fsync as in production publishing.
                    target = output / f"write-{profile}-{case['name']}-{trial}.json"

                    def durable_write(target=target, envelope_raw=envelope_raw):
                        with target.open("xb") as stream:
                            stream.write(envelope_raw)
                            stream.flush()
                            os.fsync(stream.fileno())

                    stage(phases, "envelope_durable_write", durable_write)
                    target.unlink()
                report["phases"].append(
                    {"profile": profile, "case": case["name"], "samples": phases}
                )
                native_g = gb.source_grammar(case["kind"], case["A"])
                handle_a, handle_b = (case["handles"][profile][v] for v in ("A", "B"))
                b = json.loads((grammar_dir / (handle_b + ".json")).read_text())[
                    "payload"
                ]
                mixed_b = xgr.Grammar.deserialize_json(
                    canonical_json(b["grammar_json"]).decode()
                )
                plan_b = canonical_json(b["plan_json"]).decode()
                expected = normalized_cache(
                    xgr.GrammarCompiler(
                        original_ti, cache_enabled=False
                    ).compile_grammar(native_g)
                )
                expected_b = normalized_cache(
                    xgr.GrammarCompiler(
                        original_ti, cache_enabled=False
                    ).compile_grammar(gb.source_grammar(case["kind"], case["B"]))
                )
                settings(grammar_dir)
                diagnostics = {}
                for _ in range(args.trials):
                    shell = SimpleNamespace(mixed=mixed, deployment_directory=directory)
                    registry = stage(
                        diagnostics,
                        "profile_read_parse_bind_and_TI_layout",
                        _ArtifactRegistry,
                        shell,
                    )
                    snapshot = stage(
                        diagnostics,
                        "schema_read_parse_bind_and_snapshot",
                        registry.snapshot,
                        shell,
                        handle_a,
                    )
                    ti = stage(
                        diagnostics,
                        "native_TI_deserialize",
                        xgr.TokenizerInfo.deserialize_json,
                        registry.profile.tokenizer_info_json,
                    )
                    compiler = stage(
                        diagnostics,
                        "native_compiler_constructor",
                        xgr.GrammarCompiler,
                        ti,
                        max_threads=8,
                        cache_enabled=False,
                    )
                    grammar = stage(
                        diagnostics,
                        "Grammar_deserialize",
                        xgr.Grammar.deserialize_json,
                        snapshot.grammar_json,
                    )
                    stage(
                        diagnostics,
                        "Plan_JSON_parse_diagnostic_only",
                        json.loads,
                        snapshot.plan_json,
                    )
                    stage(
                        diagnostics,
                        "native_Plan_parse_validate_index_and_cache_build",
                        compiler.compile_optimized_byte_grammar,
                        grammar,
                        snapshot.plan_json,
                    )
                report["online_import_diagnostics"].append(
                    {
                        "profile": profile,
                        "case": case["name"],
                        "timings": {k: summary(v) for k, v in diagnostics.items()},
                        "note": "Separate isolated diagnostics, not probes inserted in timed compile_handle; native Plan indexing/cache building share one opaque native call.",
                    }
                )
                for threads in (1, 8):
                    for trial in range(args.trials):
                        modes = ["native", "off", "cold_on", "shared_rule", "warm_rule"]
                        if trial % 2:
                            modes.reverse()
                        for mode in modes:
                            enabled = mode in ("cold_on", "shared_rule", "warm_rule")
                            compiler = xgr.GrammarCompiler(
                                original_ti if mode == "native" else mixed_ti,
                                max_threads=threads,
                                cache_enabled=enabled,
                                cache_limit_bytes=67108864,
                            )
                            if mode in ("shared_rule", "warm_rule"):
                                compiler.compile_optimized_byte_grammar(
                                    mg_obj, plan.decode()
                                )
                            before = json.loads(compiler.get_byte_cache_stats())
                            if mode == "native":
                                timing, compiled = measured(
                                    compiler.compile_grammar, native_g
                                )
                            else:
                                timing, compiled = measured(
                                    compiler.compile_optimized_byte_grammar,
                                    mixed_b if mode == "shared_rule" else mg_obj,
                                    plan_b if mode == "shared_rule" else plan.decode(),
                                )
                            after = json.loads(compiler.get_byte_cache_stats())
                            # Correctness observation happens after the measured call.
                            assert normalized_cache(compiled) == (
                                expected_b if mode == "shared_rule" else expected
                            )
                            if mode in ("shared_rule", "warm_rule"):
                                assert after["hits"] > before["hits"]
                            report["compilation"].append(
                                {
                                    "profile": profile,
                                    "case": case["name"],
                                    "threads": threads,
                                    "trial": trial,
                                    "mode": mode,
                                    **timing,
                                    "stats_before": before,
                                    "stats_after": after,
                                }
                            )
                    # Real runtime handles include file/JSON checks and registry import.
                    for enabled in (False, True):
                        settings(grammar_dir, threads, enabled)
                        times = []
                        hot = []
                        evicted = []
                        constructors = []
                        for trial in range(args.trials):
                            shell = SimpleNamespace(
                                mixed=mixed, deployment_directory=directory
                            )
                            timing, runtime = measured(
                                MixedGrammarCompiler, shell, mixed.model_vocab_size
                            )
                            constructors.append(timing)
                            timing, compiled = measured(
                                runtime.compile_handle, handle_a
                            )
                            times.append(timing)
                            before_stats = runtime.get_rule_cache_stats()

                            def hot_calls(
                                runtime=runtime, handle_a=handle_a, expected=compiled
                            ):
                                for _ in range(1000):
                                    if runtime.compile_handle(handle_a) is not expected:
                                        raise AssertionError(
                                            "hot handle unexpectedly recompiled"
                                        )

                            timing, _ = measured(hot_calls)
                            hot.append({k: v / 1000 for k, v in timing.items()})
                            assert runtime.get_rule_cache_stats() == before_stats
                            held = compiled
                            for item in inputs["http"][:12]:
                                runtime.compile_handle(item["handles"][profile])
                            assert handle_a not in runtime._contexts
                            timing, rebuilt = measured(runtime.compile_handle, handle_a)
                            assert (
                                rebuilt is not held
                                and normalized_cache(rebuilt) == expected
                            )
                            evicted.append(timing)
                        report["runtime"].append(
                            {
                                "profile": profile,
                                "case": case["name"],
                                "threads": threads,
                                "rule_cache": enabled,
                                "constructor": summary(constructors),
                                "first_handle": summary(times),
                                "hot_handle_batch_mean_per_call": summary(hot),
                                "batches": args.trials,
                                "calls_per_batch": 1000,
                                "actual_LRU_eviction_recompile": summary(evicted),
                                "contexts_after": len(runtime._contexts),
                                "RSS_bytes": proc.memory_info().rss,
                                "native_cache_stats": runtime.get_rule_cache_stats(),
                            }
                        )
                compiled_raw = compiled.serialize_json().encode()
                dump_dir = (
                    Path(args.inputs).parent
                    / profile
                    / "trusted-dumps"
                    / (case["name"] + "A")
                )
                blobs = {
                    "complete_envelope": envelope_raw,
                    "original_Grammar": (
                        dump_dir / "original_grammar.json"
                    ).read_bytes(),
                    "mixed_Grammar": gr,
                    "original_Plan": (dump_dir / "original_plan.json").read_bytes(),
                    "mixed_Plan": plan,
                    "CompiledGrammar_diagnostic_only": compiled_raw,
                }
                for field in (
                    "sorted_token_ids",
                    "trie_subtree_nodes_range",
                    "ascii_bytes",
                    "intervals",
                    "observers",
                ):
                    blobs["Plan_" + field] = canonical_json(mp[field])
                for name, raw in blobs.items():
                    report["artifacts"].append(
                        {
                            "profile": profile,
                            "case": case["name"],
                            **byte_measurement(name, raw),
                        }
                    )
                persist()
            for path in sorted(directory.glob("*.json")):
                report["artifacts"].append(
                    {
                        "profile": profile,
                        "case": "shared_deployment",
                        **byte_measurement(path.name, path.read_bytes()),
                    }
                )
            # Per-token timers operate on a real infinite FSM, outside HTTP.
            prepared = json.loads(
                xgr.GrammarCompiler(
                    original_ti, **COMPILE_OPTIONS
                ).prepare_byte_grammar(gb.source_grammar("regex", "0+"))
            )
            mg = translate_optimized_grammar(
                json.loads(prepared["grammar_json"]), permutation
            )
            mp = translate_compilation_plan(
                json.loads(prepared["plan_json"]), permutation
            )
            nc = xgr.GrammarCompiler(original_ti, cache_enabled=False).compile_regex(
                "0+"
            )
            mc = xgr.GrammarCompiler(
                mixed_ti, cache_enabled=False
            ).compile_optimized_byte_grammar(
                xgr.Grammar.deserialize_json(canonical_json(mg).decode()),
                canonical_json(mp).decode(),
            )
            for domain, compiled in (("native", nc), ("mixed", mc)):
                matcher = xgr.GrammarMatcher(compiled)
                bitmap = xgr.allocate_token_bitmask(1, 248320)
                logits = torch.zeros((1, 248320))
                matcher.fill_next_token_bitmask(bitmap)
                samples = {
                    key: []
                    for key in (
                        "fill_mask",
                        "accept",
                        "mask_apply_cpu",
                        "output_carrier",
                        "restore",
                        "timer_noop",
                    )
                }
                token = 15
                raw = mixed.token_bytes(token)
                decoder = TrustedOutputDecoder(permutation)
                for _ in range(1000):
                    samples["timer_noop"].append(measured(lambda: None)[0])
                    samples["fill_mask"].append(
                        measured(matcher.fill_next_token_bitmask, bitmap)[0]
                    )
                    timing, accepted = measured(matcher.accept_token, token)
                    assert accepted
                    samples["accept"].append(timing)
                    # Each model step supplies fresh finite logits. Restore the
                    # buffer outside the mask-application timing boundary.
                    logits.zero_()
                    samples["mask_apply_cpu"].append(
                        measured(
                            xgr.apply_token_bitmask_inplace,
                            logits,
                            bitmap,
                            backend="cpu",
                        )[0]
                    )
                    if domain == "mixed":
                        samples["output_carrier"].append(
                            measured(bytes_to_carrier, raw)[0]
                        )
                        samples["restore"].append(measured(decoder.feed_bytes, raw)[0])
                report["token_operations"].append(
                    {
                        "profile": profile,
                        "domain": domain,
                        "samples": {k: summary(v) for k, v in samples.items() if v},
                        "timer_overhead_subtracted": False,
                    }
                )
            gc.collect()
            persist()
        report.update(
            status="PASS",
            loadavg_end=os.getloadavg(),
            RSS_end_bytes=proc.memory_info().rss,
            process_peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        assert all(sha(p) == h for p, h in report["sources"].items())
    except BaseException as error:
        report.update(status="FAIL", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        persist()
    with (output / "compile_samples.csv").open("w") as stream:
        fields = ["profile", "case", "threads", "trial", "mode", "wall_ms", "cpu_ms"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in report["compilation"])
    print("PASS: pipeline timings and artifact sizes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "measure", "cold"))
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "artifacts/t04a/e2e-run2/inputs.json"
    )
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--profile", choices=("P4", "P6"), default="P4")
    parser.add_argument(
        "--case", choices=("small", "coding_agent", "large_report"), default="small"
    )
    args = parser.parse_args()
    if args.trials < 5:
        raise ValueError("T04 requires at least five compilation trials")
    {"prepare": prepare, "measure": measure, "cold": cold_producer}[args.mode](args)
