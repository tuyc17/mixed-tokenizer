"""Paired input-only measurements for short BPE paths and bounded result memo.

Baseline ByteBPE is loaded under a distinct module name; no production module
is replaced in sys.modules.  Full-envelope comparisons use the same prepared
payload and unchanged transport/runtime code, varying only the BPE instance.
Reference IDs and expensive correctness checks stay outside timed intervals.
This does not execute HTTP, Grammar compilation, a model or a scheduler.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from tokenizers import Tokenizer

from mixed_tokenizer.bpe import ByteBPE, MergeRule
from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import decode_bytes, load_json
from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.transport import encode_envelope


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_baseline(path: Path):
    """Import only the standalone old BPE class, without changing runtime imports."""
    name = "_task04_input_baseline_bpe"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load baseline BPE source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def scenarios() -> list[tuple[str, str]]:
    # Alphabetic suffixes keep each word in one original pre-tokenizer segment;
    # decimal/hex suffixes would split into reused digit/underscore fragments
    # and accidentally turn this intended low-hit case into a high-hit case.
    def distinct_word(index: int) -> str:
        suffix = []
        for _ in range(4):
            suffix.append(chr(ord("a") + index % 26))
            index //= 26
        return "identifier" + "".join(suffix)

    code = (
        "def apply_patch(path: str, old: str, new: str) -> bool:\n"
        "    text = pathlib.Path(path).read_text(encoding='utf-8')\n"
        "    if old not in text: return False\n"
        "    pathlib.Path(path).write_text(text.replace(old, new), encoding='utf-8')\n"
        "    return True\n"
    )
    multilingual = (
        "请检查这段代码的边界条件，并说明修复方法。"
        "The agent reads a file, applies one patch, and runs unit tests. "
        "中文 😀 e\u0301\n"
    )
    return [
        ("repeat_64", " a" * 64),
        ("repeat_3500", " a" * 3500),
        ("repeat_7000", " a" * 7000),
        ("coding_agent", code * 40),
        ("multilingual_agent", multilingual * 80),
        (
            "distinct_3500_words",
            " ".join(distinct_word(i) for i in range(3500)),
        ),
        ("over_cache_segment", "a" * 2048),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--trials", type=int, default=7)
    args = parser.parse_args()
    if not __debug__ or args.trials < 5:
        parser.error("at least five trials and enabled assertions are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline_root = args.baseline_root.resolve()
    baseline_path = baseline_root / "src/mixed_tokenizer/bpe.py"
    # A full-envelope comparison would be confounded if either surrounding
    # component changed. Fail rather than silently attributing it all to BPE.
    for filename in ("runtime.py", "transport.py", "codec.py"):
        assert (ROOT / "src/mixed_tokenizer" / filename).read_bytes() == (
            baseline_root / "src/mixed_tokenizer" / filename
        ).read_bytes()
    old = load_baseline(baseline_path)
    inputs_document = load_json(args.inputs)
    inputs = inputs_document.get("base", inputs_document)
    source = Path(inputs["source_dir"])
    entry = inputs["profiles"]["P4"]
    artifact = Path(entry["deployment"]) / "tokenizer/mixed_tokenizer.json"
    runtime = MixedTokenizer.from_file(artifact)
    mapping = load_trusted_mapping(
        Path(entry["trusted_map"]),
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        source,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    native = Tokenizer.from_file(str(source / "tokenizer.json"))
    payload = load_json(artifact)["payload"]
    by_id = {tid: decode_bytes(raw) for tid, raw in payload["ordinary_vocab"]}
    vocab = {raw: tid for tid, raw in by_id.items()}

    def rules(kind):
        return [
            kind(by_id[left], by_id[right], rank, result)
            for left, right, result, rank in payload["merges"]
        ]

    baseline = old.ByteBPE(vocab, rules(old.MergeRule))
    optimized = runtime._bpe
    no_memo = ByteBPE(vocab, rules(MergeRule), cache_max_entries=0)
    implementations = {
        "baseline": baseline,
        "short_only": no_memo,
        "memo_cold": optimized,
        "memo_warm": optimized,
    }
    frozen_paths = [
        Path(__file__),
        baseline_path,
        ROOT / "src/mixed_tokenizer/bpe.py",
        ROOT / "src/mixed_tokenizer/runtime.py",
        ROOT / "src/mixed_tokenizer/transport.py",
        ROOT / "src/mixed_tokenizer/codec.py",
        ROOT / "src/mixed_tokenizer/frontend.py",
    ]
    frozen = {str(path): sha(path) for path in frozen_paths}
    report = {
        "status": "RUNNING",
        "scope": "Isolated CPU input processing; no HTTP, model, Grammar or scheduler",
        "inputs_sha256": sha(args.inputs),
        "artifact_sha256": sha(artifact),
        "source_sha256": frozen,
        "baseline_root": str(baseline_root),
        "trials": args.trials,
        "job_order_seed": 20261114,
        "timing": "One outer wall clock per complete function; correctness, memo clearing/priming and cache_info outside timer",
        "memo_cold_definition": "Clear before each measured call; within-request repeated segments can still hit",
        "memo_warm_definition": "Clear and run the same complete call once before timing; budget eviction still applies",
        "scenarios": [],
    }

    def persist():
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    persist()
    rng = random.Random(20261114)
    try:
        for name, text in scenarios():
            envelope = frontend.prepare_text(text)
            serialized = serialize_envelope(envelope)
            segments = [
                decode_bytes(segment["bytes_b64"])
                for segment in envelope["segments"]
                if segment["kind"] == "ordinary"
            ]
            # Current scenarios contain no added/control tokens; fail if that
            # changes, rather than dropping them from the segment-only oracle.
            assert len(segments) == len(envelope["segments"])
            expected = native.encode(text, add_special_tokens=False).ids

            def call(kind, bpe, serialized=serialized, segments=segments):
                if kind == "full_encode":
                    return encode_envelope(serialized, runtime)
                if kind == "segments_only":
                    return [
                        tid
                        for segment in segments
                        for tid in bpe.encode_segment(segment)
                    ]
                raise AssertionError(kind)

            samples = []
            for trial in range(args.trials):
                jobs = [
                    (kind, mode)
                    for kind in ("full_encode", "segments_only")
                    for mode in implementations
                ]
                rng.shuffle(jobs)
                for kind, mode in jobs:
                    implementation = implementations[mode]
                    runtime._bpe = implementation
                    if mode.startswith("memo_"):
                        implementation.clear_cache()
                        if mode == "memo_warm":
                            assert call(kind, implementation) == expected
                    started = time.perf_counter_ns()
                    actual = call(kind, implementation)
                    elapsed_ns = time.perf_counter_ns() - started
                    assert actual == expected, (name, kind, mode, trial)
                    samples.append(
                        {
                            "trial": trial,
                            "kind": kind,
                            "mode": mode,
                            "elapsed_ns": elapsed_ns,
                            "cache_after": (
                                implementation.cache_info()
                                if mode != "baseline"
                                else None
                            ),
                        }
                    )
            summary = []
            for kind in ("full_encode", "segments_only"):
                for mode in implementations:
                    values = [
                        row["elapsed_ns"] / 1e6
                        for row in samples
                        if row["kind"] == kind and row["mode"] == mode
                    ]
                    summary.append(
                        {
                            "kind": kind,
                            "mode": mode,
                            "count": len(values),
                            "mean_ms": statistics.mean(values),
                            "median_ms": statistics.median(values),
                        }
                    )
            report["scenarios"].append(
                {
                    "name": name,
                    "plain_utf8_bytes": len(text.encode("utf-8")),
                    "envelope_bytes": len(serialized.encode("ascii")),
                    "ordinary_segments": len(segments),
                    "distinct_segments": len(set(segments)),
                    "max_segment_bytes": max(map(len, segments)),
                    "input_tokens": len(expected),
                    "all_IDs_equal": True,
                    "samples": samples,
                    "summary": summary,
                }
            )
            persist()
        assert all(sha(Path(path)) == digest for path, digest in frozen.items())
        report["status"] = "PASS"
    except BaseException as error:
        report.update(status="FAIL", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        persist()
    print(
        f"PASS: {len(report['scenarios'])} input scenarios, {args.trials} interleaved trials"
    )


if __name__ == "__main__":
    main()
