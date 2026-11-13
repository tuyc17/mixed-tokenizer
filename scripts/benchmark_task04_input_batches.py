"""Time real input functions once per batch, without per-segment probes.

These independently replayed stages process the same segments as complete
encode. Their wall times are work-scale diagnostics, not an exact partition
of one HTTP request: intermediate retention, ordering and allocation differ.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]


def timed(function):
    cpu = time.thread_time_ns()
    start = time.perf_counter_ns()
    value = function()
    end = time.perf_counter_ns()
    return {
        "wall_ms": (end - start) / 1e6,
        "thread_cpu_ms": (time.thread_time_ns() - cpu) / 1e6,
    }, value


def aggregate(rows):
    values = [row["wall_ms"] for row in rows]
    return {
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "samples": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("assertions must be enabled and output must not exist")
    from vllm.tokenizers.hf import CachedHfTokenizer

    from mixed_tokenizer.build import load_trusted_mapping
    from mixed_tokenizer.codec import decode_bytes, parse_json
    from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
    from mixed_tokenizer.transport import INPUT_PREFIX
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    data = json.loads(args.inputs.read_text())
    adapter = MixedVllmTokenizer(
        Path(data["profiles"]["P4"]["deployment"]) / "tokenizer"
    )
    native = CachedHfTokenizer.from_pretrained(
        data["base"]["source_dir"], local_files_only=True
    )
    mapping = load_trusted_mapping(
        Path(data["base"]["profiles"]["P4"]["trusted_map"]),
        profile_id=adapter.mixed.profile_id,
        artifact_digest=adapter.mixed.artifact_digest,
        permutation_commitment=adapter.mixed.permutation_commitment,
    )
    frontend = TrustedFrontend(
        Path(data["base"]["source_dir"]),
        mapping,
        profile_id=adapter.mixed.profile_id,
        artifact_digest=adapter.mixed.artifact_digest,
        permutation_commitment=adapter.mixed.permutation_commitment,
    )
    source_files = [
        Path(__file__),
        *sorted((ROOT / "src/mixed_tokenizer").glob("*.py")),
    ]
    hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }
    report = {
        "status": "RUNNING",
        "profile": "P4",
        "batches": 10,
        "per_segment_probes": False,
        "memo_enabled": False,
        "source_sha256": hashes,
        "cases": [],
        "scope": "Isolated bulk replay; not a mathematically closed HTTP or encode attribution.",
        "differences_from_whole_encode": [
            "JSON/base64/BPE stages reuse immutable prepared intermediate inputs.",
            "Validation oracles run after timing; production validation remains in full encode.",
            "Stage order rotates each batch; allocation/retention differs from one production call.",
            "Only one timer per entire batch function; no injected timer per segment.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        for length in (3500, 7000):
            text = " a" * length
            envelope = serialize_envelope(frontend.prepare_text(text))
            raw = envelope[len(INPUT_PREFIX) :].encode("ascii")
            payload = parse_json(raw)
            segments = payload["segments"]
            assert all(segment["kind"] == "ordinary" for segment in segments)
            bytes_rows = [decode_bytes(segment["bytes_b64"]) for segment in segments]
            expected = native.encode(text, add_special_tokens=False)
            assert len(expected) == length
            assert adapter.encode(envelope, add_special_tokens=False) == expected

            def bpe_batch(rows=bytes_rows):
                ids = []
                for value in rows:
                    ids.extend(adapter.mixed.encode_segment(value))
                return ids

            functions = {
                "inner_JSON_parse": lambda raw=raw: parse_json(raw),
                "all_segment_base64_decode": lambda segments=segments: [
                    decode_bytes(segment["bytes_b64"]) for segment in segments
                ],
                "all_segment_ByteBPE": bpe_batch,
                "full_mixed_encode": lambda envelope=envelope: adapter.encode(
                    envelope, add_special_tokens=False
                ),
                "full_native_encode": lambda text=text: native.encode(
                    text, add_special_tokens=False
                ),
            }
            timings = {name: [] for name in functions}
            for batch in range(10):
                names = list(functions)
                offset = batch % len(names)
                for name in names[offset:] + names[:offset]:
                    timing, value = timed(functions[name])
                    if name == "inner_JSON_parse":
                        assert value == payload
                    elif name == "all_segment_base64_decode":
                        assert value == bytes_rows
                    else:
                        assert value == expected
                    timings[name].append({"batch": batch, **timing})
            report["cases"].append(
                {
                    "input_ids": length,
                    "segments": len(segments),
                    "distinct_segments": len(set(bytes_rows)),
                    "outer_timers_per_batch_function": 1,
                    "timings": {
                        name: aggregate(samples) for name, samples in timings.items()
                    },
                }
            )
            print(
                f"PASS {length} IDs: 10 rotated batches, no per-segment timers, all IDs equal",
                flush=True,
            )
        report["timer_noop"] = aggregate([timed(lambda: None)[0] for _ in range(1000)])
        for path, digest in hashes.items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
        report["status"] = "PASS"
    except BaseException as exc:
        report.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
