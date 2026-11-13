"""Independent CPU component attribution, never an HTTP latency percentage.

Production files and historical measurements remain read-only. Uninstrumented
wall/CPU samples are separate from diagnostic nested spans. A test-only segment
memo ablation retains the actual BPE result and never substitutes native IDs.
Output replay uses the real FastIncrementalDetokenizer with prescribed IDs; it
does not execute a model, sampler, asynchronous CPU platform or HTTP service.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import platform
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests"), str(ROOT / "scripts")]


def timed(call, *args, **kwargs):
    cpu = time.thread_time_ns()
    start = time.perf_counter_ns()
    value = call(*args, **kwargs)
    end = time.perf_counter_ns()
    return {
        "wall_ms": (end - start) / 1e6,
        "thread_cpu_ms": (time.thread_time_ns() - cpu) / 1e6,
    }, value


def aggregate(samples):
    values = [sample["wall_ms"] for sample in samples]
    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "min_ms": min(values),
        "max_ms": max(values),
        "samples": samples,
    }


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Spans:
    """Nested inclusive/exclusive wall spans; diagnostic overhead is retained."""

    def __init__(self):
        self.stack = []
        self.values = {}

    def wrap(self, name, call):
        @functools.wraps(call)
        def invoke(*args, **kwargs):
            current = [time.perf_counter_ns(), 0]
            self.stack.append(current)
            try:
                return call(*args, **kwargs)
            finally:
                elapsed = time.perf_counter_ns() - current[0]
                self.stack.pop()
                if self.stack:
                    self.stack[-1][1] += elapsed
                row = self.values.setdefault(
                    name, {"calls": 0, "inclusive_ms": 0, "exclusive_ms": 0}
                )
                row["calls"] += 1
                row["inclusive_ms"] += elapsed / 1e6
                row["exclusive_ms"] += (elapsed - current[1]) / 1e6

        return invoke


def calibration(trials):
    rows = []
    for _ in range(trials):
        spans = Spans()
        plain = lambda: None
        observed = spans.wrap("noop", plain)
        base, _ = timed(lambda plain=plain: [plain() for _ in range(10000)])
        probe, _ = timed(lambda observed=observed: [observed() for _ in range(10000)])
        rows.append(
            {
                "calls": 10000,
                "plain": base,
                "observed": probe,
                "increment_per_call_ms": (probe["wall_ms"] - base["wall_ms"]) / 10000,
            }
        )
    return {
        "empty_span_calibration": rows,
        "timer_noop": aggregate([timed(lambda: None)[0] for _ in range(1000)]),
        "scope": "Empty single-thread calls only; no mechanical subtraction from request timings.",
    }


def input_measurements(native, mixed, frontend, trials):
    from mixed_tokenizer import transport
    from mixed_tokenizer.frontend import serialize_envelope

    cases = [(f"repeat_{length}", " a" * length) for length in (64, 512, 3500, 7000)]
    # Distinct alphabetic words preserve native pre-tokenizer boundaries while
    # avoiding a false claim that a repeated two-byte input models all prompts.
    words = []
    for number in range(3500):
        chars = []
        for _ in range(5):
            chars.append(chr(97 + number % 26))
            number //= 26
        words.append("".join(chars))
    cases.append(("distinct_3500_words", " " + " ".join(words)))
    rows, prompts = [], {}
    for name, text in cases:
        prepared = frontend.prepare_text(text)
        envelope = serialize_envelope(prepared)
        expected = native.encode(text, add_special_tokens=False)
        assert mixed.encode(envelope, add_special_tokens=False) == expected
        if name.startswith("repeat_"):
            assert len(expected) == int(name.split("_")[1])
            prompts[len(expected)] = expected
        ordinary = [
            segment["bytes_b64"]
            for segment in prepared["segments"]
            if segment["kind"] == "ordinary"
        ]
        row = {
            "case": name,
            "actual_input_ids": len(expected),
            "raw_utf8_bytes": len(text.encode()),
            "envelope_ascii_bytes": len(envelope),
            "outer_request_json_bytes": len(
                json.dumps({"prompt": envelope}, separators=(",", ":")).encode()
            ),
            "ordinary_segments": len(ordinary),
            "distinct_ordinary_segments": len(set(ordinary)),
            "native_tokenizer_class": type(native).__name__,
            "mixed_tokenizer_class": type(mixed).__name__,
            "samples": {},
            "instrumented_mixed_encode": [],
            "memo_ablation": [],
        }
        # Warm the native Rust BPE's existing cache. Mixed has no segment memo
        # in production; its unchanged code runs on every repeated segment.
        calls = {
            "trusted_prepare": functools.partial(frontend.prepare_text, text),
            "trusted_serialize": functools.partial(serialize_envelope, prepared),
            "trusted_prepare_and_serialize": lambda text=text: serialize_envelope(
                frontend.prepare_text(text)
            ),
            "native_encode": functools.partial(
                native.encode, text, add_special_tokens=False
            ),
            "mixed_encode": functools.partial(
                mixed.encode, envelope, add_special_tokens=False
            ),
            "native_service_call": functools.partial(
                native, text, add_special_tokens=False
            ),
            "mixed_service_call": functools.partial(
                mixed, envelope, add_special_tokens=False
            ),
        }
        for label, call in calls.items():
            samples = []
            for _ in range(trials):
                timing, value = timed(call)
                # All oracles run after each timed function has returned.
                if label.endswith("encode"):
                    assert value == expected
                elif label.endswith("service_call"):
                    assert value["input_ids"] == expected
                elif label == "trusted_prepare":
                    assert value == prepared
                else:
                    assert value == envelope
                samples.append(timing)
            row["samples"][label] = aggregate(samples)
        for _ in range(trials):
            spans = Spans()
            with ExitStack() as stack:
                for owner, attr, label in (
                    (transport, "parse_json", "inner_JSON_parse"),
                    (transport, "decode_bytes", "base64_validate_decode"),
                    (mixed.mixed._bpe, "encode_segment", "Python_ByteBPE"),
                ):
                    stack.enter_context(
                        patch.object(
                            owner, attr, spans.wrap(label, getattr(owner, attr))
                        )
                    )
                timing, value = timed(mixed.encode, envelope, add_special_tokens=False)
            assert value == expected
            row["instrumented_mixed_encode"].append(
                {
                    "total": timing,
                    "spans": spans.values,
                    "other_and_probe_ms": timing["wall_ms"]
                    - sum(v["exclusive_ms"] for v in spans.values.values()),
                }
            )
        original = mixed.mixed._bpe.encode_segment

        @functools.lru_cache(maxsize=4096)
        def memo(data, _original=original):
            return tuple(_original(data))

        def memo_adapter(data, _memo=memo):
            return list(_memo(data))

        # This cache is only a benchmark ablation; no source/class is changed.
        # Store immutable IDs from the real mixed BPE, never native oracle IDs.
        for mode in ("fresh_per_request", "warm_across_requests"):
            samples = []
            with patch.object(mixed.mixed._bpe, "encode_segment", memo_adapter):
                if mode == "warm_across_requests":
                    mixed.encode(envelope, add_special_tokens=False)
                for _ in range(trials):
                    if mode == "fresh_per_request":
                        memo.cache_clear()  # Cache reset is outside this decode timing.
                    before = memo.cache_info()
                    timing, value = timed(
                        mixed.encode, envelope, add_special_tokens=False
                    )
                    after = memo.cache_info()
                    assert value == expected
                    samples.append(
                        {
                            **timing,
                            "hits": after.hits - before.hits,
                            "misses": after.misses - before.misses,
                            "entries": after.currsize,
                        }
                    )
            row["memo_ablation"].append(
                {
                    "mode": mode,
                    "bound_entries": 4096,
                    "timings": aggregate(samples),
                    "not_production": True,
                    "cache_reset_outside_timing": mode == "fresh_per_request",
                }
            )
        rows.append(row)
        print(
            f"INPUT PASS {name}: ids={len(expected)}, segments={len(ordinary)}, unique={len(set(ordinary))}",
            flush=True,
        )
    return rows, prompts


def request_for(ids):
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import EngineCoreRequest

    return EngineCoreRequest(
        request_id="component-replay",
        external_req_id="component-replay",
        prompt_token_ids=ids,
        mm_features=None,
        sampling_params=SamplingParams(
            max_tokens=1000,
            temperature=0,
            skip_special_tokens=False,
            output_kind=RequestOutputKind.DELTA,
        ),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )


class StreamProbe:
    def __init__(self, stream, spans):
        self.step = spans.wrap("Rust_DecodeStream_step", stream.step)


def output_measurements(native, mixed, permutation, prompts, trials):
    from vllm.v1.engine.detokenizer import (
        FastIncrementalDetokenizer,
        uses_fast_detokenizer,
    )

    from mixed_tokenizer.frontend import TrustedOutputDecoder
    from mixed_tokenizer.transport import carrier_to_bytes

    rows = []
    for length, prompt_ids in prompts.items():
        request = request_for(prompt_ids)
        for domain, tokenizer in (("native", native), ("mixed", mixed)):
            assert uses_fast_detokenizer(tokenizer)
            row = {
                "prompt_ids": length,
                "domain": domain,
                "output_id": 15,
                "steps": 1000,
                "init": [],
                "unprobed_update_1000": [],
                "direct_decode_next_rounds": [],
                "instrumented_rounds": [],
            }
            for _ in range(trials):
                init_time, detok = timed(FastIncrementalDetokenizer, tokenizer, request)
                row["init"].append(init_time)

                def replay(detok=detok):
                    for _ in range(1000):
                        detok.update([15], False)
                        detok.get_next_output_text(False, True)
                    return detok.output_text

                timing, text = timed(replay)
                row["unprobed_update_1000"].append(timing)
                restored = (
                    TrustedOutputDecoder(permutation).feed_bytes(
                        carrier_to_bytes(text), final=True
                    )
                    if domain == "mixed"
                    else text
                )
                assert restored == "0" * 1000
                # Separate direct calls expose the first-step prompt priming
                # cost without a nested Rust-step probe. decode_next itself
                # owns DecodeStream state; Base.update's text bookkeeping is
                # intentionally absent from this separate diagnostic replay.
                direct = FastIncrementalDetokenizer(tokenizer, request)
                direct_samples, direct_parts = [], []
                for _ in range(1000):
                    timing, part = timed(direct.decode_next, 15)
                    direct_samples.append(timing)
                    direct_parts.append(part)
                direct_text = "".join(direct_parts)
                if domain == "mixed":
                    direct_text = TrustedOutputDecoder(permutation).feed_bytes(
                        carrier_to_bytes(direct_text), final=True
                    )
                assert direct_text == "0" * 1000
                row["direct_decode_next_rounds"].append(
                    {
                        "first": direct_samples[0],
                        "steps_2_to_1000": aggregate(direct_samples[1:]),
                    }
                )
                detok = FastIncrementalDetokenizer(tokenizer, request)
                spans = Spans()
                detok.stream = StreamProbe(detok.stream, spans)
                detok.decode_next = spans.wrap("Fast_decode_next", detok.decode_next)
                decoder = TrustedOutputDecoder(permutation)
                stage_samples = {
                    name: []
                    for name in (
                        "update",
                        "delta_text",
                        "carrier_to_bytes",
                        "trusted_restore",
                    )
                }
                first_stream = None
                restored_parts = []
                for step in range(1000):
                    t, _ = timed(detok.update, [15], False)
                    stage_samples["update"].append(t)
                    if step == 0:
                        first_stream = dict(spans.values["Rust_DecodeStream_step"])
                    t, text = timed(detok.get_next_output_text, False, True)
                    stage_samples["delta_text"].append(t)
                    if domain == "mixed":
                        t, raw = timed(carrier_to_bytes, text)
                        stage_samples["carrier_to_bytes"].append(t)
                        t, text = timed(decoder.feed_bytes, raw)
                        stage_samples["trusted_restore"].append(t)
                    restored_parts.append(text)
                assert "".join(restored_parts) == "0" * 1000
                assert spans.values["Rust_DecodeStream_step"]["calls"] == 1000
                assert spans.values["Fast_decode_next"]["calls"] == 1000
                row["instrumented_rounds"].append(
                    {
                        "first_Rust_stream_step": first_stream,
                        "all_Rust_stream_steps": spans.values,
                        "stages": {
                            key: aggregate(values)
                            for key, values in stage_samples.items()
                            if values
                        },
                        "first_update": stage_samples["update"][0],
                        "updates_2_to_1000": aggregate(stage_samples["update"][1:]),
                    }
                )
            row["init"] = aggregate(row["init"])
            row["unprobed_update_1000"] = aggregate(row["unprobed_update_1000"])
            rows.append(row)
            print(
                f"OUTPUT PASS {domain} prompt={length}: real FastIncrementalDetokenizer 1000-step replay",
                flush=True,
            )
    return rows


class ReadProbe:
    """Observe the production file object's actual read; preserve its context."""

    def __init__(self, stream, spans):
        self.stream = stream
        self.read = spans.wrap("actual_file_read", stream.read)

    def __enter__(self):
        self.stream.__enter__()
        return self

    def __exit__(self, *exc):
        return self.stream.__exit__(*exc)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def grammar_measurements(inputs, adapter, trials, pipeline_path):
    from benchmark_task04_pipeline import settings

    import mixed_tokenizer.grammar_runtime as runtime
    from mixed_tokenizer import codec

    config = inputs["profiles"]["P4"]
    settings(Path(config["grammar_directory"]), threads=8, enabled=False)
    shell = SimpleNamespace(
        mixed=adapter.mixed, deployment_directory=adapter.deployment_directory
    )
    registry = runtime._ArtifactRegistry(shell)
    rows = []
    for case in inputs["cases"]:
        handle = case["handles"]["P4"]["A"]
        row = {
            "case": case["name"],
            "unprobed_snapshot": [],
            "instrumented_snapshot": [],
        }
        for _ in range(trials):
            registry._snapshots.clear()
            t, expected = timed(registry.snapshot, shell, handle)
            row["unprobed_snapshot"].append(t)
            registry._snapshots.clear()
            spans = Spans()
            fdopen = runtime.os.fdopen
            with ExitStack() as stack:
                # digest_json resolves canonical_json in codec's globals;
                # snapshot serialization resolves the separate runtime alias.
                # Track both so canonical-for-checksum is a child of digest,
                # leaving hash/hexdigest in digest's exclusive residual.
                stack.enter_context(
                    patch.object(
                        codec,
                        "canonical_json",
                        spans.wrap(
                            "canonical_payload_for_checksum", codec.canonical_json
                        ),
                    )
                )
                for attr in (
                    "parse_json",
                    "digest_json",
                    "canonical_json",
                    "_read_envelope",
                    "_load_grammar",
                ):
                    stack.enter_context(
                        patch.object(
                            runtime, attr, spans.wrap(attr, getattr(runtime, attr))
                        )
                    )
                stack.enter_context(
                    patch.object(
                        runtime.os,
                        "fdopen",
                        lambda *a, _fdopen=fdopen, _spans=spans, **k: ReadProbe(
                            _fdopen(*a, **k), _spans
                        ),
                    )
                )
                t, observed = timed(registry.snapshot, shell, handle)
            assert observed == expected
            row["instrumented_snapshot"].append({"total": t, "spans": spans.values})
        row["unprobed_snapshot"] = aggregate(row["unprobed_snapshot"])
        rows.append(row)
    prior = json.loads(pipeline_path.read_text())
    assert prior["status"] == "PASS"
    return {
        "fresh_snapshot_with_resident_profile": rows,
        "reused_native_compile_stage_measurements": {
            "source": str(pipeline_path),
            "sha256": sha(pipeline_path),
            "rows": [
                row
                for row in prior["online_import_diagnostics"]
                if row["profile"] == "P4"
            ],
            "not_rerun": True,
            "note": "Existing true native Plan parse/validate/index/cache calls retained; pure Python Plan parse diagnostic is not additional production work.",
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", type=Path, default=ROOT / "artifacts/t04e/inputs/inputs.json"
    )
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=ROOT / "artifacts/t04e/pipeline-run1/measurements.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    if args.trials < 5 or not __debug__:
        parser.error("at least five trials and enabled assertions are required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    import xgrammar as xgr
    from benchmark_task03_rule_cache import actual_native_library
    from vllm.tokenizers.hf import CachedHfTokenizer

    from mixed_tokenizer.build import load_trusted_mapping
    from mixed_tokenizer.frontend import TrustedFrontend
    from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

    inputs = json.loads(args.inputs.read_text())
    config = inputs["profiles"]["P4"]
    adapter = MixedVllmTokenizer(Path(config["deployment"]) / "tokenizer")
    mapping = load_trusted_mapping(
        Path(inputs["base"]["profiles"]["P4"]["trusted_map"]),
        profile_id=adapter.mixed.profile_id,
        artifact_digest=adapter.mixed.artifact_digest,
        permutation_commitment=adapter.mixed.permutation_commitment,
    )
    frontend = TrustedFrontend(
        Path(inputs["base"]["source_dir"]),
        mapping,
        profile_id=adapter.mixed.profile_id,
        artifact_digest=adapter.mixed.artifact_digest,
        permutation_commitment=adapter.mixed.permutation_commitment,
    )
    native = CachedHfTokenizer.from_pretrained(
        inputs["base"]["source_dir"], local_files_only=True
    )
    report = {
        "status": "RUNNING",
        "trials": args.trials,
        "platform": platform.platform(),
        "native_library": actual_native_library(),
        "xgrammar_module": xgr.__file__,
        "source_sha256": {
            str(Path(__file__).relative_to(ROOT)): sha(__file__),
            **{
                str(path.relative_to(ROOT)): sha(path)
                for path in (ROOT / "src/mixed_tokenizer").glob("*.py")
            },
        },
        "scope": "Isolated synchronous host components; no HTTP, model, sampler, device or asynchronous platform.",
        "notes": [
            "No component percentage of observed HTTP TTFT/TPOT is claimed from isolated samples.",
            "Nested spans are inclusive/exclusive; never add parent and child times.",
            "Initialization of tokenizer/trusted frontend is outside request timers.",
            "Input native BPE cache is warm; mixed production BPE has no memo.",
            "DecodeStream initialization and first update are separate; prescribed output IDs are not model inference.",
        ],
    }
    try:
        report["probe_calibration"] = calibration(args.trials)
        report["input"], prompts = input_measurements(
            native, adapter, frontend, args.trials
        )
        report["output"] = output_measurements(
            native, adapter, mapping, prompts, args.trials
        )
        report["grammar"] = grammar_measurements(
            inputs, adapter, args.trials, args.pipeline
        )
        for path, digest in report["source_sha256"].items():
            assert sha(ROOT / path) == digest
        report["status"] = "PASS"
    except BaseException as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
