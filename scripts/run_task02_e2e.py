"""Cold-start native and mixed vLLM servers and compare real model execution.

No model runner, sampler, or HTTP handler is mocked. The native run is a test
oracle only; the mixed service directory contains no original tokenizer/map.
"""

from __future__ import annotations

import argparse
import codecs
import concurrent.futures
import contextlib
import datetime
import hashlib
import importlib.metadata
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.tiny_model import verify_tiny_model
from mixed_tokenizer.transport import carrier_to_bytes


def source_hashes():
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for directory in ("src", "scripts")
        for path in sorted((ROOT / directory).rglob("*.py"))
    }


def engine_evidence():
    """Bind the tested engine and its one CPU platform fix explicitly."""
    import vllm

    checkout = Path(vllm.__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=checkout, text=True
    ).strip()
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "HEAD"], cwd=checkout, text=True
    ).splitlines()
    if commit != "5df63a7203cdb9328d824a27b682e77c7b9928be":
        raise RuntimeError("E2E requires the fixed vLLM source commit")
    if changed != ["vllm/utils/cpu_triton_utils.py"]:
        raise RuntimeError("unexpected changes in the vLLM source checkout")
    return {
        "commit": commit,
        "checkout": str(checkout),
        "modified_files_sha256": {
            name: hashlib.sha256((checkout / name).read_bytes()).hexdigest()
            for name in changed
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("vllm", "torch", "transformers", "tokenizers")
        },
    }


def request_json(base, path, payload=None):
    data = canonical_json(payload) if payload is not None else None
    request = urllib.request.Request(
        base + path, data=data, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read(2048).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {detail}") from error


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def server(command, environment, logfile):
    with open(logfile, "w") as log:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            port = command[command.index("--port") + 1]
            base = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + 240
            while True:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"server exited before readiness; inspect {logfile}"
                    )
                try:
                    request_json(base, "/v1/models")
                    break
                except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"server readiness timed out; inspect {logfile}"
                        )
                    time.sleep(0.25)
            yield base, process.pid
        finally:
            import psutil

            def signal_group(sig):
                try:
                    os.killpg(process.pid, sig)
                except ProcessLookupError:
                    pass

            def group_survivors():
                survivors = []
                for child in psutil.process_iter(("pid", "status")):
                    if child.pid == process.pid:
                        continue
                    try:
                        if (
                            child.status() != psutil.STATUS_ZOMBIE
                            and os.getpgid(child.pid) == process.pid
                        ):
                            survivors.append(child.pid)
                    except (ProcessLookupError, PermissionError, psutil.NoSuchProcess):
                        pass
                return survivors

            # Let a live API process perform its own graceful EngineCore and
            # resource-tracker teardown. If the parent already died, signal the
            # whole owned group immediately so orphaned children cannot escape.
            if process.poll() is None:
                try:
                    process.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    signal_group(signal.SIGTERM)
            else:
                signal_group(signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                signal_group(signal.SIGKILL)
                process.wait(timeout=10)

            # Children may finish just after the API parent. Give graceful
            # teardown a short window, then kill only remaining group members.
            deadline = time.monotonic() + 5
            while group_survivors() and time.monotonic() < deadline:
                time.sleep(0.05)
            if group_survivors():
                signal_group(signal.SIGKILL)


def completion(base, prompt, *, stream=False, **overrides):
    payload = {
        "model": "mixed-tiny",
        "prompt": prompt,
        "max_tokens": 12,
        "temperature": 0,
        "seed": 19,
        "ignore_eos": True,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream": stream,
    }
    payload.update(overrides)
    if not stream:
        body = request_json(base, "/v1/completions", payload)
        choice = body["choices"][0]
        return {
            "id": body["id"],
            "text": choice["text"],
            "ids": choice["token_ids"],
            "prompt_ids": choice.get("prompt_token_ids", body.get("prompt_token_ids")),
            "finish_reason": choice["finish_reason"],
            "frames": [choice["text"]],
        }
    request = urllib.request.Request(
        base + "/v1/completions",
        data=canonical_json(payload),
        headers={"Content-Type": "application/json"},
    )
    result = {
        "id": None,
        "text": "",
        "ids": [],
        "prompt_ids": None,
        "finish_reason": None,
        "frames": [],
    }
    done = False
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            if line.strip() == b"data: [DONE]":
                done = True
                break
            chunk = json.loads(line[6:])
            result["id"] = chunk.get("id", result["id"])
            if "error" in chunk:
                raise RuntimeError("server returned an SSE error")
            if not chunk.get("choices"):
                continue
            choice = chunk["choices"][0]
            result["text"] += choice["text"]
            result["frames"].append(choice["text"])
            result["ids"].extend(choice.get("token_ids") or [])
            result["prompt_ids"] = (
                choice.get("prompt_token_ids") or result["prompt_ids"]
            )
            result["finish_reason"] = (
                choice.get("finish_reason") or result["finish_reason"]
            )
    if not done or result["finish_reason"] is None:
        raise RuntimeError("SSE response is incomplete")
    return result


def completion_batch(base, prompts):
    """One native HTTP batch request, distinct from concurrent single requests."""
    response = request_json(
        base,
        "/v1/completions",
        {
            "model": "mixed-tiny",
            "prompt": prompts,
            "max_tokens": 12,
            "temperature": 0,
            "seed": 19,
            "ignore_eos": True,
            "skip_special_tokens": False,
            "return_token_ids": True,
        },
    )
    return sorted(response["choices"], key=lambda choice: choice["index"])


def run_cases(args):
    if not __debug__:
        raise RuntimeError(
            "E2E evidence requires assertions enabled; do not use -O/PYTHONOPTIMIZE"
        )
    args.logs.mkdir(parents=True, exist_ok=True)
    model_manifest = verify_tiny_model(args.native_model)
    native_hash = model_manifest["weights_sha256"]
    mixed_weight = args.deployment / "model/model.safetensors"
    assert hashlib.sha256(mixed_weight.read_bytes()).hexdigest() == native_hash
    for name in ("config.json", "generation_config.json"):
        assert (args.native_model / name).read_bytes() == (
            args.deployment / "model" / name
        ).read_bytes()
    runtime = MixedTokenizer.from_file(
        args.deployment / "tokenizer/mixed_tokenizer.json"
    )
    mapping = load_trusted_mapping(
        args.trusted_map,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    frontend = TrustedFrontend(
        args.source_dir,
        mapping,
        profile_id=runtime.profile_id,
        artifact_digest=runtime.artifact_digest,
        permutation_commitment=runtime.permutation_commitment,
    )
    from tokenizers import Tokenizer

    reference = Tokenizer.from_file(str(args.source_dir / "tokenizer.json"))
    texts = [
        "Explain a unit test in one sentence.",
        "中文与emoji🙂，Cafe\u0301，换行\n末尾。",
        "a<|im_end|>b<|fim_prefix|>c<|fim_suffix|>",
        frontend.render_chat(
            [
                {"role": "system", "content": "Answer briefly."},
                {"role": "user", "content": "你好，请输出一个词。"},
            ]
        ),
    ]
    envelopes = [serialize_envelope(frontend.prepare_text(text)) for text in texts]
    # Original IDs are computed only by this independent test oracle. They are
    # never submitted as prompts to either server.
    expected_prompt_ids = [reference.encode(text).ids for text in texts]
    forced_special = min(
        runtime.special_ids - set(runtime.control_ids["generation_eos"])
    )
    forced_added = min(runtime.added_ids - runtime.special_ids)
    forced_conditions = [
        (forced_special, False),
        (forced_special, True),
        (forced_added, True),
    ]
    records = []
    report = {
        "task": "T02_REAL_VLLM_E2E",
        "status": "RUNNING",
        "records": records,
        "weight_sha256": native_hash,
        "profile_id": runtime.profile_id,
        "artifact_sha256": runtime.artifact_digest,
        "model_runner_mocked": False,
        "sampler_mocked": False,
        "training_weights_used": False,
        "target_27B_NPU_verified": False,
        "engine": engine_evidence(),
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_sha256": source_hashes(),
    }
    try:
        native_port = free_port()
        native_command = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(args.native_model.resolve()),
            "--served-model-name",
            "mixed-tiny",
            "--host",
            "127.0.0.1",
            "--port",
            str(native_port),
            "--dtype",
            "float32",
            "--max-model-len",
            "512",
            "--max-num-seqs",
            "4",
            "--max-num-batched-tokens",
            "512",
            "--enforce-eager",
        ]
        native_environment = service_environment() | {"VLLM_PLUGINS": ""}
        report["native_command"] = native_command
        with server(native_command, native_environment, args.logs / "native.log") as (
            base,
            pid,
        ):
            report["native_pid"] = pid
            native = [completion(base, text) for text in texts]
            native_stream = completion(base, texts[1], stream=True)
            native_skip = completion(base, texts[2], skip_special_tokens=True)
            native_batch = completion_batch(base, texts[:2])
            native_eos = [
                completion(base, texts[0], allowed_token_ids=[tid], ignore_eos=False)
                for tid in runtime.control_ids["generation_eos"]
            ]
            native_forced = [
                completion(
                    base,
                    texts[0],
                    allowed_token_ids=[tid],
                    skip_special_tokens=skip,
                    max_tokens=2,
                )
                for tid, skip in forced_conditions
            ]
            stop_id = native[0]["ids"][0]
            native_stop = completion(base, texts[0], stop_token_ids=[stop_id])
        mixed_command = service_command(args.deployment, free_port())
        report["mixed_command"] = mixed_command
        with server(mixed_command, service_environment(), args.logs / "mixed.log") as (
            base,
            pid,
        ):
            report["mixed_pid"] = pid
            mixed = [completion(base, envelope) for envelope in envelopes]
            mixed_stream = completion(base, envelopes[1], stream=True)
            mixed_skip = completion(base, envelopes[2], skip_special_tokens=True)
            mixed_batch = completion_batch(base, envelopes[:2])
            mixed_eos = [
                completion(
                    base, envelopes[0], allowed_token_ids=[tid], ignore_eos=False
                )
                for tid in runtime.control_ids["generation_eos"]
            ]
            mixed_forced = [
                completion(
                    base,
                    envelopes[0],
                    allowed_token_ids=[tid],
                    skip_special_tokens=skip,
                    max_tokens=2,
                )
                for tid, skip in forced_conditions
            ]
            mixed_stop = completion(base, envelopes[0], stop_token_ids=[stop_id])
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                concurrent_results = list(
                    pool.map(lambda prompt: completion(base, prompt), envelopes[:2])
                )
            for i, item in enumerate(concurrent_results):
                assert item["ids"] == mixed[i]["ids"], (
                    "concurrent request isolation failed"
                )
            records.append(
                {
                    "test": "concurrent_request_isolation",
                    "result": "PASS",
                    "requests": 2,
                }
            )
            # Rejected requests must never reach an unadapted native path.
            for payload in (
                {"model": "mixed-tiny", "prompt": "ordinary plaintext"},
                {"model": "mixed-tiny", "prompt": [1, 2, 3]},
                {"model": "mixed-tiny", "prompt": envelopes[0], "stop": "plain stop"},
                {
                    "model": "mixed-tiny",
                    "prompt": envelopes[0],
                    "structured_outputs": {"choice": ["yes"]},
                },
                {
                    "model": "mixed-tiny",
                    "prompt": envelopes[0].replace(
                        runtime.profile_id, "00000000-0000-4000-8000-000000000000"
                    ),
                },
            ):
                try:
                    request_json(base, "/v1/completions", payload)
                except urllib.error.HTTPError as error:
                    assert error.code == 400, (error.code, error.read())
                else:
                    raise AssertionError("unsupported request was accepted")
            records.append(
                {
                    "test": "service_rejects_unsupported_inputs",
                    "result": "PASS",
                    "requests": 5,
                }
            )

        for index, (original, obfuscated) in enumerate(zip(native, mixed, strict=True)):
            assert original["prompt_ids"] == expected_prompt_ids[index]
            assert obfuscated["prompt_ids"] == expected_prompt_ids[index]
            assert original["ids"] == obfuscated["ids"], "model-generated IDs differ"
            raw = b"".join(runtime.token_bytes(tid) for tid in obfuscated["ids"])
            assert carrier_to_bytes(obfuscated["text"]) == raw
            decoder = TrustedOutputDecoder(mapping)
            restored = decoder.feed_bytes(raw, final=True)
            full_decode = reference.decode(original["ids"], skip_special_tokens=False)
            assert restored == full_decode
            display_boundary = original["text"] != full_decode
            if display_boundary:
                # Native DecodeStream can hold an incomplete final UTF-8 suffix.
                # Keep bytes intact and diagnose, rather than deleting output.
                utf8 = codecs.getincrementaldecoder("utf-8")(errors="replace")
                committed = utf8.decode(mapping.restore(raw), final=False)
                pending = utf8.getstate()[0]
                assert pending and original["text"] == committed, (
                    "unexplained native display difference"
                )
                assert full_decode == committed + utf8.decode(b"", final=True)
            records.append(
                {
                    "test": f"real_model_case_{index}",
                    "result": "PASS",
                    "prompt_ids": original["prompt_ids"],
                    "generated_ids": original["ids"],
                    "output_byte_count": len(raw),
                    "native_incomplete_final_UTF8_display_boundary": display_boundary,
                }
            )
        assert native_stream["ids"] == mixed_stream["ids"] == native[1]["ids"]
        stream_decoder = TrustedOutputDecoder(mapping)
        restored_frames = [
            stream_decoder.feed_bytes(carrier_to_bytes(frame))
            for frame in mixed_stream["frames"]
        ]
        restored_frames.append(stream_decoder.finish())
        assert "".join(restored_frames) == reference.decode(
            native_stream["ids"], skip_special_tokens=False
        )
        records.append(
            {
                "test": "real_SSE_incremental_restoration",
                "result": "PASS",
                "frames": len(mixed_stream["frames"]),
                "token_ids": mixed_stream["ids"],
            }
        )
        assert native_skip["ids"] == mixed_skip["ids"]
        filtered = b"".join(
            runtime.token_bytes(tid)
            for tid in mixed_skip["ids"]
            if tid not in runtime.special_ids
        )
        assert carrier_to_bytes(mixed_skip["text"]) == filtered
        assert TrustedOutputDecoder(mapping).feed_bytes(
            filtered, final=True
        ) == reference.decode(native_skip["ids"], skip_special_tokens=True)
        records.append(
            {
                "test": "real_skip_special_filter",
                "result": "PASS",
                "token_ids": mixed_skip["ids"],
            }
        )
        for (tid, skip), original, obfuscated in zip(
            forced_conditions, native_forced, mixed_forced, strict=True
        ):
            assert original["ids"] == obfuscated["ids"] == [tid, tid]
            expected = (
                b""
                if skip and tid in runtime.special_ids
                else runtime.token_bytes(tid) * 2
            )
            assert carrier_to_bytes(obfuscated["text"]) == expected
            assert (
                TrustedOutputDecoder(mapping).feed_bytes(expected, final=True)
                == original["text"]
            )
        records.append(
            {
                "test": "real_special_and_non_special_added_filter_branches",
                "result": "PASS",
                "conditions": forced_conditions,
                "sampling_condition": "native allowed_token_ids; actual model and sampler",
            }
        )
        assert native_stop["ids"] == mixed_stop["ids"]
        assert native_stop["finish_reason"] == mixed_stop["finish_reason"] == "stop"
        assert carrier_to_bytes(mixed_stop["text"]) == b""
        records.append(
            {"test": "native_stop_token_id", "result": "PASS", "stop_id": stop_id}
        )
        assert len(native_batch) == len(mixed_batch) == 2
        for index, (original, obfuscated) in enumerate(
            zip(native_batch, mixed_batch, strict=True)
        ):
            assert (
                original["token_ids"] == obfuscated["token_ids"] == native[index]["ids"]
            )
            assert (
                original["prompt_token_ids"]
                == obfuscated["prompt_token_ids"]
                == expected_prompt_ids[index]
            )
            assert carrier_to_bytes(obfuscated["text"]) == b"".join(
                runtime.token_bytes(tid) for tid in obfuscated["token_ids"]
            )
        records.append(
            {"test": "native_multi_prompt_HTTP_batch", "result": "PASS", "prompts": 2}
        )
        for tid, original, obfuscated in zip(
            runtime.control_ids["generation_eos"], native_eos, mixed_eos, strict=True
        ):
            assert original["finish_reason"] == obfuscated["finish_reason"] == "stop"
            assert original["ids"] == obfuscated["ids"]
            assert not obfuscated["text"]
        records.append(
            {
                "test": "native_generation_EOS_roles",
                "result": "PASS",
                "eos_ids": list(runtime.control_ids["generation_eos"]),
                "sampling_condition": "native allowed_token_ids forces each EOS; model forward remains real",
            }
        )
        if source_hashes() != report["source_sha256"]:
            raise RuntimeError("prototype sources changed during E2E execution")
        if engine_evidence() != report["engine"]:
            raise RuntimeError("engine sources changed during E2E execution")
        report["status"] = "PASS"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["logs_sha256"] = {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(args.logs.glob("*.log"))
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"{report['status']}: {args.report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path)
    parser.add_argument("--native-model", required=True, type=Path)
    parser.add_argument("--deployment", required=True, type=Path)
    parser.add_argument("--trusted-map", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--logs", required=True, type=Path)
    args = parser.parse_args()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps({"task": "T02_REAL_VLLM_E2E", "status": "RUNNING"}) + "\n"
    )
    try:
        run_cases(args)
    except Exception as error:
        report = json.loads(args.report.read_text())
        report.update(status="FAILED", error=f"{type(error).__name__}: {error}")
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        raise


if __name__ == "__main__":
    main()
