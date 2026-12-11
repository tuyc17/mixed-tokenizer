"""Stage-4 real CPU HTTP validation for Scheme-3 dual backends.

Trusted construction happens in this driver. Owned local services receive only
model/mixed deployment files, opaque handles, and the selected mgram/lgram
artifacts. Model execution and sampling are real; only the dedicated fault
service wraps post-consume acceptance with one-shot test failures.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import xgrammar as xgr
from run_task02_e2e import completion, free_port, request_json, server

from mixed_tokenizer.build import load_trusted_mapping
from mixed_tokenizer.frontend import (
    TrustedFrontend,
    TrustedOutputDecoder,
    serialize_envelope,
)
from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.grammar_runtime import MixedGrammarCompiler
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar
from mixed_tokenizer.runtime import MixedTokenizer
from mixed_tokenizer.service import service_command, service_environment
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

VOCAB_SIZE = 248320
PLAINTEXT_PROBE = "STAGE4_PRIVATE_PLAINTEXT_7F31C9"
EXCEPTION_PROBE = "Stage-4 private injected exception"
PROBES = (
    b"multipleOf",
    b"byte_permutation",
    b"source-qwen38-27b",
    b"<tool>",
    PLAINTEXT_PROBE.encode(),
    EXCEPTION_PROBE.encode(),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_evidence(path: Path) -> dict:
    return {
        "path": str(path),
        "head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=path, text=True
        ).strip(),
        "modified_tracked": subprocess.check_output(
            ["git", "diff", "--name-only"], cwd=path, text=True
        ).splitlines(),
    }


class Stage4Driver:
    def __init__(self, output: Path):
        self.output = output
        self.grammars = output / "grammars"
        self.logs = output / "logs"
        self.grammars.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.bundle = ROOT / "artifacts/t03/e2e/P6"
        self.deployment = self.bundle / "service"
        self.source = ROOT / "artifacts/t03/source-qwen38-27b"
        self.adapter = MixedVllmTokenizer(self.deployment / "tokenizer")
        self.runtime = MixedTokenizer.from_file(
            self.deployment / "tokenizer/mixed_tokenizer.json"
        )
        generation = json.loads(
            (self.deployment / "model/generation_config.json").read_text()
        )
        eos = generation["eos_token_id"]
        self.generation_eos = set(eos if isinstance(eos, list) else [eos])
        self.mapping = load_trusted_mapping(
            self.bundle / "trusted-bundle/trusted/byte_permutation.json",
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            permutation_commitment=self.runtime.permutation_commitment,
        )
        self.frontend = TrustedFrontend(
            self.source,
            self.mapping,
            profile_id=self.runtime.profile_id,
            artifact_digest=self.runtime.artifact_digest,
            permutation_commitment=self.runtime.permutation_commitment,
        )
        self.prompt = serialize_envelope(
            self.frontend.prepare_text(
                "Return a result conforming to the supplied constraint."
            )
        )
        self.environment = service_environment()
        self.environment.update(
            {
                "MIXED_GRAMMAR_DIRECTORY": str(self.grammars),
                "MIXED_GRAMMAR_MAX_THREADS": "1",
                "MIXED_GRAMMAR_RULE_CACHE": "0",
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
            }
        )
        self.environment.pop("MIXED_GRAMMAR_REFERENCE", None)
        # The trusted client-side oracle and the child service must read the
        # same immutable handle registry, while remaining separate processes.
        for key in (
            "MIXED_GRAMMAR_DIRECTORY",
            "MIXED_GRAMMAR_MAX_THREADS",
            "MIXED_GRAMMAR_RULE_CACHE",
            "MIXED_GRAMMAR_DEBUG_VALIDATION",
        ):
            os.environ[key] = self.environment[key]
        self.oracle_bridge = Path(
            os.environ.get(
                "SCHEME3_TINY_BRIDGE",
                ROOT.parent
                / ".offline-llguidance/target/debug/examples/tiny_model_bridge",
            )
        )
        assert self.oracle_bridge.is_file(), self.oracle_bridge
        self.report = {
            "task": "SCHEME3_STAGE4_REAL_HTTP",
            "status": "RUNNING",
            "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
            "scope": "owned loopback CPU services; not a production rollout",
            "model_execution_mocked": False,
            "sampler_mocked": False,
            "model_quality_evidence": False,
            "production_rollout_approval": False,
            "resource_cleanup_gate_open": None,
            "native_oracle_role": "trusted calibration only; not deployed-path evidence",
            "native_oracle_bridge_sha256": sha256(self.oracle_bridge),
            "deployment": str(self.deployment),
            "model_sha256": sha256(self.deployment / "model/model.safetensors"),
            "mixed_artifact_sha256": sha256(
                self.deployment / "tokenizer/mixed_tokenizer.json"
            ),
            "driver_sha256": sha256(Path(__file__)),
            "implementation_sha256": {
                "service_guard": sha256(ROOT / "src/mixed_tokenizer/service_guard.py"),
                "grammar_build": sha256(ROOT / "src/mixed_tokenizer/grammar_build.py"),
                "llguidance_build": sha256(
                    ROOT / "src/mixed_tokenizer/llguidance_build.py"
                ),
                "engine_process_utils": sha256(
                    ROOT.parent / "vllm/vllm/v1/engine/utils.py"
                ),
            },
            "provenance": {
                "mixed_tokenizer": git_evidence(ROOT),
                "vllm": git_evidence(ROOT.parent / "vllm"),
            },
            "builds": {},
            "services": [],
            "generations": [],
            "request_failures": [],
            "fault_events": [],
        }
        self.cases = {}
        self.native_grammars = {}
        self.xg_compiler = MixedGrammarCompiler(self.adapter, VOCAB_SIZE)
        self.llg_compiler = MixedLLGuidanceCompiler(self.adapter, VOCAB_SIZE)
        self.xg_compiled = {}

    def save(self):
        (self.output / "results.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def build(self, name, kind, source, backend="auto"):
        built = build_grammar(
            self.source,
            self.deployment / "tokenizer/mixed_tokenizer.json",
            self.bundle / "trusted-bundle/trusted/byte_permutation.json",
            self.deployment / "tokenizer/grammar_profile.json",
            kind,
            source,
            self.grammars,
            backend=backend,
        )
        self.cases[name] = built
        self.native_grammars[name] = (
            serialize_llguidance_grammar(kind, source, normalize_frontend_options(kind))
            if built["backend"] == "guidance"
            else None
        )
        self.report["builds"][name] = {
            key: built.get(key)
            for key in ("backend", "selection", "fallback_reason", "handle", "path")
        }
        self.save()
        return built

    def build_all(self):
        self.build("mgram_regex", "regex", "(ab|ac)*d")
        self.build(
            "lgram_number",
            "json_schema",
            {"type": "number", "multipleOf": 0.25},
        )
        self.build(
            "lgram_structural",
            "structural_tag",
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
        )
        self.build("fault_false", "regex", "a+", backend="guidance")
        self.build("fault_exception", "regex", "a+c*", backend="guidance")
        assert self.cases["mgram_regex"]["handle"].startswith("mgram_")
        for name in (
            "lgram_number",
            "lgram_structural",
            "fault_false",
            "fault_exception",
        ):
            assert self.cases[name]["handle"].startswith("lgram_")

    def decode(self, ids):
        mixed_bytes = b"".join(self.runtime.token_bytes(token) for token in ids)
        return TrustedOutputDecoder(self.mapping, errors="strict").feed_bytes(
            mixed_bytes, final=True
        )

    def native_replay(self, name, handle, ids):
        grammar_directory = self.output / "trusted-oracle"
        grammar_directory.mkdir(parents=True, exist_ok=True)
        grammar_path = grammar_directory / (handle + ".json")
        native_grammar = self.native_grammars[name]
        try:
            document = json.loads(native_grammar)
        except json.JSONDecodeError:
            document = None
        if not (isinstance(document, dict) and "grammars" in document):
            native_grammar = json.dumps(
                {"grammars": [{"lark_grammar": native_grammar}]},
                ensure_ascii=False,
            )
        grammar_path.write_text(native_grammar, encoding="utf-8")
        process = subprocess.Popen(
            [
                str(self.oracle_bridge),
                "--artifact",
                str(self.deployment / "tokenizer/mixed_tokenizer.json"),
                "--mapping",
                str(self.bundle / "trusted-bundle/trusted/byte_permutation.json"),
                "--source",
                str(self.source / "tokenizer.json"),
                "--grammar-file",
                str(grammar_path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        def request(value):
            assert process.stdin and process.stdout
            process.stdin.write(json.dumps(value) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                error = process.stderr.read() if process.stderr else ""
                raise RuntimeError(f"native oracle exited {process.poll()}: {error}")
            response = json.loads(line)
            if not response.get("ok"):
                raise RuntimeError("native oracle rejected replay operation")
            return response

        try:
            mixed = self.llg_compiler.create_matcher(handle)
        except BaseException:
            # Matcher construction can fail before the normal replay finally.
            process.kill()
            process.wait(timeout=10)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream:
                    stream.close()
            raise

        def compare_state(step):
            oracle = request({"op": "mask"})
            assert oracle["masks_equal"], (name, step, "native bridge")
            oracle_mask = base64.b64decode(oracle["mask_base64"], validate=True)
            deployed_mask = mixed.compute_bitmask()
            assert len(deployed_mask) == VOCAB_SIZE // 8
            # The trusted TokTrie has one internal non-model sentinel bit; the
            # deployed Python API exposes exactly the 248320 model positions.
            assert len(oracle_mask) == ((VOCAB_SIZE + 1 + 31) // 32) * 4
            model_mask = oracle_mask[: len(deployed_mask)]
            if model_mask != deployed_mask:
                differences = []
                for token_id in range(VOCAB_SIZE):
                    offset, bit = divmod(token_id, 8)
                    oracle_allowed = bool(model_mask[offset] & (1 << bit))
                    deployed_allowed = bool(deployed_mask[offset] & (1 << bit))
                    if oracle_allowed != deployed_allowed:
                        differences.append((token_id, oracle_allowed, deployed_allowed))
                raise AssertionError((name, step, "bridge/deployed", differences[:64]))
            status = request({"op": "accepting"})
            assert status["accepting"] == status["native_accepting"]
            assert status["accepting"] == mixed.is_accepting()
            return status["native_accepting"]

        mask_steps = 0
        native_accepting = False
        try:
            assert process.stdout
            line = process.stdout.readline()
            if not line:
                error = process.stderr.read() if process.stderr else ""
                raise RuntimeError(f"native oracle startup failed: {error}")
            ready = json.loads(line)
            assert ready.get("ok") and ready.get("ready"), ready
            for token in ids:
                compare_state(mask_steps)
                mask_steps += 1
                request({"op": "consume", "id": token})
                assert mixed.consume_tokens([token]), (
                    name,
                    mask_steps,
                    "deployed rejection",
                )
            native_accepting = compare_state(mask_steps)
            mask_steps += 1
            return {
                "native_mask_steps": mask_steps,
                "native_accepting": native_accepting,
                "native_consume_completed": True,
                "native_mixed_accepting_equal": True,
                "native_special_token_policy": "out-of-band calibrated",
                "native_no_forcing": True,
                "native_mixed_deployed_canonical_free": True,
                "oracle_sentinel_bytes_excluded": 4,
            }
        finally:
            if process.poll() is None:
                try:
                    request({"op": "stop"})
                except Exception:  # noqa: BLE001 - cleanup must not mask replay failures
                    process.kill()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream:
                    stream.close()

    def validate(self, built, raw_ids):
        name = next(name for name, case in self.cases.items() if case is built)
        ids = list(raw_ids)
        stop_ids = []
        if ids and ids[-1] in self.generation_eos:
            stop_ids.append(ids.pop())
        handle = built["handle"]
        native = {}
        if handle.startswith("mgram_"):
            compiled = self.xg_compiled.get(handle)
            if compiled is None:
                compiled = self.xg_compiler.compile_handle(handle)
                self.xg_compiled[handle] = compiled
            matcher = xgr.GrammarMatcher(compiled)
            valid_prefix = all(matcher.accept_token(token) for token in ids)
            accepting = valid_prefix and matcher.is_completed()
        else:
            matcher = self.llg_compiler.create_matcher(handle)
            count = matcher.validate_tokens(list(ids))
            valid_prefix = count == len(ids) and not matcher.is_error()
            consumed = valid_prefix and matcher.consume_tokens(list(ids))
            accepting = bool(consumed) and matcher.is_accepting()
            native = self.native_replay(name, handle, ids)
        return {
            "valid_prefix": valid_prefix,
            "accepting": accepting,
            "token_count": len(ids),
            "raw_token_count": len(raw_ids),
            "stop_token_ids": stop_ids,
            "decoded_text": self.decode(ids),
            **native,
        }

    def reject_structural(self, label, text):
        handle = self.cases["lgram_structural"]["handle"]
        ids = self.runtime.encode_segment(text.encode().translate(self.mapping.table))
        matcher = self.llg_compiler.create_matcher(handle)
        validated = matcher.validate_tokens(list(ids))
        assert validated < len(ids), (label, validated, len(ids))
        matcher = self.llg_compiler.create_matcher(handle)
        rejected_at = None
        for index, token in enumerate(ids):
            if not matcher.consume_tokens([token]):
                rejected_at = index
                break
        assert rejected_at is not None, label
        assert matcher.is_error() or matcher.is_stopped(), label
        assert not matcher.is_accepting(), label
        record = {
            "case": label,
            "token_count": len(ids),
            "validated_prefix": validated,
            "rejected_at": rejected_at,
            "error_or_stopped": True,
            "accepting": False,
        }
        self.report.setdefault("negative_replays", []).append(record)
        self.save()

    def generate(self, name, base, *, attempts=4, max_tokens=96, stream=False):
        built = self.cases[name]
        records = []
        for attempt in range(attempts):
            result = completion(
                base,
                self.prompt,
                max_tokens=max_tokens,
                temperature=0.8,
                seed=20261123 + attempt,
                ignore_eos=False,
                stream=stream,
                structured_outputs={"serialized_grammar_handle": built["handle"]},
            )
            checked = self.validate(built, result["ids"])
            record = {
                "case": name,
                "backend": built["backend"],
                "attempt": attempt,
                "finish_reason": result["finish_reason"],
                "stream": stream,
                "frame_count": len(result["frames"]),
                **checked,
            }
            if stream:
                assert result["frames"], name
                assert result["finish_reason"] is not None, name
            self.report["generations"].append(record)
            records.append(record)
            self.save()
            if not checked["valid_prefix"]:
                raise AssertionError(f"{name}: invalid constrained prefix: {record}")
            if checked["accepting"]:
                return record
        raise AssertionError(f"{name}: no complete valid generation: {records}")

    def request(self, handle, base, max_tokens=8):
        return completion(
            base,
            self.prompt,
            max_tokens=max_tokens,
            temperature=0,
            ignore_eos=False,
            structured_outputs={"serialized_grammar_handle": handle},
        )

    def expect_failure(self, name, handle, base, *, expected_status=None):
        try:
            result = self.request(handle, base)
        except urllib.error.HTTPError as exc:
            body = exc.read(4096)
            assert exc.code in (400, 500), exc.code
            if expected_status is not None:
                assert exc.code == expected_status, (name, exc.code)
            assert not any(probe in body for probe in PROBES), body
            record = {
                "case": name,
                "transport": "HTTPError",
                "status": exc.code,
                "body_sha256": hashlib.sha256(body).hexdigest(),
            }
        except RuntimeError as exc:
            assert expected_status is None, (name, "expected HTTP status", exc)
            assert "error" in str(exc).lower(), str(exc)
            assert not any(probe in str(exc).encode() for probe in PROBES)
            record = {"case": name, "transport": "RuntimeError", "status": "error"}
        else:
            assert expected_status is None, (name, "expected HTTP 400", result)
            serialized = json.dumps(result, ensure_ascii=False).encode()
            assert not any(probe in serialized for probe in PROBES)
            assert result["finish_reason"] == "error", result
            record = {
                "case": name,
                "transport": "HTTP200",
                "status": "error",
                "token_count": len(result["ids"]),
            }
        self.report["request_failures"].append(record)
        self.save()
        return record

    def expect_plaintext_rejected(self, base, endpoint):
        try:
            if endpoint == "completions":
                completion(base, PLAINTEXT_PROBE, max_tokens=1)
            else:
                request_json(
                    base,
                    "/tokenize",
                    {"model": "mixed-tiny", "prompt": PLAINTEXT_PROBE},
                )
        except urllib.error.HTTPError as exc:
            body = exc.read(4096)
            assert exc.code == 400, (endpoint, exc.code, body)
            assert PLAINTEXT_PROBE.encode() not in body, body
            record = {
                "case": f"raw_plaintext_{endpoint}_rejected_without_echo",
                "transport": "HTTPError",
                "status": exc.code,
                "body_sha256": hashlib.sha256(body).hexdigest(),
            }
        else:
            raise AssertionError(f"raw plaintext accepted by {endpoint}")
        self.report["request_failures"].append(record)
        self.save()

    def command(self, backend="auto"):
        return service_command(
            self.deployment,
            free_port(),
            max_model_len=512,
            max_num_batched_tokens=512,
            max_num_seqs=4,
        ) + ["--structured-outputs-config", json.dumps({"backend": backend})]

    def check_log(self, path, *, allow_engine_core_dead=False):
        text = path.read_bytes()
        engine_core_dead = b"ENGINE_CORE_DEAD" in text
        assert allow_engine_core_dead or not engine_core_dead
        assert not any(probe in text for probe in PROBES)
        warning_counts = {"semaphore": 0, "shared_memory": 0}
        for match in re.finditer(
            rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects",
            text,
        ):
            warning_counts[match.group(2).decode()] += int(match.group(1))
        self.report["services"].append(
            {
                "log": str(path),
                "engine_core_dead": engine_core_dead,
                "engine_dead_error_diagnostic": b"EngineDeadError" in text,
                "privacy_probe_hits": [],
                "resource_tracker_leaked_objects": warning_counts,
                "resource_cleanup_clean": not any(warning_counts.values()),
            }
        )
        self.save()

    def run_mgram(self):
        log = self.logs / "mgram.log"
        with server(self.command(), self.environment, log) as (base, _):
            self.generate("mgram_regex", base)
            self.expect_failure(
                "mgram_service_rejects_lgram_after_lock",
                self.cases["lgram_number"]["handle"],
                base,
            )
            self.generate("mgram_regex", base)
            self.expect_plaintext_rejected(base, "completions")
            self.expect_plaintext_rejected(base, "tokenize")
        self.check_log(log)

    def run_lgram(self):
        log = self.logs / "lgram.log"
        with server(self.command(), self.environment, log) as (base, _):
            self.generate("lgram_number", base)
            self.generate("lgram_structural", base, stream=True)
            for label, text in (
                ("structural_wrong_key", '<tool>{"valux":1}</tool>'),
                ("structural_string_value", '<tool>{"value":"x"}</tool>'),
                ("structural_wrong_end", '<tool>{"value":1}</toolx>'),
            ):
                self.reject_structural(label, text)
            self.expect_failure(
                "lgram_service_rejects_mgram_after_lock",
                self.cases["mgram_regex"]["handle"],
                base,
            )
            self.generate("lgram_number", base)
            self.expect_plaintext_rejected(base, "completions")
            self.expect_plaintext_rejected(base, "tokenize")
        self.check_log(log)

    def run_structural(self):
        """Controlled tag-path evidence; not real-model trigger generation."""
        self.report["task"] = "SCHEME3_STAGE4_CONTROLLED_STRUCTURAL"
        self.report["scope"] = (
            "controlled deployed matcher and trusted native oracle; "
            "no real-model tag-trigger generation"
        )
        self.report["model_execution_used"] = False
        self.report["sampler_used"] = False
        text = '<tool>{"value":1}</tool>'
        ids = self.runtime.encode_segment(text.encode().translate(self.mapping.table))
        checked = self.validate(self.cases["lgram_structural"], ids)
        assert checked["valid_prefix"] and checked["accepting"]
        assert checked["decoded_text"] == text
        self.report["controlled_structural"] = {
            "evidence_scope": "controlled deployed matcher plus trusted native oracle",
            "real_model_trigger_generation": False,
            **checked,
        }
        for label, negative in (
            ("structural_wrong_key", '<tool>{"valux":1}</tool>'),
            ("structural_string_value", '<tool>{"value":"x"}</tool>'),
            ("structural_wrong_end", '<tool>{"value":1}</toolx>'),
        ):
            self.reject_structural(label, negative)
        self.save()

    def run_explicit(self):
        for backend, wrong, healthy in (
            ("guidance", "mgram_regex", "lgram_number"),
            ("xgrammar", "lgram_number", "mgram_regex"),
        ):
            log = self.logs / f"explicit-{backend}.log"
            with server(self.command(backend), self.environment, log) as (base, _):
                self.expect_failure(
                    f"explicit_{backend}_rejects_{wrong}",
                    self.cases[wrong]["handle"],
                    base,
                    expected_status=400,
                )
                self.generate(healthy, base)
            self.check_log(log)

    def read_fault_events(self, path):
        events = [json.loads(line) for line in path.read_text().splitlines() if line]
        self.report["fault_events"] = events
        self.save()
        return events

    def run_fault(self):
        log = self.logs / "fault.log"
        events_path = self.output / "fault-events.jsonl"
        events_path.unlink(missing_ok=True)
        environment = dict(self.environment)
        environment.update(
            {
                "STAGE4_FAULT_FALSE_HANDLE": self.cases["fault_false"]["handle"],
                "STAGE4_FAULT_EXCEPTION_HANDLE": self.cases["fault_exception"][
                    "handle"
                ],
                "STAGE4_FAULT_EVENTS": str(events_path),
            }
        )
        injection_dir = ROOT / "scripts/stage4_fault_injection"
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(injection_dir), environment.get("PYTHONPATH", "")]
        )
        with server(self.command(), environment, log) as (base, _):
            self.expect_failure(
                "real_http_post_consume_false",
                self.cases["fault_false"]["handle"],
                base,
            )
            self.generate("lgram_number", base)
            self.expect_failure(
                "real_http_post_consume_exception",
                self.cases["fault_exception"]["handle"],
                base,
            )
            self.generate("lgram_number", base)
            events = self.read_fault_events(events_path)
            assert [event["mode"] for event in events] == ["false", "exception"]
            assert all(event["accepted"] for event in events)
        self.check_log(log)

    def run_enginecore_failure(self):
        import psutil

        def lease_snapshot():
            return {
                path.name: path.stat().st_size
                for path in Path("/dev/shm").iterdir()
                if path.name.startswith("vllm_")
            }

        baseline_leases = lease_snapshot()
        log = self.logs / "enginecore-kill.log"
        record = {}
        with server(self.command(), self.environment, log) as (base, parent_pid):
            parent = psutil.Process(parent_pid)
            tree = {
                parent_pid,
                *(child.pid for child in parent.children(recursive=True)),
            }
            engine_pids = {
                int(value)
                for value in re.findall(rb"\(EngineCore pid=(\d+)\)", log.read_bytes())
            }
            owned_engine_pids = engine_pids & tree
            assert len(owned_engine_pids) == 1, (engine_pids, tree)
            engine_pid = owned_engine_pids.pop()
            leased_before_kill = {
                name: size
                for name, size in lease_snapshot().items()
                if name not in baseline_leases
            }
            assert leased_before_kill, "no live EngineCore broadcast lease was observed"
            os.kill(engine_pid, signal.SIGKILL)
            try:
                result = self.request(self.cases["lgram_number"]["handle"], base)
            except urllib.error.HTTPError as exc:
                body = exc.read(4096)
                assert not any(probe in body for probe in PROBES)
                failure = {
                    "transport": "HTTPError",
                    "status": exc.code,
                    "body_sha256": hashlib.sha256(body).hexdigest(),
                }
            except Exception as exc:  # noqa: BLE001 - client records sanitized transport failure
                failure = {
                    "transport": type(exc).__name__,
                    "status": "connection-error",
                }
            else:
                serialized = json.dumps(result).encode()
                assert not any(probe in serialized for probe in PROBES)
                assert result["finish_reason"] == "error", result
                failure = {
                    "transport": "HTTP200",
                    "status": "error",
                    "body_sha256": hashlib.sha256(serialized).hexdigest(),
                }
            record = {
                "parent_pid": parent_pid,
                "engine_core_pid": engine_pid,
                "owned_engine_core_only_sigkill": True,
                "old_service_failure": failure,
                "tree_pids": sorted(tree),
            }
        assert b"EngineDeadError" in log.read_bytes()
        record["engine_dead_error_diagnostic"] = True
        self.check_log(log, allow_engine_core_dead=True)
        deadline = time.monotonic() + 10
        surviving = set(tree)
        while surviving and time.monotonic() < deadline:
            surviving = set()
            for item in tree:
                try:
                    if (
                        psutil.pid_exists(item)
                        and psutil.Process(item).status() != psutil.STATUS_ZOMBIE
                    ):
                        surviving.add(item)
                except psutil.NoSuchProcess:
                    pass
            if surviving:
                time.sleep(0.05)
        assert not surviving, ("old service survived EngineCore teardown", surviving)
        record["old_tree_stopped_or_zombie"] = True
        surviving_leases = set(leased_before_kill) & set(lease_snapshot())
        assert not surviving_leases, surviving_leases
        record["leased_shm_before_kill"] = leased_before_kill
        record["leased_shm_after_reap"] = []
        record["leased_shm_cleanup_clean"] = True
        recovery_log = self.logs / "enginecore-recovery.log"
        recovery_baseline = lease_snapshot()
        with server(self.command(), self.environment, recovery_log) as (base, new_pid):
            recovered = self.generate("lgram_number", base)
            recovery_leases = {
                name: size
                for name, size in lease_snapshot().items()
                if name not in recovery_baseline
            }
            assert recovery_leases
        self.check_log(recovery_log)
        assert not set(recovery_leases) & set(lease_snapshot())
        record["recovery_leased_shm_before_shutdown"] = recovery_leases
        record["recovery_leased_shm_cleanup_clean"] = True
        record["recovery_parent_pid"] = new_pid
        record["recovery_generation_accepting"] = recovered["accepting"]
        self.report["enginecore_failure"] = record
        self.save()

    def run_restart(self):
        import psutil

        prepared_path = Path(self.cases["lgram_number"]["path"])
        expected_digest = hashlib.sha256(prepared_path.read_bytes()).hexdigest()
        for cycle in range(2):
            assert (
                hashlib.sha256(prepared_path.read_bytes()).hexdigest()
                == expected_digest
            )
            log = self.logs / f"restart-{cycle}.log"
            with server(self.command(), self.environment, log) as (base, pid):
                parent = psutil.Process(pid)
                tree = {pid, *(child.pid for child in parent.children(recursive=True))}
                self.generate("lgram_number", base)
                tree.update(child.pid for child in parent.children(recursive=True))
            self.check_log(log)
            assert (
                hashlib.sha256(prepared_path.read_bytes()).hexdigest()
                == expected_digest
            )
            deadline = time.monotonic() + 10
            surviving = set(tree)
            while surviving and time.monotonic() < deadline:
                surviving = set()
                for item in tree:
                    try:
                        if (
                            psutil.pid_exists(item)
                            and psutil.Process(item).status() != psutil.STATUS_ZOMBIE
                        ):
                            surviving.add(item)
                    except psutil.NoSuchProcess:
                        pass
                if surviving:
                    time.sleep(0.05)
            assert not surviving, ("service process tree survived shutdown", surviving)
            self.report.setdefault("lifecycle", []).append(
                {
                    "cycle": cycle,
                    "parent_pid": pid,
                    "tree_pids": sorted(tree),
                    "all_stopped_or_zombie": True,
                    "prepared_sha256": expected_digest,
                    "prepared_digest_unchanged": True,
                }
            )
            self.save()
        lifecycle = self.report["lifecycle"]
        assert lifecycle[0]["parent_pid"] != lifecycle[1]["parent_pid"]

    def run(self, only):
        full = only in ("all", "all_with_enginecore")
        non_destructive = only == "all"
        self.report["validation_scope"] = only
        self.report["matrix_scope"] = (
            "non-destructive-functional" if non_destructive else "subset-or-destructive"
        )
        self.report["complete_non_destructive_matrix"] = non_destructive
        self.report["destructive_enginecore_included"] = only in (
            "all_with_enginecore",
            "enginecore",
        )
        try:
            self.build_all()
            if full or only == "mgram":
                self.run_mgram()
            if full or only == "lgram":
                self.run_lgram()
            if full or only == "explicit":
                self.run_explicit()
            if full or only == "fault":
                self.run_fault()
            if only in ("all_with_enginecore", "enginecore"):
                self.run_enginecore_failure()
            if full or only == "restart":
                self.run_restart()
            if only == "structural":
                self.run_structural()
        except Exception as exc:
            self.report["status"] = "FAIL"
            self.report["error_type"] = type(exc).__name__
            self.save()
            raise
        self.report["resource_cleanup_gate_open"] = any(
            not service["resource_cleanup_clean"] for service in self.report["services"]
        )
        if self.report["resource_cleanup_gate_open"]:
            status = "PASS_WITH_OPEN_GATES" if full else "PASS_SUBSET_WITH_OPEN_GATES"
        elif non_destructive:
            status = "PASS"
        else:
            status = "PASS_SUBSET"
        self.report["status"] = status
        self.save()
        print(
            json.dumps({"status": status, "report": str(self.output / "results.json")})
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts/t03/stage4-service",
    )
    parser.add_argument(
        "--only",
        choices=(
            "all",
            "all_with_enginecore",
            "mgram",
            "lgram",
            "explicit",
            "fault",
            "enginecore",
            "restart",
            "structural",
        ),
        default="all",
        help="all is the non-destructive distribution matrix; EngineCore kill is separate",
    )
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Stage-4 evidence requires assertions enabled")
    Stage4Driver(args.output.resolve()).run(args.only)


if __name__ == "__main__":
    main()
