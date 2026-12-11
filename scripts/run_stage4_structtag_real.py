"""Run real native/mixed StructTag generation on one locally trained fixture."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import urllib.error
from pathlib import Path

import psutil
import xgrammar as xgr
from run_stage4_service import PROBES, Stage4Driver
from run_task02_e2e import completion, server
from transformers import AutoTokenizer

from mixed_tokenizer.codec import canonical_json
from mixed_tokenizer.frontend import serialize_envelope
from mixed_tokenizer.transport import bytes_to_carrier

TAG = {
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
}
WARNING = re.compile(
    rb"There appear to be (\d+) leaked (semaphore|shared_memory) objects"
)
CALL = re.compile(r"<tool>(.*?)</tool>", re.DOTALL)


def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def warning_counts(path: Path):
    result = {"semaphore": 0, "shared_memory": 0}
    for match in WARNING.finditer(path.read_bytes()):
        result[match.group(2).decode()] += int(match.group(1))
    return result


def tree_stopped(tree):
    deadline = time.monotonic() + 10
    surviving = set(tree)
    while surviving and time.monotonic() < deadline:
        surviving = set()
        for pid in tree:
            try:
                if (
                    psutil.pid_exists(pid)
                    and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
                ):
                    surviving.add(pid)
            except psutil.NoSuchProcess:
                pass
        if surviving:
            time.sleep(0.05)
    return not surviving, sorted(surviving)


def option(command, name, value):
    command = list(command)
    command[command.index(name) + 1] = str(value)
    return command


def native_command(command, model, native_tokenizer, backend):
    command = option(command, "--model", model)
    command = option(command, "--tokenizer", native_tokenizer)
    command = option(command, "--tokenizer-mode", "auto")
    middleware = command.index("--middleware")
    del command[middleware : middleware + 2]
    return option(
        command,
        "--structured-outputs-config",
        canonical_json({"backend": backend}).decode(),
    )


def analyze_unconstrained(text, expected):
    calls = list(CALL.finditer(text))
    complete = len(calls) == 1
    value = None
    schema_valid = False
    if complete:
        try:
            document = json.loads(calls[0].group(1))
        except json.JSONDecodeError:
            document = None
        schema_valid = (
            isinstance(document, dict)
            and set(document) == {"value"}
            and type(document["value"]) is int
        )
        if schema_valid:
            value = document["value"]
    prefix = text[: calls[0].start()] if complete else text.split("<tool>", 1)[0]
    return {
        "trigger_observed": "<tool>" in text,
        "single_complete_call": complete,
        "schema_valid": schema_valid,
        "natural_free_prefix": bool(prefix.strip()),
        "parsed_value": value,
        "expected_value": expected,
        "correct_value": schema_valid and value == expected,
    }


def training_metrics(manifest):
    generations = manifest["held_out"]["generations"]
    count = len(generations)
    assert count >= 4
    return {
        "example_count": count,
        "trigger": sum(item["trigger_observed"] for item in generations),
        "single_complete": sum(item["single_complete_call"] for item in generations),
        "schema_valid": sum(item["schema_valid"] for item in generations),
        "natural_free_prefix": sum(item["natural_free_prefix"] for item in generations),
        "correct_value": sum(item["correct_value"] for item in generations),
    }


class RealStructTag:
    def __init__(self, model, manifest, output):
        self.model = model.resolve()
        self.manifest_path = manifest.resolve()
        self.training = json.loads(self.manifest_path.read_bytes())
        self.output = output.resolve()
        if self.output.exists():
            raise FileExistsError(self.output)
        self.logs = self.output / "logs"
        self.logs.mkdir(parents=True)
        self.driver = Stage4Driver(self.output / "driver-state")
        self.built = self.driver.build(
            "lgram_structural", "structural_tag", TAG, backend="guidance"
        )
        assert self.built["handle"].startswith("lgram_")
        self.native_lark = self.driver.native_grammars["lgram_structural"]
        assert (
            sha256(self.model / "model.safetensors")
            == self.training["checkpoint"]["weights_sha256"]
        )
        assert (
            sha256(self.driver.source / "tokenizer.json")
            == self.training["base_model"]["files_sha256"]["tokenizer.json"]
        )
        generation = json.loads((self.model / "generation_config.json").read_bytes())
        eos = generation["eos_token_id"]
        assert (
            set(eos if isinstance(eos, list) else [eos]) == self.driver.generation_eos
        )
        prompts = self.training["integration_prompts"][:4]
        assert len(prompts) == 4
        for item in prompts:
            assert "<tool>" not in item["prompt"] and "</tool>" not in item["prompt"]
            assert (
                hashlib.sha256(item["prompt"].encode()).hexdigest()
                == item["prompt_sha256"]
            )
        self.prompts = prompts
        self.report = {
            "task": "SCHEME3_STAGE4_REAL_STRUCTTAG",
            "status": "RUNNING",
            "evidence_scope": "locally-fine-tuned-functional-only",
            "pretrained_model_quality_evidence": False,
            "pretrained_quality_gate_open": True,
            "production_rollout_approval": False,
            "model": str(self.model),
            "model_weights_sha256": sha256(self.model / "model.safetensors"),
            "base_weights_sha256": self.training["base_model"]["weights_sha256"],
            "training_manifest": str(self.manifest_path),
            "training_manifest_sha256": sha256(self.manifest_path),
            "training_held_out_independent_metrics": training_metrics(self.training),
            "mixed_artifact_sha256": sha256(
                self.driver.deployment / "tokenizer/mixed_tokenizer.json"
            ),
            "native_tokenizer_sha256": sha256(self.driver.source / "tokenizer.json"),
            "driver_sha256": sha256(Path(__file__)),
            "real_sampling": {
                "temperature": 0.8,
                "seed_base": 20261124,
                "max_tokens": 96,
                "forced_token_ids": False,
                "logit_bias": False,
                "allowed_token_ids": False,
            },
            "prompts": [
                {"id": item["id"], "prompt_sha256": item["prompt_sha256"]}
                for item in prompts
            ],
            "cells": [],
            "services": [],
            "http_errors": [],
            "negative_replays": [],
        }
        self.native_xg = self.compile_native_xg()
        self.save()

    def save(self):
        (self.output / "results.json").write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2) + "\n"
        )

    def compile_native_xg(self):
        tokenizer = AutoTokenizer.from_pretrained(
            self.driver.source, local_files_only=True, trust_remote_code=False
        )
        info = xgr.TokenizerInfo.from_huggingface(
            tokenizer,
            vocab_size=self.driver.runtime.model_vocab_size,
            stop_token_ids=sorted(self.driver.generation_eos),
        )
        compiler = xgr.GrammarCompiler(info, max_threads=1, cache_enabled=False)
        tags = [
            xgr.StructuralTagItem(
                begin=structure["begin"],
                schema=json.dumps(structure["schema"]),
                end=structure["end"],
            )
            for structure in TAG["structures"]
        ]
        return compiler.compile_structural_tag(tags, TAG["triggers"])

    def validate_xg(self, raw_ids):
        ids = list(raw_ids)
        if ids and ids[-1] in self.driver.generation_eos:
            ids.pop()
        matcher = xgr.GrammarMatcher(self.native_xg, max_rollback_tokens=-1)
        valid = all(matcher.accept_token(token) for token in ids)
        return {
            "valid_prefix": valid,
            "accepting": valid and matcher.is_completed(),
            "token_count": len(ids),
            "raw_token_count": len(raw_ids),
        }

    def validate_lgram(self, raw_ids):
        return self.driver.validate(self.built, raw_ids)

    def command(self, cell):
        mixed = cell == "mixed-llguidance"
        backend = (
            "guidance"
            if cell in {"native-llguidance", "mixed-llguidance"}
            else ("xgrammar" if cell == "native-xgrammar" else "auto")
        )
        command = self.driver.command(backend)
        command = option(command, "--model", self.model)
        if not mixed:
            command = native_command(command, self.model, self.driver.source, backend)
        return command

    def structured(self, cell):
        if cell == "native-unconstrained":
            return None
        if cell == "native-xgrammar":
            return {"structural_tag": json.dumps(TAG)}
        if cell == "native-llguidance":
            return {"grammar": self.native_lark}
        return {"serialized_grammar_handle": self.built["handle"]}

    def run_cell(self, cell):
        log = self.logs / f"{cell}.log"
        tree = set()
        generations = []
        try:
            with server(self.command(cell), self.driver.environment, log) as (
                base,
                pid,
            ):
                parent = psutil.Process(pid)
                tree = {pid, *(child.pid for child in parent.children(recursive=True))}
                for index, item in enumerate(self.prompts):
                    prompt = item["prompt"]
                    if cell == "mixed-llguidance":
                        prompt = serialize_envelope(
                            self.driver.frontend.prepare_text(prompt)
                        )
                    overrides = {
                        "max_tokens": 96,
                        "temperature": 0.8,
                        "seed": 20261124 + index,
                        "ignore_eos": False,
                    }
                    structured = self.structured(cell)
                    if structured is not None:
                        overrides["structured_outputs"] = structured
                    try:
                        result = completion(base, prompt, **overrides)
                    except urllib.error.HTTPError as exc:
                        error_body = exc.read()
                        self.report["http_errors"].append(
                            {
                                "cell": cell,
                                "prompt_id": item["id"],
                                "status": exc.code,
                                "body_sha256": hashlib.sha256(error_body).hexdigest(),
                                "body": error_body[:4096].decode(errors="replace"),
                            }
                        )
                        self.save()
                        raise
                    ids = list(result["ids"])
                    without_stop = (
                        ids[:-1]
                        if ids and ids[-1] in self.driver.generation_eos
                        else ids
                    )
                    decoded = self.driver.decode(without_stop)
                    if cell == "mixed-llguidance":
                        response_contract = "mixed-pua-byte-carrier-v1"
                        expected_response = bytes_to_carrier(
                            b"".join(
                                self.driver.runtime.token_bytes(token)
                                for token in without_stop
                            )
                        )
                    else:
                        response_contract = "native-original-text"
                        expected_response = decoded
                    record = {
                        "prompt_id": item["id"],
                        "original_token_ids": ids,
                        "finish_reason": result["finish_reason"],
                        "response_text_sha256": hashlib.sha256(
                            result["text"].encode()
                        ).hexdigest(),
                        "decoded_text": decoded,
                        "response_contract": response_contract,
                        "response_contract_matches": expected_response
                        == result["text"],
                    }
                    if cell == "native-unconstrained":
                        record["unconstrained"] = analyze_unconstrained(
                            decoded, item["expected_tool_value"]
                        )
                    elif cell == "native-xgrammar":
                        record["native_xgrammar"] = self.validate_xg(ids)
                        record["equivalent_lgram"] = self.validate_lgram(ids)
                    else:
                        record["lgram"] = self.validate_lgram(ids)
                    generations.append(record)
                    self.report["cells"] = [
                        existing
                        for existing in self.report["cells"]
                        if existing.get("cell") != cell
                    ]
                    self.report["cells"].append(
                        {"cell": cell, "generations": generations}
                    )
                    self.save()
        finally:
            stopped, surviving = tree_stopped(tree)
            counts = warning_counts(log)
            content = log.read_bytes()
            probes = []
            if cell == "mixed-llguidance":
                probes = [
                    probe.decode(errors="replace")
                    for probe in PROBES
                    if probe in content
                ]
            self.report["services"].append(
                {
                    "cell": cell,
                    "log": str(log),
                    "log_sha256": sha256(log),
                    "tree_stopped_or_zombie": stopped,
                    "surviving_pids": surviving,
                    "resource_tracker_leaked_objects": counts,
                    "resource_cleanup_clean": not any(counts.values()),
                    "mixed_privacy_probe_hits": probes,
                }
            )
            self.save()
        return generations

    def run(self):
        try:
            for label, negative in (
                ("structural_wrong_key", '<tool>{"valux":1}</tool>'),
                ("structural_string_value", '<tool>{"value":"x"}</tool>'),
                ("structural_wrong_end", '<tool>{"value":1}</toolx>'),
            ):
                self.driver.reject_structural(label, negative)
            self.report["negative_replays"] = self.driver.report["negative_replays"]
            cells = {}
            for cell in (
                "native-unconstrained",
                "native-xgrammar",
                "native-llguidance",
                "mixed-llguidance",
            ):
                cells[cell] = self.run_cell(cell)
            unconstrained = any(
                item["unconstrained"]["single_complete_call"]
                and item["unconstrained"]["schema_valid"]
                and item["unconstrained"]["natural_free_prefix"]
                for item in cells["native-unconstrained"]
            )
            constrained = {}
            for cell in ("native-xgrammar", "native-llguidance", "mixed-llguidance"):
                key = "native_xgrammar" if cell == "native-xgrammar" else "lgram"
                constrained[cell] = {
                    "all_valid_prefix": all(
                        item[key]["valid_prefix"] for item in cells[cell]
                    ),
                    "any_accepting": any(
                        item[key]["accepting"] for item in cells[cell]
                    ),
                }
                if cell == "native-xgrammar":
                    constrained[cell]["equivalent_lgram_all_valid"] = all(
                        item["equivalent_lgram"]["valid_prefix"] for item in cells[cell]
                    )
                    constrained[cell]["equivalent_lgram_any_accepting"] = any(
                        item["equivalent_lgram"]["accepting"] for item in cells[cell]
                    )
            contracts_match = all(
                item["response_contract_matches"]
                for generations in cells.values()
                for item in generations
            )
            reference_ids = [
                item["original_token_ids"] for item in cells["native-unconstrained"]
            ]
            ids_match = all(
                [item["original_token_ids"] for item in generations] == reference_ids
                for generations in cells.values()
            )
            cleanup = all(
                service["resource_cleanup_clean"]
                and service["tree_stopped_or_zombie"]
                and not service["mixed_privacy_probe_hits"]
                for service in self.report["services"]
            )
            self.report["acceptance"] = {
                "native_unconstrained_autonomous_valid_trigger": unconstrained,
                "constrained": constrained,
                "all_response_contracts_match": contracts_match,
                "all_original_ids_match_native_unconstrained": ids_match,
                "all_services_clean": cleanup,
            }
            if not unconstrained:
                self.report["status"] = "FAIL_TRIGGER_NOT_ESTABLISHED"
            elif not cleanup:
                self.report["status"] = "FAIL_RESOURCE_OR_PRIVACY"
            elif not contracts_match:
                self.report["status"] = "FAIL_DETOKENIZATION_CONTRACT"
            elif not ids_match:
                self.report["status"] = "FAIL_ORIGINAL_TOKEN_HISTORY_PARITY"
            elif all(
                value["all_valid_prefix"]
                and value["any_accepting"]
                and value.get("equivalent_lgram_all_valid", True)
                and value.get("equivalent_lgram_any_accepting", True)
                for value in constrained.values()
            ):
                self.report["status"] = "PASS_FUNCTIONAL_FIXTURE"
            else:
                self.report["status"] = "FAIL_CONSTRAINED_GENERATION"
        except Exception as exc:
            self.report["status"] = "FAIL"
            self.report["error_type"] = type(exc).__name__
            self.save()
            raise
        self.save()
        print(
            json.dumps(
                {
                    "status": self.report["status"],
                    "report": str(self.output / "results.json"),
                }
            )
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--training-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("StructTag evidence requires assertions enabled")
    RealStructTag(args.model, args.training_manifest, args.output).run()


if __name__ == "__main__":
    main()
