"""Synthetic offline tests for strict unified Scheme-3 acceptance aggregation."""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import aggregate_nine_model_acceptance as acceptance
import build_p4_http_summary_v4 as summary_builder
import run_p5_text_matrix as p5_runner

from mixed_tokenizer.codec import digest_json
from mixed_tokenizer.p5_text import P5_ALIASES, P5_BACKENDS, P5_FEATURES, sha256_file


FEATURE_CONFIG = {
    "F1": {"driver": "unconstrained", "grammar_backend_effect": "backend_independent_runtime_repetition"},
    "F2": {"driver": "response_format", "grammar_backend_effect": "selected"},
    "F3": {"driver": "tools", "grammar_backend_effect": "selected"},
    "F4": {"driver": "stop", "grammar_backend_effect": "backend_independent_runtime_repetition"},
    "F5": {"driver": "thinking", "grammar_backend_effect": "selected"},
    "F6": {
        "driver": "thinking",
        "native_reasoner": True,
        "generic_parser_bindings": True,
        "grammar_backend_effect": "selected",
    },
    "F7": {"driver": "async", "grammar_backend_effect": "backend_independent_runtime_repetition"},
    "F8": {"driver": "mtp", "grammar_backend_effect": "selected"},
}


class SyntheticManifest(SimpleNamespace):
    def by_alias(self, alias):
        return self.profiles[alias]


class NineModelAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.acceptance_root = self.root / "mixed-tokenizer"
        self.acceptance_root.mkdir()
        self.p5_output = self.root / "p5"
        self.output = self.root / "acceptance"
        self.stop_table = bytes((value + 1) % 256 for value in range(256))
        self.stop_map_path = self.root / "stop-permutation.json"
        self._write_json(self.stop_map_path, {
            "format": "trusted-byte-permutation-v1",
            "profile_id": "00000000-0000-4000-8000-000000000001",
            "artifact_sha256": "0" * 64,
            "table_base64": base64.b64encode(self.stop_table).decode("ascii"),
        })
        self.p4_summary = self.root / "p4-summary.json"
        self.exclusions = self.root / "exclusions.json"
        self.current_sources = p5_runner.source_hashes()
        self._build_manifest_and_materials()
        self._build_p5_cells()
        self._build_source_freeze()
        self._build_p4_summary()
        self._write_json(
            self.exclusions,
            {
                "schema": acceptance.P4_EXCLUSIONS_SCHEMA,
                "status": "ACTIVE_EXCLUSIONS",
                "final_aggregator_must_reject": True,
                "exclusions": [],
            },
        )
        self.args = SimpleNamespace(
            p5_output=self.p5_output,
            p4_http_summary=self.p4_summary,
            output=self.output,
            p4_exclusions=self.exclusions,
            p4_gate_refusal=None, p4_gate_refusal_sha256=None,
            launch_authorization=None, launch_authorization_sha256=None,
        )
        self.summary_authorization=self.root/"summary-launch-authorization.json"
        self._write_json(self.summary_authorization,{
            "schema":"scheme3-nine-model-launch-authorization-v1","launch_authorized":True,
            "independent_final_audit_complete":True,"candidate":None,"freeze":None,
            "reference":None,"audit_report":None,"formal_p5_output_root":str(self.p5_output),
            "formal_f9_output_root":str(self.root/"formal-f9")})
        self.args.launch_authorization=self.summary_authorization
        self.args.launch_authorization_sha256=sha256_file(self.summary_authorization)

    def tearDown(self):
        self.temporary.cleanup()

    @staticmethod
    def _write_json(path: Path, value: object) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, sort_keys=True) + "\n", encoding="utf-8")

    def _build_manifest_and_materials(self):
        profiles = {}
        inventory_entries = {}
        for index, alias in enumerate(P5_ALIASES, 1):
            canonical = f"canonical-{alias}"
            model_id = f"synthetic/{alias}"
            revision = hashlib.sha256(alias.encode()).hexdigest()[:40]
            profile_id = f"00000000-0000-4000-8000-{index:012d}"
            material_dir = self.root / "materials" / alias
            material_path = material_dir / "material_manifest.json"
            self._write_json(
                material_path,
                {
                    "format": "scheme3-model-materials-v1",
                    "repo_id": model_id,
                    "resolved_revision": revision,
                    "files": [],
                },
            )
            material_sha = sha256_file(material_path)

            payload = {
                "profile_id": profile_id,
                "source": {"model_id": model_id, "revision": revision},
                "synthetic_payload": alias,
            }
            canonical_digest = digest_json(payload)
            runtime_path = self.root / "runtime" / alias / "mixed_tokenizer.json"
            self._write_json(runtime_path, {"payload": payload, "sha256": canonical_digest})
            trusted_path = self.root / "trusted" / alias / "byte_permutation.json"
            self._write_json(
                trusted_path,
                {
                    "format": "trusted-byte-permutation-v1",
                    "profile_id": profile_id,
                    "artifact_sha256": canonical_digest,
                    "table_base64": "AA==",
                },
            )
            trusted_sha = sha256_file(trusted_path)

            native = self.root / "fixtures" / alias / "native"
            mixed = self.root / "fixtures" / alias / "mixed"
            fixture_bytes = {
                "config.json": json.dumps({"model": alias}).encode(),
                "generation_config.json": b"{}\n",
                "model.safetensors": b"synthetic weights for " + alias.encode(),
            }
            files_sha = {name: hashlib.sha256(data).hexdigest() for name, data in fixture_bytes.items()}
            fixture_manifest = {
                "profile_name": canonical,
                "source": {"model_id": model_id, "revision": revision},
                "files_sha256": files_sha,
            }
            for directory in (native, mixed):
                directory.mkdir(parents=True)
                for name, data in fixture_bytes.items():
                    (directory / name).write_bytes(data)
                self._write_json(directory / "tiny_model_manifest.json", fixture_manifest)
            fixture_path = native / "tiny_model_manifest.json"
            fixture = {
                "path": str(native),
                "mixed_path": str(mixed),
                "manifest": str(fixture_path),
                "manifest_sha256": sha256_file(fixture_path),
                "model_weights_sha256": files_sha["model.safetensors"],
                "vocab_size": 128,
                "observed": True,
            }
            material = {
                "directory": str(material_dir),
                "model_id": model_id,
                "pinned_revision": revision,
                "manifest": str(material_path),
                "manifest_sha256": material_sha,
            }
            bundle = {
                "runtime_artifact": str(runtime_path),
                "byte_permutation": str(trusted_path),
                "byte_permutation_file_sha256": trusted_sha,
                "profile_id": profile_id,
                "bound_artifact_sha256": canonical_digest,
                "binding_required": True,
            }
            entry = {
                "canonical_profile": canonical,
                "material": material,
                "trusted_bundle": bundle,
                "native_models": {"full_vocab_text": fixture},
            }
            inventory_entries[alias] = entry
            profiles[alias] = SimpleNamespace(
                alias=alias,
                canonical_profile=canonical,
                modalities=("text",) if alias in acceptance.TEXT_ONLY_ALIASES else ("text", "image"),
                model_profile=SimpleNamespace(
                    model_id=model_id,
                    revision=revision,
                    manifest_sha256=material_sha,
                    model_vocab_size=128,
                ),
                source_dir=material_dir,
                material_manifest=material_path,
                runtime_artifact=runtime_path,
                trusted_map=trusted_path,
                native_fixture=native,
                mixed_fixture=mixed,
                fixture_manifest=fixture_path,
                inventory_entry=entry,
            )
        inventory_path = self.root / "inventory.json"
        self._write_json(inventory_path, {"profiles": inventory_entries})
        manifest_path = self.root / "manifest.json"
        self._write_json(manifest_path, {"synthetic": True})
        self.manifest = SyntheticManifest(
            path=manifest_path,
            repository_root=self.root,
            inventory_path=inventory_path,
            inventory_sha256=sha256_file(inventory_path),
            source_sha256=sha256_file(manifest_path),
            features=FEATURE_CONFIG,
            profiles=profiles,
        )

    @staticmethod
    def _parity_transport(side, stream, extensions, *, output_ids=None, excluded=None,
                          prompt_ids=None, native_bytes=b"semantic-invalid", stock_text="not JSON: random",
                          finish_reason="stop", stop_reason=999, common=None):
        output_ids = list(output_ids if output_ids is not None else [101, 7])
        excluded = list(excluded if excluded is not None else [999])
        options = {
            "max_tokens": 4, "temperature": 0, "seed": 19, "ignore_eos": False,
            "skip_special_tokens": False, "return_token_ids": True, "stream": stream,
            **(common or {}),
        }
        return {
            "response_id": f"{side}-{'stream' if stream else 'nonstream'}-id",
            "request_options": options,
            "extension_options": copy.deepcopy(extensions),
            "prompt_token_ids": list(prompt_ids if prompt_ids is not None else [11, 12]),
            "token_ids": output_ids + excluded,
            "output_token_ids": output_ids,
            "excluded_terminal_token_ids": excluded,
            "native_output_bytes_hex": native_bytes.hex(),
            "http_text": f"{side} raw HTTP display",
            "stock_text": stock_text,
            "finish_reason": finish_reason,
            "stop_reason": stop_reason,
            "transport_complete": True,
            "frame_count": 1,
            "event_count": 1,
        }

    def _parity_case(self, name, backend, feature="F2", *, constrained=True, kind=None,
                     semantic_valid=False, final_accepting=False, output_ids=None,
                     reasoning_prefix=False, native_tiktoken_adapter_required=False):
        governed_ids = list(output_ids if output_ids is not None else [101, 7])
        prefix_ids = [9001] if reasoning_prefix else []
        output_ids = prefix_ids + governed_ids
        kind = (name if feature == "F2" else "structural_tag" if feature == "F3" else "json_schema") if constrained else None
        file_sha = "2" * 64
        handle = None
        if constrained:
            handle = ("mgram_" + "0" * 64) if backend == "xgrammar" else ("lgram_" + file_sha)
        grammar = {"constrained": constrained, "kind": kind, "mixed_handle": handle}
        if constrained:
            native_extensions = (
                {"structured_outputs": {"structural_tag": '{"type":"structural_tag"}'}}
                if feature == "F3" else {"response_format": {"type": kind}}
            )
            mixed_extensions = {"structured_outputs": {"serialized_grammar_handle": handle}}
        elif feature == "F4":
            native_extensions = {"stop": ["native stop"], "include_stop_str_in_output": False}
            mixed_extensions = {"stop": ["carrier stop"], "include_stop_str_in_output": False}
        else:
            native_extensions = mixed_extensions = {}
        ast_details = {}
        if feature == "F3":
            if constrained:
                effective_ast = {"type": "structural_tag", "format": {"name": name}}
                raw_ast = copy.deepcopy(effective_ast)
                lowering = None
                supported = False
                raw_claim = None
                if backend == "guidance" and name == "auto":
                    raw_ast = {"type": "structural_tag", "format": {"name": "raw_qwen_auto"}}
                    lowering = "lower_qwen_structural_tag"
                    supported = True
                    raw_claim = False
                native_extensions["structured_outputs"]["structural_tag"] = json.dumps(
                    effective_ast, sort_keys=True, separators=(",", ":")
                )
                ast_details = {
                    "raw_ast": raw_ast, "effective_ast": effective_ast,
                    "raw_ast_sha256": digest_json(raw_ast), "effective_ast_sha256": digest_json(effective_ast),
                    "native_http_ast_sha256": digest_json(effective_ast),
                    "mixed_factory_ast_sha256": digest_json(effective_ast),
                    "mask_replay_ast_sha256": digest_json(effective_ast),
                    "backend_specific_supported_ast": supported, "lowering": lowering,
                    "raw_qwen_auto_language_equivalence_claimed": raw_claim,
                }
            else:
                ast_details = {
                    "raw_ast": None, "effective_ast": None, "raw_ast_sha256": None,
                    "effective_ast_sha256": None, "native_http_ast_sha256": None,
                    "mixed_factory_ast_sha256": None, "mask_replay_ast_sha256": None,
                    "backend_specific_supported_ast": False, "lowering": None,
                    "raw_qwen_auto_language_equivalence_claimed": None,
                }
        if native_tiktoken_adapter_required:
            native_extensions["spaces_between_special_tokens"] = False
            mixed_extensions["spaces_between_special_tokens"] = False
        native_allowed = list(native_extensions)
        mixed_allowed = list(mixed_extensions)
        native = {
            mode: self._parity_transport("native", mode == "stream", native_extensions, output_ids=output_ids)
            for mode in ("nonstream", "stream")
        }
        mixed = {
            mode: self._parity_transport("mixed", mode == "stream", mixed_extensions, output_ids=output_ids)
            for mode in ("nonstream", "stream")
        }
        if constrained:
            steps = []
            for index in range(len(governed_ids) + 1):
                mask_sha = hashlib.sha256(f"{name}-{index}".encode()).hexdigest()
                step = {
                    "index": index,
                    "selected_token": governed_ids[index] if index < len(governed_ids) else None,
                    "native_mask_sha256": mask_sha,
                    "mixed_mask_sha256": mask_sha,
                    "masks_equal": True,
                }
                if index < len(governed_ids):
                    step.update({
                        "native_selected_allowed": True, "mixed_selected_allowed": True,
                        "native_consumed": True, "mixed_consumed": True,
                    })
                steps.append(step)
            declared_sha = ("0" * 64) if backend == "xgrammar" else ("8" * 64)
            grammar_sha = hashlib.sha256(handle.encode()).hexdigest() if backend == "xgrammar" else declared_sha
            handle_digest = declared_sha if backend == "xgrammar" else file_sha
            mask = {
                "status": "PASS", "scope": "REASONING_PREFIX_THEN_BODY" if reasoning_prefix else "FULL_OUTPUT",
                "native_backend": backend, "mixed_backend": backend,
                "native_grammar_sha256": "1" * 64, "mixed_handle": handle,
                "mixed_grammar_sha256": grammar_sha,
                "mixed_envelope_declared_sha256": declared_sha,
                "mixed_envelope_file_sha256": file_sha, "mixed_handle_digest_sha256": handle_digest,
                "output_token_ids": output_ids.copy(), "output_ids_sha256": digest_json(output_ids),
                "governed_output_token_ids": governed_ids.copy(),
                "governed_output_ids_sha256": digest_json(governed_ids),
                "reasoning_prefix": ({
                    "status": "PASS", "reason": "BODY_ONLY_GRAMMAR_ENABLE_IN_REASONING_FALSE",
                    "token_ids": prefix_ids.copy(), "token_ids_sha256": digest_json(prefix_ids),
                    "native_mixed_equal": True,
                } if reasoning_prefix else None),
                "steps": steps, "all_masks_equal": True, "all_real_tokens_consumed": True,
                "final_native_accepting": final_accepting, "final_mixed_accepting": final_accepting,
                "final_state_equal": True,
            }
        else:
            mask = {"status": "NOT_APPLICABLE", "reason": "NO_GRAMMAR_CONSTRAINT"}
        if feature in {"F6", "F8"}:
            stats = {
                "status": "PASS", "source": "real_http_metrics_only", "synthetic": False,
                "native": {"drafts": 1, "draft_tokens": 3, "accepted_tokens": 0, "rejected_tokens": 3},
                "mixed": {"drafts": 1, "draft_tokens": 3, "accepted_tokens": 0, "rejected_tokens": 3},
                "exact_equal": True, "accepted_zero_allowed": True,
            }
        else:
            stats = {"status": "NOT_APPLICABLE", "synthetic": False}
        diagnostic = {"valid": semantic_valid}
        if not semantic_valid:
            diagnostic["error"] = "semantic diagnostic only; random output is not JSON or an expected call"
        stop_audits = {}
        if feature == "F4":
            stop_audit = {
                "schema": "scheme3-stop-reason-restoration-v1", "applies": False,
                "transport_stop_reason": 999, "carrier_bytes_hex": None,
                "permutation_table_sha256": None, "native_bytes_hex": None, "native_text": None,
            }
            stop_audits = {
                "restoration_audit": {"stop_reason_restoration": copy.deepcopy(stop_audit)},
                "stream_restoration_audit": {"stop_reason_restoration": stop_audit},
            }
        return {
            "name": name, "status": "PASS", "acceptance_basis": "native_mixed_parity",
            "semantic_diagnostic_only": True, "grammar_constraint": grammar,
            "request_extensions": {
                "native_allowed": native_allowed, "mixed_allowed": mixed_allowed, "status": "PASS",
                "details": {
                    "all_four_extension_sets_exact": True,
                    "native": copy.deepcopy(native_extensions), "mixed": copy.deepcopy(mixed_extensions),
                    "native_tiktoken_adapter_required": native_tiktoken_adapter_required,
                    **ast_details,
                },
            },
            "parity": {
                "schema": "scheme3-native-mixed-parity-v3", "status": "PASS",
                "native": native, "mixed": mixed,
                "checks": {field: True for field in acceptance.PARITY_CHECK_FIELDS},
                "semantic_diagnostics": {
                    key: copy.deepcopy(diagnostic)
                    for key in ("native_nonstream", "native_stream", "mixed_nonstream", "mixed_stream")
                },
                "mask_replay": mask, "speculative_stats": stats,
            },
            **stop_audits,
        }

    def _f4_carrier_report(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F4")
        case = report["cases"][0]
        native_text = "corr節約"
        native_bytes = native_text.encode("utf-8")
        carrier_bytes = native_bytes.translate(self.stop_table)
        raw_carrier = "".join(chr(0xE000 + value) for value in carrier_bytes)
        audit = {
            "schema": "scheme3-stop-reason-restoration-v1", "applies": True,
            "transport_stop_reason": raw_carrier, "carrier_bytes_hex": carrier_bytes.hex(),
            "permutation_table_sha256": sha256_file(self.stop_map_path),
            "native_bytes_hex": native_bytes.hex(), "native_text": native_text,
        }
        for side in ("native", "mixed"):
            for mode in ("nonstream", "stream"):
                case["parity"][side][mode]["stop_reason"] = native_text
        case["restoration_audit"] = {"stop_reason_restoration": copy.deepcopy(audit)}
        case["stream_restoration_audit"] = {"stop_reason_restoration": copy.deepcopy(audit)}
        return report

    def _parity_report(self, canonical, backend, feature="F2", *, semantic_valid=False):
        if feature == "F2":
            names = acceptance.F2_CASE_NAMES
        elif feature == "F3":
            names = acceptance.F3_CASE_NAMES
        else:
            names = ["main"]
        cases = [
            self._parity_case(
                name, backend, feature,
                constrained=(feature not in {"F1", "F4"} and name not in {"text", "none"}),
                semantic_valid=semantic_valid,
            )
            for name in names
        ]
        fixture_root = self.root / "fixture-models" / canonical
        config_bytes = b'{"synthetic_fixture":true}\n'
        weights_bytes = b"synthetic shared model weights"
        for side in ("native", "mixed"):
            directory = fixture_root / side
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "config.json").write_bytes(config_bytes)
            (directory / "model.safetensors").write_bytes(weights_bytes)
        config_sha = hashlib.sha256(config_bytes).hexdigest()
        weights_sha = hashlib.sha256(weights_bytes).hexdigest()
        identity = {
            "schema": "scheme3-fixture-model-identity-v1",
            "native": {
                "model_path": str(fixture_root / "native"), "served_model_name": "native-fixture",
                "config_sha256": config_sha, "model_weights_sha256": weights_sha,
            },
            "mixed": {
                "model_path": str(fixture_root / "mixed"), "served_model_name": "mixed-fixture",
                "config_sha256": config_sha, "model_weights_sha256": weights_sha,
            },
            "common_fixture": {"config_sha256": config_sha, "model_weights_sha256": weights_sha},
            "http_model_field_present": {"native": False, "mixed": False},
        }
        report = {
            "format": "scheme3-eight-features-e2e-v1",
            "fixture_model_identity": identity,
            "parity_schema": "scheme3-native-mixed-parity-v3",
            "acceptance_basis": "native_mixed_parity", "semantic_diagnostic_only": True,
            "feature": FEATURE_CONFIG[feature]["driver"], "status": "PASS", "profile": canonical,
            "p5_feature": feature, "grammar_backend": backend,
            "grammar_backend_effect": FEATURE_CONFIG[feature]["grammar_backend_effect"],
            "native_architecture_or_model_quality_claims": False,
            "real_model_execution": True, "model_runner_mocked": False, "sampler_mocked": False,
            "cases": cases,
        }
        if feature == "F8":
            report["real_mtp_head"] = False
        if feature == "F7":
            report["operational"] = {
                "abort": {
                    "first_token_observed": True, "native_abort_log_lines": ["abort observed"],
                    "payload": {"prompt": "opaque-envelope", "max_tokens": 4, "stream": True},
                },
                "timeout": {"client": True, "native": False},
                "gauges": {
                    name: {"active": 0, "waiting": 0}
                    for name in ("baseline", "after_abort", "after_timeout", "final")
                },
                "peaks": {"active": 2},
                "post_recovery": {
                    "status": "PASS", "after_abort": True, "after_timeout": True,
                    "cases": [{"name": "recovery", "status": "PASS"}],
                },
            }
            report["assertions"] = {
                "operational_idle_checks": True, "plaintext_absent_from_service_log": True,
            }
        return report

    @staticmethod
    def _set_parity_path(document, path, value):
        target = document
        for part in path[:-1]:
            target = target[part]
        target[path[-1]] = value

    def _assert_parity_rejected(self, report, *, feature="F2", backend="xgrammar",
                                path=None, value=None, delete=False):
        candidate = copy.deepcopy(report)
        if path is not None:
            if delete:
                target = candidate
                for part in path[:-1]:
                    target = target[part]
                del target[path[-1]]
            else:
                self._set_parity_path(candidate, path, value)
        with self.assertRaises(acceptance.AcceptanceError):
            acceptance._validate_parity_execution_report(
                candidate, feature, backend, "synthetic parity",
                trusted_map_path=self.stop_map_path if feature == "F4" else None,
            )

    def _build_p5_cells(self):
        for alias, backend, feature in p5_runner.matrix_keys(self.manifest):
            profile = self.manifest.by_alias(alias)
            attempt = self.p5_output / "cells" / alias / backend / feature / "attempts" / "0001"
            work = attempt / "work"
            work.mkdir(parents=True)
            argv = p5_runner.cell_command(
                self.manifest,
                profile,
                backend,
                feature,
                output=work,
                input_root=self.root / "inputs",
                python=Path("/usr/bin/python3"),
            )
            command = {
                "schema": "scheme3-p5-immutable-command-v1",
                "profile_alias": alias,
                "canonical_profile": profile.canonical_profile,
                "backend": backend,
                "feature": feature,
                "argv": argv,
                "source_sha256": self.current_sources,
                "manifest_sha256": self.manifest.source_sha256,
                "inventory_sha256": self.manifest.inventory_sha256,
                "grammar_backend_effect": FEATURE_CONFIG[feature]["grammar_backend_effect"],
                "shared_http_lock": "/tmp/scheme3-p4-http.lock",
            }
            self._write_json(attempt / "command.json", command)
            (attempt / "driver.log").write_text("synthetic driver log\n", encoding="utf-8")
            report = self._parity_report(profile.canonical_profile, backend, feature)
            self._write_json(work / "report.json", report)
            files = {
                name: sha256_file(attempt / name)
                for name in ("command.json", "driver.log", "work/report.json")
            }
            self._write_json(
                attempt / "cell.json",
                {
                    "schema": p5_runner.CELL_SCHEMA,
                    "profile_alias": alias,
                    "canonical_profile": profile.canonical_profile,
                    "backend": backend,
                    "feature": feature,
                    "attempt": 1,
                    "status": "PASS",
                    "argv": argv,
                    "returncode": 0,
                    "timed_out": False,
                    "files_sha256": files,
                    "grammar_backend_effect": FEATURE_CONFIG[feature]["grammar_backend_effect"],
                    "native_architecture_or_model_quality_claims": False,
                    "real_mtp_head": False if feature == "F8" else None,
                },
            )

    def _build_source_freeze(self):
        sources = {}
        for name in sorted(acceptance.F9_REQUIRED_FREEZE_SOURCES):
            source = self.acceptance_root / Path(name)
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(f"synthetic final source: {name}\n".encode())
            sources[name] = sha256_file(source)
        self.frozen_sources = sources
        self.source_freeze_path = self.root / "source-freeze.json"
        self.freeze_id = "synthetic-final-source-freeze-v1"
        self._write_json(
            self.source_freeze_path,
            {
                "schema": acceptance.P4_SOURCE_FREEZE_SCHEMA,
                "id": self.freeze_id,
                "sources_sha256": sources,
            },
        )
        self.source_freeze_reference = {
            "id": self.freeze_id,
            "path": str(self.source_freeze_path),
            "sha256": sha256_file(self.source_freeze_path),
        }

    def _build_p4_summary(self):
        cells = []
        self.p4_evidence = {}
        self.p4_cell_reports = {}
        for alias in P5_ALIASES:
            if alias in acceptance.TEXT_ONLY_ALIASES:
                continue
            evidence = self.root / "p4-evidence" / f"{alias}.json"
            self._write_json(evidence, {"status": "PASS", "synthetic_multimodal_http": alias})
            evidence_sha = sha256_file(evidence)
            self.p4_evidence[alias] = evidence
            for backend in P5_BACKENDS:
                run_dir = self.root / "p4-cell-runs" / alias / backend
                cell_report = run_dir / "report.json"
                self._write_json(
                    cell_report,
                    {
                        "schema": acceptance.P4_EXECUTION_CELL_SCHEMA,
                        "status": "PASS",
                        "profile": alias,
                        "backend": backend,
                        "feature": "F9",
                        "attempt": 1,
                        "run_dir": str(run_dir),
                        "evidence": str(evidence),
                        "evidence_sha256": evidence_sha,
                        "scope": "synthetic temp fixture only",
                        "source_freeze": self.source_freeze_reference,
                    },
                )
                self.p4_cell_reports[(alias, backend)] = cell_report
                cells.append(
                    {
                        "attempt": 1,
                        "backend": backend,
                        "evidence": str(evidence),
                        "evidence_sha256": evidence_sha,
                        "cell_report": str(cell_report),
                        "cell_report_sha256": sha256_file(cell_report),
                        "feature": "F9",
                        "profile": alias,
                        "scope": "synthetic temp fixture only",
                        "status": "PASS",
                    }
                )
        self._write_json(
            self.p4_summary,
            {
                "schema": acceptance.P4_SUMMARY_SCHEMA,
                "status": "PASS",
                "overall_p4_complete": True,
                "source_freeze": self.source_freeze_reference,
                "cells": cells,
            },
        )
    def _use_real_v2_exclusions(self):
        v2 = ROOT / "verification/reports/nine-model-p4/evidence-exclusions-v2.json"
        v1 = ROOT / "verification/reports/nine-model-p4/evidence-exclusions-v1.json"
        self.assertEqual(
            sha256_file(v2), "598cce0936ddda533ad34e328eb142fc3f2307482e8207838f2c4ce5e594638a"
        )
        superseded = self.acceptance_root / "verification/reports/nine-model-p4/evidence-exclusions-v1.json"
        superseded.parent.mkdir(parents=True, exist_ok=True)
        superseded.write_bytes(v1.read_bytes())
        self.exclusions.write_bytes(v2.read_bytes())

    def _point_first_p4_cell_at(self, evidence: Path):
        document = json.loads(self.p4_summary.read_text())
        document["cells"][0]["evidence"] = str(evidence)
        document["cells"][0]["evidence_sha256"] = sha256_file(evidence)
        self._write_json(self.p4_summary, document)
    def _summary_cell(self, alias="qwen36", backend="xgrammar"):
        document = json.loads(self.p4_summary.read_text())
        return document, next(
            cell for cell in document["cells"]
            if cell["profile"] == alias and cell["backend"] == backend
        )

    def _update_summary_cell_report_sha(self, alias="qwen36", backend="xgrammar"):
        document, cell = self._summary_cell(alias, backend)
        cell["cell_report_sha256"] = sha256_file(self.p4_cell_reports[(alias, backend)])
        self._write_json(self.p4_summary, document)

    def _make_complete_p4_summary(self):
        document = json.loads(self.p4_summary.read_text())
        jobs = []
        for index, cell in enumerate(document["cells"]):
            job_id = f"synthetic-complete-job-{index}"
            job = {
                "schema": "scheme3-nine-model-p4-f9-single-shot-job-v1",
                "job_id": job_id, "job_sha256": hashlib.sha256(job_id.encode()).hexdigest(),
                "profile": cell["profile"], "backend": cell["backend"], "feature": "F9",
                "attempt": cell["attempt"], "invocation": 1, "retry_to_pass": False,
                "expected_cell_report": cell["cell_report"],
                "cell_report_sha256": cell["cell_report_sha256"],
            }
            cell.update({
                "reported_status": cell["status"], "job_id": job_id,
                "job_sha256": job["job_sha256"], "validation_error": None,
                "final_acceptance_eligible": cell["status"] == "PASS",
            })
            jobs.append(job)
        document.update({
            "format": "http-summary-v4-complete-execution-v1",
            # F9-only top-level false must not block a later full-matrix PASS.
            "final_acceptance": False,
            "jobs": jobs, "jobs_sha256": digest_json(jobs),
            "validation": {"post_inventory_global_errors": []},
        })
        self._write_json(self.p4_summary, document)
        return document

    @staticmethod
    def _durable_bytes(path: Path, payload: bytes):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())

    def _durable_json(self, path: Path, value):
        self._durable_bytes(path, (json.dumps(value, sort_keys=True) + "\n").encode())

    def _build_v4_refusal(self, code="P5_MARKER_MISSING"):
        frozen_root = Path("/mnt/d/Constrained-Decoding/scheme3-outputs/p5/v4-isolated-v1")
        artifact_names = {"validator": "completion_marker_v2_validator.py",
                          "schema": "p5-completion-marker-v2-schema.json",
                          "publisher": "p5_completion_marker_v2.py"}
        expected = {
            "validator": "6db8918817876a36edb26d141484884da528c6a58396535e44dc866e3c197ba0",
            "schema": "0451646e08ae815c59c8a91c2fd1b6095d8ba64b270de8dff4e1cb3e5f828b56",
            "publisher": "a3ebd2bceba4307f9cd389cab2997291664ca298f649a25b3179c67e2cd54205",
        }
        artifact_root = self.root / "v4-marker-artifacts"; artifact_root.mkdir(exist_ok=True)
        marker_contract = {"filename": "completion-marker-v2.json",
                           "schema_id": "scheme3-p5-complete144-terminal-marker-v2"}
        for field, name in artifact_names.items():
            source = frozen_root / name
            self.assertEqual(sha256_file(source), expected[field])
            target = artifact_root / name; target.write_bytes(source.read_bytes())
            marker_contract[field] = {"path": str(target), "sha256": sha256_file(target)}
        gate_contract={"filename":"p4-gate-refusal.json","log_filename":"p4-gate-refusal.log",
                       "schema_id":acceptance.P4_GATE_REFUSAL_SCHEMA}
        gate_root=Path("/mnt/d/Constrained-Decoding/scheme3-outputs/p5/implementation-v10-source62-final-v1/independent-candidate-audit-v4")
        for field,name,digest in (
            ("schema","p4-gate-refusal-v1-schema.json","97985f11d507b30491d5cd97d99d7aafae9149b2db9a580a1aec3c2782f27422"),
            ("example","p4-gate-refusal-example.json","33211a0f2df5efd1281c9283774d71f20bfa37b1a12b7f6a5e5112768d955baf")):
            source=gate_root/name; self.assertEqual(sha256_file(source),digest)
            target=artifact_root/name; target.write_bytes(source.read_bytes())
            gate_contract[field]={"path":str(target),"sha256":sha256_file(target)}
        owner_root=self.root/"owner-orchestration"; auth_root=self.root/"v4-authorization"
        owner_root.mkdir(exist_ok=True); auth_root.mkdir(exist_ok=True)
        self.v4_f9_root=self.root/"formal-f9-v4"
        if self.v4_f9_root.exists(): shutil.rmtree(self.v4_f9_root)
        candidate_id="synthetic-v4-refusal-candidate"
        freeze_path=auth_root/"candidate-freeze.json"
        freeze={"schema":acceptance.P4_SOURCE_FREEZE_SCHEMA,"id":candidate_id,
                "sources_sha256":self.frozen_sources,"source62_sha256":self.current_sources,
                "final_acceptance":False,"full_support_claimed":False,
                "formal_p5_output_root":str(self.p5_output),"formal_f9_output_root":str(self.v4_f9_root),
                "formal_orchestration_output_root":str(owner_root),
                "terminal_marker":marker_contract,"p4_gate_refusal":gate_contract}
        self._write_json(freeze_path,freeze)
        freeze_binding={"path":str(freeze_path),"sha256":sha256_file(freeze_path)}
        reference_path=auth_root/"reference.json"
        reference={"id":candidate_id,**freeze_binding}; self._write_json(reference_path,reference)
        reference_binding={"path":str(reference_path),"sha256":sha256_file(reference_path)}
        candidate_path=auth_root/"candidate.json"
        candidate={"id":candidate_id,"source_freeze":reference,
                   "prepublished_reference_sha256":reference_binding["sha256"],
                   "independent_final_audit_complete":False,"final_acceptance":False,
                   "full_support_claimed":False,"formal144_started":False,"f9_started":False,
                   "partial_delivery_user_authorized":True,"user_authorized_partial_delivery":True}
        self._write_json(candidate_path,candidate)
        candidate_binding={"id":candidate_id,"path":str(candidate_path),"sha256":sha256_file(candidate_path)}
        audit_path=auth_root/"audit.json"
        audit={"schema":"independent-candidate-audit-v1","audit_passed":True,"material_failure_count":0,
               "candidate_final_acceptance":False,"candidate_full_support_claimed":False,
               "real_model_formal_or_f9_execution_performed":False,"errors":[],"candidate_id":candidate_id,
               "input_sha256":{"candidate":candidate_binding["sha256"],"freeze":freeze_binding["sha256"],
                               "reference":reference_binding["sha256"]},
               "checks":[{"id":"formal_roots_and_attestation_absent_before_audit","material":True,"status":"PASS"}]}
        self._write_json(audit_path,audit)
        audit_binding={"path":str(audit_path),"sha256":sha256_file(audit_path)}
        authorization_path=auth_root/"launch-authorization.json"
        authorization={"schema":"scheme3-nine-model-launch-authorization-v1","launch_authorized":True,
                       "independent_final_audit_complete":True,"candidate":candidate_binding,
                       "freeze":freeze_binding,"reference":reference_binding,"audit_report":audit_binding,
                       "formal_p5_output_root":str(self.p5_output),"formal_f9_output_root":str(self.v4_f9_root)}
        self._write_json(authorization_path,authorization)
        authorization_binding={"path":str(authorization_path),"sha256":sha256_file(authorization_path)}
        aggregate_path=self.p5_output/"aggregates"/"aggregate-0001.json"
        aggregate={"schema":"scheme3-nine-model-p5-text-matrix-v1","status":"PASS",
                   "expected_cells":144,"observed_cells":144,"missing_cells":[],
                   "source_sha256":self.current_sources,"source_sha256_after":self.current_sources}
        self._write_json(aggregate_path,aggregate)
        aggregate_binding={"path":str(aggregate_path),"sha256":sha256_file(aggregate_path)}
        marker_path=self.p5_output/marker_contract["filename"]
        if marker_path.exists(): marker_path.unlink()
        if code=="P5_MARKER_INVALID":
            self._write_json(marker_path,{"invalid":"synthetic marker"})
            marker_binding={"path":str(marker_path),"sha256":sha256_file(marker_path),"exists":True}
        else:
            marker_binding={"path":str(marker_path),"sha256":None,"exists":False}
        log_path=owner_root/"p4-gate-refusal.log"
        self._durable_bytes(log_path,f"synthetic closed/fsynced refusal: {code}\n".encode())
        refusal_path=owner_root/"p4-gate-refusal.json"
        if refusal_path.is_symlink(): refusal_path.unlink()
        refusal={"schema":acceptance.P4_GATE_REFUSAL_SCHEMA,"created_utc":"2026-12-08T00:00:00Z",
                 "status":"REFUSED","final_acceptance":False,"candidate":candidate_binding,
                 "freeze":freeze_binding,"reference":reference_binding,"audit_report":audit_binding,
                 "launch_authorization":authorization_binding,"p5_aggregate":aggregate_binding,
                 "terminal_marker":marker_binding,
                 "formal_f9_output_root":{"path":str(self.v4_f9_root),"lexists":False},
                 "error":{"code":code,"stage":"P5_TERMINAL_MARKER","message":f"synthetic {code}"},
                 "log":{"path":str(log_path),"sha256":sha256_file(log_path)},
                 "executed":False,"attempted_cells":0,"jobs":[]}
        self._durable_json(refusal_path,refusal)
        self.args.p4_http_summary=None; self.args.p4_gate_refusal=refusal_path
        self.args.p4_gate_refusal_sha256=sha256_file(refusal_path)
        self.args.launch_authorization=authorization_path
        self.args.launch_authorization_sha256=authorization_binding["sha256"]
        return SimpleNamespace(document=refusal,path=refusal_path,authorization_path=authorization_path,
                               aggregate_path=aggregate_path,marker_path=marker_path,log_path=log_path,
                               validator_path=Path(marker_contract["validator"]["path"]),
                               gate_schema_path=Path(gate_contract["schema"]["path"]))

    def _rewrite_v4_refusal(self, fixture):
        self._durable_json(fixture.path,fixture.document)
        self.args.p4_gate_refusal_sha256=sha256_file(fixture.path)

    def _new_freeze_reference(self, freeze_id):
        path = self.root / f"{freeze_id}.json"
        self._write_json(
            path,
            {
                "schema": acceptance.P4_SOURCE_FREEZE_SCHEMA,
                "id": freeze_id,
                "sources_sha256": self.frozen_sources,
            },
        )
        return {"id": freeze_id, "path": str(path), "sha256": sha256_file(path)}

    def _bind_all_cells_to_freeze(self, reference):
        for (alias, backend), path in self.p4_cell_reports.items():
            report = json.loads(path.read_text())
            report["source_freeze"] = reference
            self._write_json(path, report)
        document = json.loads(self.p4_summary.read_text())
        document["source_freeze"] = reference
        for cell in document["cells"]:
            path = self.p4_cell_reports[(cell["profile"], cell["backend"])]
            cell["cell_report_sha256"] = sha256_file(path)
        self._write_json(self.p4_summary, document)
    def _builder_args(self, reports=None, roots=None, output=None):
        return SimpleNamespace(
            report=list(reports) if reports is not None else None,
            report_root=list(roots) if roots is not None else None,
            output=output or self.root / "built-http-summary-v4.json",
            p4_exclusions=self.exclusions,
        )

    def _all_execution_reports(self):
        return [
            self.p4_cell_reports[(alias, backend)]
            for alias in P5_ALIASES
            if alias in acceptance.MULTIMODAL_ALIASES
            for backend in P5_BACKENDS
        ]

    def _run_builder(self, args):
        with patch.object(summary_builder, "load_p5_text_manifest", return_value=self.manifest):
            with patch.object(acceptance, "ROOT", self.acceptance_root):
                return summary_builder.build_summary(args)

    def _assert_builder_rejected(self, args, pattern):
        with self.assertRaisesRegex(ValueError, pattern):
            self._run_builder(args)
        self.assertFalse(args.output.exists())
    def _run(self):
        with patch.object(acceptance, "load_p5_text_manifest", return_value=self.manifest):
            with patch.object(acceptance, "ROOT", self.acceptance_root):
                return acceptance.aggregate(self.args)

    def _assert_rejected(self, pattern: str):
        with self.assertRaisesRegex(ValueError, pattern):
            self._run()
        self.assertFalse(any((self.output / name).exists() for name in acceptance.OUTPUT_NAMES))

    def _assert_cell_error(self, key, pattern):
        summary = self._run()
        try:
            self.assertEqual(summary["status"], "FAILED")
            self.assertFalse(summary["final_acceptance"])
            self.assertTrue(summary["inventory_complete"])
            self.assertFalse(summary["execution_complete"])
            self.assertEqual(summary["counts"]["expected_cells"], 162)
            self.assertGreaterEqual(summary["counts"]["error_cells"], 1)
            matrix = json.loads((self.output / "matrix.json").read_text())
            self.assertEqual(len(matrix["cells"]), 162)
            matches = [
                cell for cell in matrix["cells"]
                if (cell["profile"], cell["backend"], cell["feature"]) == key
            ]
            self.assertEqual(len(matches), 1)
            self.assertEqual(matches[0]["status"], "ERROR")
            self.assertRegex(matches[0]["validation_error"], pattern)
            self.assertFalse(matches[0]["http_evidence_fabricated"])
        finally:
            for name in acceptance.OUTPUT_NAMES:
                (self.output / name).unlink(missing_ok=True)

    @staticmethod
    def _attempt(root: Path, key=("qwen36", "xgrammar", "F1")) -> Path:
        alias, backend, feature = key
        return root / "cells" / alias / backend / feature / "attempts" / "0001"

    def test_complete_pass_is_exact_156_pass_and_six_intrinsic_na(self):
        summary = self._run()
        self.assertEqual(summary["status"], "PASS")
        self.assertTrue(summary["overall_pass"])
        self.assertTrue(summary["final_acceptance"])
        self.assertTrue(summary["inventory_complete"])
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(summary["counts"]["expected_cells"], 162)
        self.assertEqual(summary["counts"]["error_cells"], 0)
        self.assertEqual(summary["counts"]["incomplete_cells"], 0)
        self.assertEqual(summary["counts"]["pass_cells"], 156)
        self.assertEqual(summary["counts"]["na_cells"], 6)
        self.assertEqual(summary["counts"]["f1_f8"]["pass_cells"], 144)
        self.assertEqual(summary["counts"]["f9"]["pass_cells"], 12)
        matrix = json.loads((self.output / "matrix.json").read_text())
        self.assertEqual(len(matrix["cells"]), 162)
        na = [cell for cell in matrix["cells"] if cell["status"] == "N/A"]
        self.assertEqual(len(na), 6)
        self.assertEqual(
            {(cell["profile"], cell["backend"], cell["feature"]) for cell in na},
            {
                (alias, backend, "F9")
                for alias in acceptance.TEXT_ONLY_ALIASES
                for backend in P5_BACKENDS
            },
        )
        for cell in na:
            self.assertEqual(cell["http_requests"], 0)
            self.assertEqual(cell["evidence"], [])
            self.assertNotIn("cell_report", cell)
            self.assertNotIn("source_freeze_id", cell)
            self.assertIn("intrinsic text-only", cell["reason"])
        f9_pass = [cell for cell in matrix["cells"] if cell["feature"] == "F9" and cell["status"] == "PASS"]
        self.assertEqual(len(f9_pass), 12)
        for cell in f9_pass:
            self.assertEqual(cell["source_freeze_id"], self.freeze_id)
            self.assertEqual(len(cell["evidence"]), 2)
        frozen = summary["inputs"]["p4_http_summary"]["source_freeze"]
        self.assertEqual(frozen["id"], self.freeze_id)
        self.assertEqual(frozen["sources_sha256"], self.frozen_sources)
        self.assertEqual(
            summary["outputs"]["matrix"]["sha256"], sha256_file(self.output / "matrix.json")
        )
        self.assertEqual(
            summary["backend_independent_repetition_disclosure"]["features"],
            ["F1", "F4", "F7"],
        )
        self.assertFalse(summary["scope"]["model_quality_or_performance_claims"])
        self.assertFalse(summary["scope"]["full_weight_claims"])
        materials = json.loads((self.output / "materials.json").read_text())
        self.assertEqual(set(materials["profiles"]), set(P5_ALIASES))
        for alias, material in materials["profiles"].items():
            runtime = material["runtime_artifact"]
            self.assertNotEqual(runtime["file_sha256"], runtime["canonical_payload_digest"])
            self.assertEqual(
                runtime["canonical_payload_digest"], runtime["inventory_bound_artifact_sha256"]
            )
            self.assertEqual(len(material["fixtures"]["native"]["files"]), 3)
            self.assertEqual(len(material["fixtures"]["mixed"]["files"]), 3)

    def test_missing_cell_writes_incomplete_never_pass(self):
        (self._attempt(self.p5_output) / "cell.json").unlink()
        summary = self._run()
        self.assertEqual(summary["status"], "INCOMPLETE")
        self.assertFalse(summary["overall_pass"])
        self.assertFalse(summary["final_acceptance"])
        self.assertTrue(summary["inventory_complete"])
        self.assertFalse(summary["execution_complete"])
        self.assertEqual(summary["counts"]["pass_cells"], 155)
        self.assertEqual(summary["counts"]["missing_cells"], 1)
        self.assertEqual(summary["counts"]["incomplete_cells"], 1)
        self.assertEqual(summary["counts"]["error_cells"], 0)
        self.assertEqual(summary["missing_cells"], [["qwen36", "xgrammar", "F1"]])
        matrix = json.loads((self.output / "matrix.json").read_text())
        self.assertEqual(len(matrix["cells"]), 162)
        target = next(cell for cell in matrix["cells"] if cell["feature"] == "F1" and cell["profile"] == "qwen36" and cell["backend"] == "xgrammar")
        self.assertEqual(target["status"], "INCOMPLETE")

    def test_failed_cell_writes_failed_never_pass(self):
        path = self._attempt(self.p5_output) / "cell.json"
        cell = json.loads(path.read_text())
        cell["status"] = "FAILED"
        cell["returncode"] = 1
        self._write_json(path, cell)
        summary = self._run()
        self.assertEqual(summary["status"], "FAILED")
        self.assertFalse(summary["overall_pass"])
        self.assertFalse(summary["final_acceptance"])
        self.assertTrue(summary["inventory_complete"])
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(summary["counts"]["pass_cells"], 155)
        self.assertEqual(summary["counts"]["failed_cells"], 1)
        self.assertEqual(summary["counts"]["error_cells"], 0)
        self.assertEqual(summary["counts"]["incomplete_cells"], 0)
        self.assertEqual(summary["failed_cells"], [["qwen36", "xgrammar", "F1"]])
        matrix = json.loads((self.output / "matrix.json").read_text())
        self.assertEqual(len(matrix["cells"]), 162)
        self.assertEqual(matrix["cells"][1]["status"], "PASS")
        self.assertEqual(summary["counts"]["na_cells"], 6)

    def test_mid_matrix_failure_preserves_all_remaining_cells(self):
        key = ("kimi26", "guidance", "F5")
        path = self._attempt(self.p5_output, key) / "cell.json"
        cell = json.loads(path.read_text())
        cell["status"] = "FAILED"
        cell["returncode"] = 1
        cell["error"] = "synthetic middle-cell failure"
        self._write_json(path, cell)
        summary = self._run()
        self.assertEqual(summary["status"], "FAILED")
        self.assertFalse(summary["final_acceptance"])
        self.assertTrue(summary["inventory_complete"])
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(summary["counts"]["pass_cells"], 155)
        self.assertEqual(summary["failed_cells"], [list(key)])
        matrix = json.loads((self.output / "matrix.json").read_text())
        self.assertEqual(len(matrix["cells"]), 162)
        by_key = {
            (cell["profile"], cell["backend"], cell["feature"]): cell
            for cell in matrix["cells"]
        }
        self.assertEqual(by_key[key]["status"], "FAILED")
        self.assertEqual(by_key[("minimax3", "guidance", "F8")]["status"], "PASS")
        self.assertEqual(by_key[("qwen36", "xgrammar", "F9")]["status"], "PASS")

    def test_duplicate_p4_cell_is_rejected_without_reports(self):
        document = json.loads(self.p4_summary.read_text())
        document["cells"].append(copy.deepcopy(document["cells"][0]))
        self._write_json(self.p4_summary, document)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "duplicate cell")

    def test_wrong_p4_evidence_hash_is_rejected_without_reports(self):
        document = json.loads(self.p4_summary.read_text())
        document["cells"][0]["evidence_sha256"] = "0" * 64
        self._write_json(self.p4_summary, document)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "evidence SHA-256 mismatch")

    def test_wrong_p5_evidence_hash_is_rejected_without_reports(self):
        path = self._attempt(self.p5_output) / "cell.json"
        cell = json.loads(path.read_text())
        cell["files_sha256"]["driver.log"] = "0" * 64
        self._write_json(path, cell)
        self._assert_cell_error(("qwen36", "xgrammar", "F1"), "checksum mismatch")

    def test_excluded_evidence_path_is_rejected_without_reports(self):
        evidence = self.p4_evidence["qwen36"]
        self._write_json(
            self.exclusions,
            {
                "schema": acceptance.P4_EXCLUSIONS_SCHEMA,
                "status": "ACTIVE_EXCLUSIONS",
                "final_aggregator_must_reject": True,
                "exclusions": [
                    {
                        "id": "SYNTHETIC-EXCLUSION",
                        "paths": [str(evidence)],
                        "sha256": sha256_file(evidence),
                    }
                ],
            },
        )
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "exclusion register")

    def test_wrong_current_source_hash_is_rejected_without_reports(self):
        attempt = self._attempt(self.p5_output)
        command_path = attempt / "command.json"
        command = json.loads(command_path.read_text())
        first_source = p5_runner.SOURCE_FILES[0]
        command["source_sha256"][first_source] = "0" * 64
        self._write_json(command_path, command)
        cell_path = attempt / "cell.json"
        cell = json.loads(cell_path.read_text())
        cell["files_sha256"]["command.json"] = sha256_file(command_path)
        self._write_json(cell_path, cell)
        self._assert_cell_error(("qwen36", "xgrammar", "F1"), "SOURCE_FILES")

    def test_p5_required_sources_current_and_final_freeze_bindings_pass(self):
        sources = sorted(acceptance.P5_REQUIRED_SOURCE_FILES)
        for source in sources:
            self.assertIn(source, p5_runner.SOURCE_FILES)
            self.assertIn(source, acceptance.F9_SHARED_SOURCE_FILES)
            self.assertIn(source, acceptance.F9_REQUIRED_FREEZE_SOURCES)
            self.assertIn(source, self.current_sources)
            self.assertIn(source, self.frozen_sources)
        unified = self._run()
        self.assertEqual(unified["status"], "PASS")
        frozen = unified["inputs"]["p4_http_summary"]["source_freeze"]["sources_sha256"]
        for source in sources:
            self.assertEqual(unified["inputs"]["source_sha256"][source], self.current_sources[source])
            self.assertIn(source, unified["inputs"]["p5_runner_source_files"])
            self.assertEqual(frozen[source], self.frozen_sources[source])

    def test_p5_required_command_sources_missing_empty_or_replaced_fail(self):
        attempt = self._attempt(self.p5_output)
        command_path = attempt / "command.json"
        cell_path = attempt / "cell.json"
        original_command = json.loads(command_path.read_text())
        original_cell = json.loads(cell_path.read_text())
        for source in sorted(acceptance.P5_REQUIRED_SOURCE_FILES):
            for mutation in ("missing", "empty_sha", "wrong_path"):
                with self.subTest(source=source, mutation=mutation):
                    command = copy.deepcopy(original_command)
                    if mutation == "missing":
                        del command["source_sha256"][source]
                    elif mutation == "empty_sha":
                        command["source_sha256"][source] = ""
                    else:
                        digest = command["source_sha256"].pop(source)
                        command["source_sha256"][source + ".replaced"] = digest
                    self._write_json(command_path, command)
                    cell = copy.deepcopy(original_cell)
                    cell["files_sha256"]["command.json"] = sha256_file(command_path)
                    self._write_json(cell_path, cell)
                    self._assert_cell_error(("qwen36", "xgrammar", "F1"), "SOURCE_FILES")

    def test_p5_required_final_freeze_sources_missing_empty_or_replaced_fail(self):
        original = json.loads(self.source_freeze_path.read_text())
        wrong_paths = {}
        wrong_relative = {}
        for source in sorted(acceptance.P5_REQUIRED_SOURCE_FILES):
            parent, filename = source.rsplit("/", 1)
            wrong_relative[source] = parent + "/wrong_" + filename
            wrong_path = self.acceptance_root / wrong_relative[source]
            wrong_path.parent.mkdir(parents=True, exist_ok=True)
            wrong_path.write_bytes(f"synthetic wrong source path: {source}\n".encode())
            wrong_paths[source] = wrong_path
        for source in sorted(acceptance.P5_REQUIRED_SOURCE_FILES):
            for mutation in ("missing", "empty_sha", "wrong_path"):
                with self.subTest(source=source, mutation=mutation):
                    freeze = copy.deepcopy(original)
                    if mutation == "missing":
                        del freeze["sources_sha256"][source]
                    elif mutation == "empty_sha":
                        freeze["sources_sha256"][source] = ""
                    else:
                        del freeze["sources_sha256"][source]
                        freeze["sources_sha256"][wrong_relative[source]] = sha256_file(wrong_paths[source])
                    self._write_json(self.source_freeze_path, freeze)
                    reference = dict(self.source_freeze_reference)
                    reference["sha256"] = sha256_file(self.source_freeze_path)
                    self._bind_all_cells_to_freeze(reference)
                    self._assert_rejected("source[-_]freeze")

    def test_text_only_f9_http_cell_violates_na_exactness(self):
        document = json.loads(self.p4_summary.read_text())
        evidence = self.p4_evidence["qwen36"]
        document["cells"].append(
            {
                "attempt": 1,
                "backend": "xgrammar",
                "evidence": str(evidence),
                "evidence_sha256": sha256_file(evidence),
                "feature": "F9",
                "profile": "glm52",
                "status": "PASS",
            }
        )
        self._write_json(self.p4_summary, document)
        self._assert_rejected("unexpected/non-multimodal")

    def test_v2_new_kimi_and_former_paths_are_excluded(self):
        self.assertEqual(
            acceptance.DEFAULT_P4_EXCLUSIONS,
            ROOT / "verification/reports/nine-model-p4/evidence-exclusions-v3.json",
        )
        self._use_real_v2_exclusions()
        relative_paths = (
            "verification/reports/nine-model-p4/kimi-fixtures-v5.json",
            "verification/reports/nine-model-p4/kimi-fixtures-v5-invalid-harness.json",
            "verification/reports/nine-model-p4/kimi-fixtures-v6.json",
            "verification/reports/nine-model-p4/kimi-fixtures-v7-pre-regression-binding.json",
        )
        for relative in relative_paths:
            with self.subTest(excluded=relative):
                evidence = self.acceptance_root / relative
                self._write_json(evidence, {"synthetic_excluded_evidence": relative})
                self._point_first_p4_cell_at(evidence)
                with patch.object(acceptance, "ROOT", self.acceptance_root):
                    self._assert_cell_error(("qwen36", "xgrammar", "F9"), "exclusion register")

    def test_v2_pending_replacement_is_not_acceptance_evidence(self):
        self._use_real_v2_exclusions()
        evidence = self.acceptance_root / "verification/reports/nine-model-p4/native-summary-v3.json"
        self._write_json(evidence, {"status": "PASS", "synthetic_pending_replacement": True})
        self._point_first_p4_cell_at(evidence)
        with patch.object(acceptance, "ROOT", self.acceptance_root):
            self._assert_cell_error(("qwen36", "xgrammar", "F9"), "unreviewed replacement")

    def test_v2_reviewed_replacement_must_match_pinned_sha(self):
        self._use_real_v2_exclusions()
        evidence = self.acceptance_root / "verification/reports/nine-model-p4/kimi-fixtures-v7.json"
        self._write_json(evidence, {"status": "PASS", "synthetic_wrong_reviewed_bytes": True})
        self._point_first_p4_cell_at(evidence)
        with patch.object(acceptance, "ROOT", self.acceptance_root):
            self._assert_cell_error(("qwen36", "xgrammar", "F9"), "reviewed replacement SHA-256")
    def test_missing_summary_source_freeze_is_rejected(self):
        document = json.loads(self.p4_summary.read_text())
        del document["source_freeze"]
        self._write_json(self.p4_summary, document)
        self._assert_rejected("source_freeze")

    def test_missing_execution_cell_report_fields_are_rejected(self):
        document, cell = self._summary_cell()
        del cell["cell_report"]
        self._write_json(self.p4_summary, document)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "incomplete final cell schema")

    def test_missing_execution_report_freeze_is_rejected(self):
        path = self.p4_cell_reports[("qwen36", "xgrammar")]
        report = json.loads(path.read_text())
        del report["source_freeze"]
        self._write_json(path, report)
        self._update_summary_cell_report_sha()
        self._assert_rejected("source_freeze")

    def test_execution_cell_report_tamper_without_summary_sha_is_rejected(self):
        path = self.p4_cell_reports[("qwen36", "xgrammar")]
        report = json.loads(path.read_text())
        report["status"] = "FAILED"
        self._write_json(path, report)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "evidence SHA-256 mismatch")

    def test_execution_cell_identity_mismatch_is_rejected_even_with_new_sha(self):
        path = self.p4_cell_reports[("qwen36", "xgrammar")]
        original = json.loads(path.read_text())
        changes = (
            ("status", "FAILED"),
            ("profile", "qwen38"),
            ("backend", "guidance"),
            ("attempt", 2),
            ("attempt", 0),
            ("feature", "F8"),
        )
        for field, value in changes:
            with self.subTest(field=field):
                report = copy.deepcopy(original)
                report[field] = value
                self._write_json(path, report)
                self._update_summary_cell_report_sha()
                self._assert_cell_error(("qwen36", "xgrammar", "F9"), "mismatch")

    def test_mismatched_execution_freeze_is_rejected(self):
        other = self._new_freeze_reference("other-final-freeze")
        path = self.p4_cell_reports[("qwen36", "xgrammar")]
        report = json.loads(path.read_text())
        report["source_freeze"] = other
        self._write_json(path, report)
        self._update_summary_cell_report_sha()
        self._assert_rejected("final source freeze")

    def test_summary_only_freeze_change_cannot_rebind_old_cells(self):
        document = json.loads(self.p4_summary.read_text())
        document["source_freeze"] = self._new_freeze_reference("summary-only-freeze")
        self._write_json(self.p4_summary, document)
        self._assert_rejected("final source freeze")

    def test_current_source_change_invalidates_published_freeze(self):
        source = self.acceptance_root / "../vllm/vllm/v1/structured_output/backend_xgrammar.py"
        source.write_bytes(source.read_bytes() + b"post-freeze source change\n")
        self._assert_rejected("current source SHA mismatch")

    def test_missing_model_harness_source_is_rejected_across_all_cells(self):
        freeze = json.loads(self.source_freeze_path.read_text())
        del freeze["sources_sha256"]["scripts/run_p4_qwen_http.py"]
        self._write_json(self.source_freeze_path, freeze)
        reference = dict(self.source_freeze_reference)
        reference["sha256"] = sha256_file(self.source_freeze_path)
        self._bind_all_cells_to_freeze(reference)
        self._assert_rejected("lacks shared/worker/model-harness")

    def test_model_total_report_cannot_substitute_for_execution_cell_report(self):
        document, cell = self._summary_cell()
        cell["cell_report"] = cell["evidence"]
        cell["cell_report_sha256"] = cell["evidence_sha256"]
        self._write_json(self.p4_summary, document)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "must not be the model-level aggregate")

    def test_excluded_scoped_http_summary_v3_cannot_be_reused(self):
        self.args.p4_http_summary = ROOT / "verification/reports/nine-model-p4/http-summary-v3.json"
        self.args.p4_exclusions = ROOT / "verification/reports/nine-model-p4/evidence-exclusions-v3.json"
        with patch.object(acceptance, "load_p5_text_manifest", return_value=self.manifest):
            with self.assertRaisesRegex(ValueError, "exclusion register"):
                acceptance.aggregate(self.args)
        self.assertFalse(any((self.output / name).exists() for name in acceptance.OUTPUT_NAMES))
    def test_execution_to_model_evidence_rebinding_is_rejected(self):
        other = self.root / "p4-evidence" / "other-model-total.json"
        self._write_json(other, {"status": "PASS", "other": True})
        path = self.p4_cell_reports[("qwen36", "xgrammar")]
        original = json.loads(path.read_text())
        changes = (
            ("evidence", str(other)),
            ("evidence_sha256", sha256_file(other)),
            ("scope", "post-hoc changed scope"),
        )
        for field, value in changes:
            with self.subTest(field=field):
                report = copy.deepcopy(original)
                report[field] = value
                self._write_json(path, report)
                self._update_summary_cell_report_sha()
                self._assert_cell_error(("qwen36", "xgrammar", "F9"), "do not exactly match")

    def test_execution_missing_model_evidence_binding_fields_is_rejected(self):
        path = self.p4_cell_reports[("qwen36", "xgrammar")]
        original = json.loads(path.read_text())
        for field in ("evidence", "evidence_sha256", "scope"):
            with self.subTest(field=field):
                report = copy.deepcopy(original)
                del report[field]
                self._write_json(path, report)
                self._update_summary_cell_report_sha()
                self._assert_cell_error(("qwen36", "xgrammar", "F9"), "do not exactly match")
    def test_summary_evidence_rebinding_against_execution_report_is_rejected(self):
        other = self.root / "p4-evidence" / "other-model-total.json"
        self._write_json(other, {"status": "PASS", "other": True})
        document, cell = self._summary_cell()
        cell["evidence"] = str(other)
        cell["evidence_sha256"] = sha256_file(other)
        self._write_json(self.p4_summary, document)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "do not exactly match")

    def test_builder_explicit_and_discovery_inputs_feed_unified_acceptance(self):
        for mode in ("explicit", "discovery"):
            with self.subTest(mode=mode):
                output = self.root / f"built-{mode}-summary.json"
                args = self._builder_args(
                    reports=self._all_execution_reports() if mode == "explicit" else None,
                    roots=[self.root / "p4-cell-runs"] if mode == "discovery" else None,
                    output=output,
                )
                built = self._run_builder(args)
                self.assertEqual(built["status"], "PASS")
                self.assertEqual(built["source_freeze"], self.source_freeze_reference)
                self.assertEqual(len(built["cells"]), 12)
                self.assertEqual(len(built["intrinsic_na_cells"]), 6)
                self.assertEqual(built["f9_inventory_cells"], 18)
                self.assertTrue(built["final_acceptance"])
                self.assertTrue(built["final_matrix_aggregation_pending"])
                self.assertFalse(built["generator"]["freeze_accepted_as_summary_time_input"])
                for cell in built["cells"]:
                    report = json.loads(Path(cell["cell_report"]).read_text())
                    self.assertEqual(cell["evidence"], report["evidence"])
                    self.assertEqual(cell["evidence_sha256"], report["evidence_sha256"])
                    self.assertEqual(cell["scope"], report["scope"])
                    self.assertNotEqual(cell["cell_report"], cell["evidence"])
                self.args.p4_http_summary = output
                self.args.output = self.root / f"unified-{mode}"
                unified = self._run()
                self.assertEqual(unified["status"], "PASS")
                self.assertEqual(unified["counts"]["pass_cells"], 156)

    def test_v4_valid_refusal_generates_complete_logical_partial_inventory(self):
        for code in ("P5_MARKER_MISSING", "P5_MARKER_INVALID"):
            with self.subTest(code=code):
                self._build_v4_refusal(code)
                summary=self._run()
                self.assertEqual(summary["status"],"INCOMPLETE")
                self.assertFalse(summary["overall_pass"]); self.assertFalse(summary["final_acceptance"])
                self.assertTrue(summary["inventory_complete"]); self.assertFalse(summary["execution_complete"])
                self.assertEqual(summary["counts"]["pass_cells"],144)
                self.assertEqual(summary["counts"]["incomplete_cells"],12)
                self.assertEqual(summary["counts"]["na_cells"],6)
                self.assertEqual(summary["counts"]["failed_cells"],0)
                self.assertIsNone(summary["p4_http_summary"])
                self.assertEqual(summary["provenance"],"p4_gate_refusal")
                self.assertIsNone(summary["inputs"]["p4_http_summary"])
                provenance=summary["inputs"]["p4_gate_refusal"]
                self.assertTrue(provenance["shared_p5_validator_rejected_marker"])
                self.assertEqual(provenance["error"]["code"],code)
                self.assertEqual(provenance["terminal_marker_contract"]["filename"],"completion-marker-v2.json")
                self.assertEqual(provenance["p4_gate_refusal_contract"]["schema_id"],acceptance.P4_GATE_REFUSAL_SCHEMA)
                self.assertEqual(provenance["owner_orchestration_root"],str(self.root/"owner-orchestration"))
                matrix=json.loads((self.output/"matrix.json").read_text())
                self.assertEqual(len(matrix["cells"]),162)
                refused=[cell for cell in matrix["cells"] if cell["feature"]=="F9"
                         and cell["profile"] in acceptance.MULTIMODAL_ALIASES]
                self.assertEqual(len(refused),12)
                for cell in refused:
                    self.assertEqual(cell["status"],"INCOMPLETE")
                    self.assertIsNone(cell["attempt"]); self.assertEqual(cell["evidence"],[])
                    self.assertIsNone(cell["cell_report"])
                    self.assertEqual(cell["reason"],"GATE_REFUSED_BEFORE_EXECUTION")
                for name in acceptance.OUTPUT_NAMES: (self.output/name).unlink()

    def test_v4_refusal_preserves_actual_p5_failed_cell_and_total_status(self):
        path=self._attempt(self.p5_output)/"cell.json"; cell=json.loads(path.read_text())
        cell["status"]="FAILED"; cell["returncode"]=1; self._write_json(path,cell)
        self._build_v4_refusal(); summary=self._run()
        self.assertEqual(summary["status"],"FAILED")
        self.assertEqual(summary["counts"]["pass_cells"],143)
        self.assertEqual(summary["counts"]["failed_cells"],1)
        self.assertEqual(summary["counts"]["incomplete_cells"],12)
        self.assertEqual(summary["failed_cells"],[["qwen36","xgrammar","F1"]])

    def test_v4_summary_refusal_xor_and_four_trust_roots_are_mandatory(self):
        fixture=self._build_v4_refusal()
        auth_sha=sha256_file(fixture.authorization_path); refusal_sha=sha256_file(fixture.path)
        cases={"none":(None,None,None,None,None),
               "both":(self.p4_summary,fixture.path,refusal_sha,fixture.authorization_path,auth_sha),
               "no_refusal_sha":(None,fixture.path,None,fixture.authorization_path,auth_sha),
               "no_auth":(None,fixture.path,refusal_sha,None,None),
               "summary_without_auth":(self.p4_summary,None,None,None,None),
               "summary_with_refusal_sha":(self.p4_summary,None,refusal_sha,fixture.authorization_path,auth_sha)}
        for name,values in cases.items():
            with self.subTest(name=name):
                (self.args.p4_http_summary,self.args.p4_gate_refusal,self.args.p4_gate_refusal_sha256,
                 self.args.launch_authorization,self.args.launch_authorization_sha256)=values
                self._assert_rejected("XOR|trust-root|trust roots|forbids")

    def test_v4_refusal_external_raw_hash_allowlists_fail_closed(self):
        original_sha=self.args.launch_authorization_sha256
        self.args.launch_authorization_sha256="0"*64
        self._assert_rejected("summary launch authorization.*independent CLI allowlist")
        self.args.launch_authorization_sha256=original_sha
        fixture=self._build_v4_refusal()
        for field in ("p4_gate_refusal_sha256","launch_authorization_sha256"):
            with self.subTest(field=field):
                original=getattr(self.args,field); setattr(self.args,field,"0"*64)
                self._assert_rejected("independent CLI allowlist"); setattr(self.args,field,original)

    def test_v4_refusal_nonexecution_and_f9_absence_tamper_fail_closed(self):
        for mutation in ("executed","attempted_cells","jobs","final_acceptance","f9_root"):
            with self.subTest(mutation=mutation):
                fixture=self._build_v4_refusal()
                if mutation=="f9_root": self.v4_f9_root.mkdir()
                else:
                    fixture.document[mutation]={"executed":True,"attempted_cells":1,"jobs":[{}],
                                                "final_acceptance":True}[mutation]
                    self._rewrite_v4_refusal(fixture)
                self._assert_rejected("non-execution|F9 root|lexists")

    def test_v4_refusal_aggregate_marker_log_and_validator_tamper_fail_closed(self):
        for mutation in ("aggregate","marker","log","validator","gate_schema"):
            with self.subTest(mutation=mutation):
                fixture=self._build_v4_refusal("P5_MARKER_INVALID" if mutation=="marker" else "P5_MARKER_MISSING")
                if mutation=="aggregate":
                    fixture.aggregate_path.write_bytes(b'{"tampered":true}\n'); pattern="P5 aggregate SHA256"
                elif mutation=="marker":
                    fixture.marker_path.write_bytes(b'{"tampered":true}\n'); pattern="marker raw SHA256"
                elif mutation=="log":
                    fixture.log_path.write_bytes(b""); pattern="log raw SHA256|empty log"
                elif mutation=="validator":
                    fixture.validator_path.write_bytes(b"# tampered validator\n"); pattern="validator raw SHA256"
                else:
                    fixture.gate_schema_path.write_bytes(b"{}\n"); pattern="p4_gate_refusal schema raw SHA256"
                self._assert_rejected(pattern)

    def test_v4_refusal_owner_root_and_exact_path_tamper_fail_closed(self):
        mutations=("moved_both","moved_refusal","moved_log","wrong_filename","symlink_refusal","relative_alias")
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                fixture=self._build_v4_refusal()
                wrong_root=self.root/"not-the-freeze-owner-root"; wrong_root.mkdir(exist_ok=True)
                if mutation=="moved_both":
                    moved_log=wrong_root/fixture.log_path.name; shutil.copy2(fixture.log_path,moved_log)
                    fixture.document["log"]={"path":str(moved_log),"sha256":sha256_file(moved_log)}
                    moved=wrong_root/fixture.path.name; self._durable_json(moved,fixture.document)
                    self.args.p4_gate_refusal=moved; self.args.p4_gate_refusal_sha256=sha256_file(moved)
                    pattern="exactly equal freeze owner root"
                elif mutation=="moved_refusal":
                    moved=wrong_root/fixture.path.name; shutil.copy2(fixture.path,moved)
                    self.args.p4_gate_refusal=moved; self.args.p4_gate_refusal_sha256=sha256_file(moved)
                    pattern="exactly equal freeze owner root"
                elif mutation=="moved_log":
                    moved_log=wrong_root/fixture.log_path.name; shutil.copy2(fixture.log_path,moved_log)
                    fixture.document["log"]={"path":str(moved_log),"sha256":sha256_file(moved_log)}
                    self._rewrite_v4_refusal(fixture); pattern="owner-root contract paths"
                elif mutation=="wrong_filename":
                    moved=fixture.path.parent/"wrong-refusal-name.json"; shutil.copy2(fixture.path,moved)
                    self.args.p4_gate_refusal=moved; self.args.p4_gate_refusal_sha256=sha256_file(moved)
                    pattern="nested filename|exactly equal freeze owner root"
                elif mutation=="symlink_refusal":
                    real=fixture.path.parent/"real-refusal-copy.json"
                    fixture.path.rename(real); fixture.path.symlink_to(real)
                    pattern="symlink|canonical"
                else:
                    self.args.p4_gate_refusal=Path(os.path.relpath(fixture.path,Path.cwd()))
                    pattern="relative alias"
                self._assert_rejected(pattern)

    def test_v4_invalid_marker_refusal_requires_bound_validator_failure(self):
        fixture=self._build_v4_refusal("P5_MARKER_INVALID")
        stub=self.root/"validator-that-wrongly-passes.py"
        stub.write_text("MARKER_FILENAME='completion-marker-v2.json'\n"
                        "MARKER_SCHEMA='scheme3-p5-complete144-terminal-marker-v2'\n"
                        "def load_and_validate_completion_marker(marker_path, schema_path):\n    return {'marker': {}}\n")
        real_spec=importlib.util.spec_from_file_location
        with patch.object(acceptance.importlib.util,"spec_from_file_location",
                          side_effect=lambda name,path:real_spec(name,stub)):
            self._assert_rejected("validator unexpectedly accepted")

    def test_complete_execution_format_all_pass_unified(self):
        self._make_complete_p4_summary()
        summary = self._run()
        self.assertEqual(summary["status"], "PASS")
        self.assertTrue(summary["final_acceptance"])
        self.assertEqual(summary["counts"]["pass_cells"], 156)
        self.assertEqual(summary["counts"]["f9"]["pass_cells"], 12)

    def test_complete_execution_format_valid_failed_unified(self):
        document = self._make_complete_p4_summary()
        evidence = self.p4_evidence["qwen36"]
        self._write_json(evidence, {"status": "FAILED", "failure": "synthetic failed model total"})
        for index, cell in enumerate(document["cells"][:2]):
            report_path = Path(cell["cell_report"])
            report = json.loads(report_path.read_text())
            report["status"] = "FAILED"
            report["failure"] = "synthetic failed execution"
            report["evidence_sha256"] = sha256_file(evidence)
            self._write_json(report_path, report)
            cell.update({
                "status": "FAILED", "reported_status": "FAILED",
                "evidence_sha256": sha256_file(evidence),
                "cell_report_sha256": sha256_file(report_path),
                "final_acceptance_eligible": False,
            })
            document["jobs"][index]["cell_report_sha256"] = cell["cell_report_sha256"]
        document["jobs_sha256"] = digest_json(document["jobs"])
        self._write_json(self.p4_summary, document)
        summary = self._run()
        self.assertEqual(summary["status"], "FAILED")
        self.assertTrue(summary["execution_complete"])
        self.assertEqual(summary["counts"]["pass_cells"], 154)
        self.assertEqual(summary["counts"]["failed_cells"], 2)
        self.assertEqual(summary["counts"]["error_cells"], 0)

    def test_complete_execution_error_and_incomplete_nullable_evidence(self):
        document = self._make_complete_p4_summary()
        expected_paths = []
        for index, status, reported, message in (
            (0, "INCOMPLETE", None, "synthetic missing execution report"),
            (1, "ERROR", "FAILED", "synthetic FAILED/model-total inconsistency"),
        ):
            cell = document["cells"][index]
            expected_paths.append(cell["cell_report"])
            cell.update({
                "status": status, "reported_status": reported,
                "evidence": None, "evidence_sha256": None, "scope": None,
                "cell_report_sha256": None, "validation_error": message,
                "final_acceptance_eligible": False,
            })
            document["jobs"][index]["cell_report_sha256"] = None
        document["jobs_sha256"] = digest_json(document["jobs"])
        self._write_json(self.p4_summary, document)
        summary = self._run()
        self.assertEqual(summary["status"], "FAILED")
        self.assertFalse(summary["final_acceptance"])
        self.assertFalse(summary["execution_complete"])
        self.assertTrue(summary["inventory_complete"])
        self.assertEqual(summary["counts"]["pass_cells"], 154)
        self.assertEqual(summary["counts"]["error_cells"], 1)
        self.assertEqual(summary["counts"]["incomplete_cells"], 1)
        matrix = json.loads((self.output / "matrix.json").read_text())
        selected = [cell for cell in matrix["cells"] if cell["profile"] == "qwen36" and cell["feature"] == "F9"]
        self.assertEqual([cell["status"] for cell in selected], ["INCOMPLETE", "ERROR"])
        for index, cell in enumerate(selected):
            self.assertEqual(cell["attempt"], 1)
            self.assertEqual(cell["cell_report"], expected_paths[index])
            self.assertEqual(cell["evidence"], [])
        self.assertIsNone(selected[0]["reported_status"])
        self.assertEqual(selected[0]["validation_error"], "synthetic missing execution report")
        self.assertEqual(selected[1]["reported_status"], "FAILED")
        self.assertEqual(selected[1]["validation_error"], "synthetic FAILED/model-total inconsistency")

    def test_complete_execution_fixed_job_binding_mismatch_is_cell_error(self):
        document = self._make_complete_p4_summary()
        document["cells"][0]["attempt"] = 2
        self._write_json(self.p4_summary, document)
        self._assert_cell_error(("qwen36", "xgrammar", "F9"), "fixed job binding")

    def test_complete_execution_global_freeze_errors_remain_hard_failure(self):
        document = self._make_complete_p4_summary()
        document["validation"]["post_inventory_global_errors"] = [{"stage": "post_inventory_source_freeze"}]
        self._write_json(self.p4_summary, document)
        self._assert_rejected("post-inventory global")

    def test_builder_rejects_missing_and_duplicate_cell_keys(self):
        reports = self._all_execution_reports()
        cases = (
            ("missing", reports[:-1], "exactly the twelve expected keys"),
            ("duplicate", reports + [reports[0]], "duplicate final cell key"),
        )
        for name, selected, pattern in cases:
            with self.subTest(case=name):
                args = self._builder_args(
                    reports=selected, output=self.root / f"builder-{name}.json"
                )
                self._assert_builder_rejected(args, pattern)

    def test_builder_preserves_failed_cells_and_unified_partial_inventory(self):
        evidence = self.p4_evidence["qwen36"]
        self._write_json(evidence, {
            "status": "FAILED", "failure": "synthetic F9 execution failure",
            "synthetic_multimodal_http": "qwen36",
        })
        for backend in P5_BACKENDS:
            path = self.p4_cell_reports[("qwen36", backend)]
            report = json.loads(path.read_text())
            report["status"] = "FAILED"
            report["failure"] = "synthetic F9 execution failure"
            report["evidence_sha256"] = sha256_file(evidence)
            self._write_json(path, report)
        args = self._builder_args(reports=self._all_execution_reports())
        built = self._run_builder(args)
        self.assertEqual(built["status"], "FAILED")
        self.assertFalse(built["final_acceptance"])
        self.assertTrue(built["overall_p4_complete"])
        self.assertEqual(built["http_cells_pass"], 10)
        self.assertEqual(built["http_cells_failed"], 2)
        self.assertEqual(built["http_cells_error"], 0)
        self.assertEqual(len(built["cells"]), 12)
        self.assertEqual(len(built["intrinsic_na_cells"]), 6)
        self.assertEqual(built["f9_inventory_cells"], 18)
        self.args.p4_http_summary = args.output
        self.args.output = self.root / "partial-f9-unified"
        unified = self._run()
        self.assertEqual(unified["status"], "FAILED")
        self.assertFalse(unified["final_acceptance"])
        self.assertTrue(unified["inventory_complete"])
        self.assertTrue(unified["execution_complete"])
        self.assertEqual(unified["counts"]["pass_cells"], 154)
        self.assertEqual(unified["counts"]["failed_cells"], 2)
        self.assertEqual(unified["counts"]["error_cells"], 0)
        matrix = json.loads((self.args.output / "matrix.json").read_text())
        self.assertEqual(len(matrix["cells"]), 162)

    def test_builder_rejects_current_source_drift(self):
        source = self.acceptance_root / "../vllm/vllm/v1/structured_output/backend_guidance.py"
        source.write_bytes(source.read_bytes() + b"builder current drift\n")
        args = self._builder_args(reports=self._all_execution_reports())
        self._assert_builder_rejected(args, "current source SHA mismatch")

    def test_builder_rejects_mismatched_execution_freeze(self):
        other = self._new_freeze_reference("builder-other-freeze")
        path = self.p4_cell_reports[("qwen36", "guidance")]
        report = json.loads(path.read_text())
        report["source_freeze"] = other
        self._write_json(path, report)
        args = self._builder_args(reports=self._all_execution_reports())
        self._assert_builder_rejected(args, "differs literally")

    def test_builder_validates_model_total_report_status(self):
        evidence = self.p4_evidence["qwen36"]
        self._write_json(evidence, {"status": "FAILED", "synthetic_multimodal_http": "qwen36"})
        for backend in P5_BACKENDS:
            path = self.p4_cell_reports[("qwen36", backend)]
            report = json.loads(path.read_text())
            report["evidence_sha256"] = sha256_file(evidence)
            self._write_json(path, report)
        args = self._builder_args(reports=self._all_execution_reports())
        self._assert_builder_rejected(args, "model-total evidence status mismatch")

    def test_builder_refuses_to_overwrite_summary(self):
        args = self._builder_args(reports=self._all_execution_reports())
        self._run_builder(args)
        before = args.output.read_bytes()
        with self.assertRaises(FileExistsError):
            self._run_builder(args)
        self.assertEqual(args.output.read_bytes(), before)
    def test_llguidance_rust_sources_are_required_and_accepted(self):
        rust_sources = {
            "../llguidance/parser/src/scheme3.rs",
            "../llguidance/parser/src/scheme3/wire.rs",
            "../llguidance/Cargo.lock",
            "../llguidance/rust-toolchain.toml",
        }
        self.assertTrue(rust_sources <= acceptance.F9_REQUIRED_FREEZE_SOURCES)
        self.assertTrue(rust_sources <= set(self.frozen_sources))
        optional = self.acceptance_root / "../llguidance/parser/Cargo.toml"
        optional.write_text("[package]\nname = 'synthetic'\n")
        with patch.object(acceptance, "ROOT", self.acceptance_root):
            name, path = acceptance._freeze_source_path("../llguidance/parser/Cargo.toml")
            self.assertEqual(path, optional)
            self.assertEqual(name, "../llguidance/parser/Cargo.toml")
        unified = self._run()
        self.assertEqual(unified["status"], "PASS")
        frozen = unified["inputs"]["p4_http_summary"]["source_freeze"]["sources_sha256"]
        for source in rust_sources:
            self.assertEqual(frozen[source], self.frozen_sources[source])
        built = self._run_builder(
            self._builder_args(
                reports=self._all_execution_reports(),
                output=self.root / "rust-http-summary-v4.json",
            )
        )
        self.assertEqual(built["status"], "PASS")

    def test_llguidance_source_path_escape_forms_are_rejected(self):
        invalid = (
            "../llguidance/parser/src/../scheme3.rs",
            "../llguidance/parser/../../outside.rs",
            "../llguidance/../outside.rs",
            "../llguidance//Cargo.lock",
            "../llguidance/./Cargo.lock",
            "../llguidance\\Cargo.lock",
            "../../llguidance/Cargo.lock",
            "../llguidancex/Cargo.lock",
            "../llguidance",
            "/tmp/llguidance/Cargo.lock",
            "C:/llguidance/Cargo.lock",
        )
        with patch.object(acceptance, "ROOT", self.acceptance_root):
            for name in invalid:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(ValueError, "freeze"):
                        acceptance._freeze_source_path(name)
            outside = self.root / "outside-llguidance.rs"
            outside.write_text("outside\n")
            link = self.acceptance_root / "../llguidance/parser/src/escape.rs"
            link.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, "resolves outside"):
                acceptance._freeze_source_path("../llguidance/parser/src/escape.rs")

    def test_aggregator_and_builder_reject_llguidance_manifest_traversal(self):
        freeze = json.loads(self.source_freeze_path.read_text())
        freeze["sources_sha256"]["../llguidance/parser/../Cargo.lock"] = "0" * 64
        self._write_json(self.source_freeze_path, freeze)
        reference = dict(self.source_freeze_reference)
        reference["sha256"] = sha256_file(self.source_freeze_path)
        self._bind_all_cells_to_freeze(reference)
        self._assert_rejected("escapes llguidance root")
        args = self._builder_args(
            reports=self._all_execution_reports(),
            output=self.root / "traversal-http-summary-v4.json",
        )
        self._assert_builder_rejected(args, "escapes llguidance root")
    def test_parity_v2_all_f1_f8_semantic_invalid_reports_pass(self):
        for feature in P5_FEATURES:
            for backend in P5_BACKENDS:
                with self.subTest(feature=feature, backend=backend):
                    report = self._parity_report("canonical-synthetic", backend, feature)
                    acceptance._validate_parity_execution_report(report, feature, backend, "positive parity")
                    if feature in {"F6", "F8"}:
                        stats = report["cases"][0]["parity"]["speculative_stats"]
                        self.assertEqual(stats["native"]["accepted_tokens"], 0)
                        self.assertEqual(stats["mixed"]["accepted_tokens"], 0)
        for feature, validator in (
            ("F2", acceptance._validate_f2_execution_report),
            ("F3", acceptance._validate_f3_execution_report),
        ):
            report = self._parity_report("canonical-synthetic", "xgrammar", feature)
            validator(report, "xgrammar", "thin feature entry")

    def test_parity_semantic_validity_and_tool_call_content_are_diagnostic_only(self):
        for valid in (False, True):
            with self.subTest(feature="F2", semantic_valid=valid):
                report = self._parity_report("canonical-synthetic", "xgrammar", "F2", semantic_valid=valid)
                acceptance._validate_f2_execution_report(report, "xgrammar", "semantic diagnostic")
        report = self._parity_report("canonical-synthetic", "xgrammar", "F3")
        for index, case in enumerate(report["cases"]):
            diagnostics = case["parity"]["semantic_diagnostics"]
            diagnostics["native_nonstream"] = {
                "valid": False, "error": "offline wrong-city unit fixture",
                "calls": 7, "name": "wrong_function", "arguments": {"city": "Berlin"},
            }
            diagnostics["native_stream"] = {"valid": True, "calls": 0}
            diagnostics["mixed_nonstream"] = {"valid": False, "calls": 0, "error": "missing call"}
            diagnostics["mixed_stream"] = {"valid": False, "calls": 2, "error": "multi call"}
        acceptance._validate_f3_execution_report(report, "xgrammar", "wrong semantic content is diagnostic")

    def test_parity_every_f2_f3_case_requires_native_and_mixed_four_way_transport(self):
        for feature in ("F2", "F3"):
            for index in range(4):
                for side, mode in (("native", "nonstream"), ("native", "stream"),
                                   ("mixed", "nonstream"), ("mixed", "stream")):
                    with self.subTest(feature=feature, case=index, side=side, mode=mode):
                        report = self._parity_report("canonical-synthetic", "xgrammar", feature)
                        self._assert_parity_rejected(
                            report, feature=feature,
                            path=("cases", index, "parity", side, mode), delete=True,
                        )

    def test_parity_original_ids_bytes_text_finish_stop_and_sse_mismatch_fail(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        prefix = ("cases", 1, "parity")
        changes = (
            ("native_prompt", prefix + ("native", "stream", "prompt_token_ids"), [999]),
            ("native_full_ids", prefix + ("native", "stream", "token_ids"), [101, 8, 999]),
            ("native_output_ids", prefix + ("native", "stream", "output_token_ids"), [101, 8]),
            ("native_exclusions", prefix + ("native", "stream", "excluded_terminal_token_ids"), [1000]),
            ("mixed_full_ids", prefix + ("mixed", "stream", "token_ids"), [101, 7, 1000]),
            ("mixed_output_ids", prefix + ("mixed", "stream", "output_token_ids"), [101]),
            ("mixed_exclusions", prefix + ("mixed", "stream", "excluded_terminal_token_ids"), [1000]),
            ("native_bytes", prefix + ("native", "stream", "native_output_bytes_hex"), "00"),
            ("mixed_bytes", prefix + ("mixed", "nonstream", "native_output_bytes_hex"), "00"),
            ("native_stock_text", prefix + ("native", "stream", "stock_text"), "different"),
            ("mixed_stock_text", prefix + ("mixed", "stream", "stock_text"), "different"),
            ("native_finish", prefix + ("native", "nonstream", "finish_reason"), "length"),
            ("mixed_finish", prefix + ("mixed", "stream", "finish_reason"), "length"),
            ("native_stop", prefix + ("native", "stream", "stop_reason"), None),
            ("mixed_stop", prefix + ("mixed", "nonstream", "stop_reason"), None),
            ("incomplete_sse", prefix + ("mixed", "stream", "transport_complete"), False),
            ("declared_check_false", prefix + ("checks", "stock_text_equal"), False),
            ("old_request_check_alias", prefix + ("checks", "request_options_equal"), True),
        )
        for name, path, value in changes:
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, path=path, value=value)
        candidate = copy.deepcopy(report)
        candidate["cases"][1]["parity"]["native"]["stream"]["token_ids"] = [101, 8, 999]
        candidate["cases"][1]["parity"]["native"]["stream"]["output_token_ids"] = [101, 8]
        self._assert_parity_rejected(candidate)
        candidate = copy.deepcopy(report)
        candidate["cases"][1]["parity"]["native"]["stream"]["http_text"] = "different raw display is diagnostic"
        candidate["cases"][1]["parity"]["mixed"]["stream"]["response_id"] = "different SSE response id"
        acceptance._validate_f2_execution_report(candidate, "xgrammar", "display and response IDs are not parity aliases")

    def test_parity_common_request_and_extension_mismatch_fail(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        prefix = ("cases", 1)
        changes = (
            ("seed", prefix + ("parity", "native", "stream", "request_options", "seed"), 20),
            ("budget", prefix + ("parity", "mixed", "nonstream", "request_options", "max_tokens"), 5),
            ("stream_flag", prefix + ("parity", "mixed", "stream", "request_options", "stream"), False),
            ("skip_special", prefix + ("parity", "native", "nonstream", "request_options", "skip_special_tokens"), True),
            ("unknown_mixed_extension", prefix + ("parity", "mixed", "stream", "extension_options", "unknown"), True),
            ("extension_details", prefix + ("request_extensions", "details", "native", "response_format", "type"), "json_schema"),
            ("native_allowed", prefix + ("request_extensions", "native_allowed"), []),
            ("mixed_allowed", prefix + ("request_extensions", "mixed_allowed"), []),
            ("extension_status", prefix + ("request_extensions", "status"), "FAILED"),
        )
        for name, path, value in changes:
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, path=path, value=value)
        candidate = copy.deepcopy(report)
        candidate["cases"][1]["request_extensions"]["mixed_allowed"].append("unknown")
        for mode in ("nonstream", "stream"):
            candidate["cases"][1]["parity"]["mixed"][mode]["extension_options"]["unknown"] = True
        candidate["cases"][1]["request_extensions"]["details"]["mixed"]["unknown"] = True
        self._assert_parity_rejected(candidate)
        stop = self._parity_report("canonical-synthetic", "xgrammar", "F4")
        self._assert_parity_rejected(
            stop, feature="F4",
            path=("cases", 0, "request_extensions", "details", "mixed", "include_stop_str_in_output"),
            value=True,
        )
        self._assert_parity_rejected(
            stop, feature="F4",
            path=("cases", 0, "request_extensions", "details", "mixed", "stop"), value=[],
        )

    def test_parity_grammar_constraint_and_mask_na_cannot_bypass_replay(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        constrained = ("cases", 1)
        unconstrained = ("cases", 0)
        for name, path, value in (
            ("constrained_false", constrained + ("grammar_constraint", "constrained"), False),
            ("unconstrained_kind", unconstrained + ("grammar_constraint", "kind"), "json_object"),
            ("unconstrained_handle", unconstrained + ("grammar_constraint", "mixed_handle"), "mgram_" + "0" * 64),
            ("constrained_mask_na", constrained + ("parity", "mask_replay"), {"status": "NOT_APPLICABLE", "reason": "NO_GRAMMAR_CONSTRAINT"}),
            ("unconstrained_mask_extra", unconstrained + ("parity", "mask_replay", "steps"), []),
            ("wrong_f2_kind", constrained + ("grammar_constraint", "kind"), "json_schema"),
        ):
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, path=path, value=value)
        self._assert_parity_rejected(report, path=constrained + ("parity", "native"), delete=True)
        self._assert_parity_rejected(report, path=constrained + ("parity", "mask_replay"), delete=True)

    def test_parity_complete_mask_digest_actual_consumption_and_final_state(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        prefix = ("cases", 1, "parity", "mask_replay")
        changes = (
            ("native_backend", prefix + ("native_backend",), "guidance"),
            ("mixed_backend", prefix + ("mixed_backend",), "guidance"),
            ("handle", prefix + ("mixed_handle",), "mgram_" + "3" * 64),
            ("file_sha", prefix + ("mixed_envelope_file_sha256",), "invalid"),
            ("output_ids", prefix + ("output_token_ids",), [101, 8]),
            ("canonical_digest", prefix + ("output_ids_sha256",), hashlib.sha256(b"[101, 7]").hexdigest()),
            ("selected_token", prefix + ("steps", 0, "selected_token"), 7),
            ("mask_diff", prefix + ("steps", 0, "mixed_mask_sha256"), "4" * 64),
            ("not_allowed", prefix + ("steps", 0, "native_selected_allowed"), False),
            ("not_consumed", prefix + ("steps", 0, "mixed_consumed"), False),
            ("final_mismatch", prefix + ("final_native_accepting",), True),
            ("final_flag", prefix + ("final_state_equal",), False),
            ("all_consumed", prefix + ("all_real_tokens_consumed",), False),
        )
        for name, path, value in changes:
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, path=path, value=value)
        candidate = copy.deepcopy(report)
        del candidate["cases"][1]["parity"]["mask_replay"]["steps"][-1]
        self._assert_parity_rejected(candidate)
        candidate = copy.deepcopy(report)
        mask = candidate["cases"][1]["parity"]["mask_replay"]
        mask["final_native_accepting"] = mask["final_mixed_accepting"] = True
        acceptance._validate_f2_execution_report(candidate, "xgrammar", "accepting final state parity is allowed")
        guidance = self._parity_report("canonical-synthetic", "guidance", "F2")
        acceptance._validate_f2_execution_report(guidance, "guidance", "Guidance handle file binding")
        self._assert_parity_rejected(
            guidance, backend="guidance", path=prefix + ("mixed_envelope_file_sha256",), value="5" * 64
        )

    def test_parity_f4_stop_reason_restoration_independent_inverse_and_strict_utf8(self):
        report = self._f4_carrier_report()
        acceptance._validate_parity_execution_report(
            report, "F4", "xgrammar", "carrier positive", trusted_map_path=self.stop_map_path
        )
        noop = self._parity_report("canonical-synthetic", "xgrammar", "F4")
        acceptance._validate_parity_execution_report(noop, "F4", "xgrammar", "integer stop no-op")
        for side in ("native", "mixed"):
            for mode in ("nonstream", "stream"):
                noop["cases"][0]["parity"][side][mode]["stop_reason"] = None
        for container in ("restoration_audit", "stream_restoration_audit"):
            noop["cases"][0][container]["stop_reason_restoration"]["transport_stop_reason"] = None
        acceptance._validate_parity_execution_report(noop, "F4", "xgrammar", "null stop no-op")
        audit_paths = {
            "nonstream": ("cases", 0, "restoration_audit", "stop_reason_restoration"),
            "stream": ("cases", 0, "stream_restoration_audit", "stop_reason_restoration"),
        }
        for mode, prefix in audit_paths.items():
            with self.subTest(negative="missing_audit", mode=mode):
                self._assert_parity_rejected(report, feature="F4", path=prefix[:-1], delete=True)
            for name, field, value in (
                ("schema", "schema", "wrong"),
                ("raw_type", "transport_stop_reason", 999),
                ("raw_hex", "carrier_bytes_hex", "00"),
                ("map_sha", "permutation_table_sha256", "0" * 64),
                ("native_hex", "native_bytes_hex", "00"),
                ("native_text", "native_text", "tampered"),
                ("disguised_noop", "applies", False),
            ):
                with self.subTest(negative=name, mode=mode):
                    self._assert_parity_rejected(report, feature="F4", path=prefix + (field,), value=value)
            with self.subTest(negative="raw_carrier_tamper", mode=mode):
                candidate = copy.deepcopy(report)
                target = candidate
                for part in prefix:
                    target = target[part]
                raw = target["transport_stop_reason"]
                target["transport_stop_reason"] = chr(0xE000 + ((ord(raw[0]) - 0xE000 + 1) % 256)) + raw[1:]
                self._assert_parity_rejected(candidate, feature="F4")
        self._assert_parity_rejected(
            report, feature="F4",
            path=("cases", 0, "restoration_audit", "stop_reason_restoration", "carrier_bytes_hex"),
            delete=True,
        )
        self._assert_parity_rejected(
            report, feature="F4", path=("cases", 0, "transport_stop_reason"), value="legacy"
        )
        wrong_table = bytes((value + 2) % 256 for value in range(256))
        wrong_map = self.root / "wrong-stop-permutation.json"
        self._write_json(wrong_map, {
            "format": "trusted-byte-permutation-v1",
            "profile_id": "00000000-0000-4000-8000-000000000001",
            "artifact_sha256": "0" * 64,
            "table_base64": base64.b64encode(wrong_table).decode("ascii"),
        })
        wrong = copy.deepcopy(report)
        for prefix in audit_paths.values():
            target = wrong
            for part in prefix:
                target = target[part]
            target["permutation_table_sha256"] = sha256_file(wrong_map)
        with self.assertRaises(acceptance.AcceptanceError):
            acceptance._validate_parity_execution_report(
                wrong, "F4", "xgrammar", "wrong map", trusted_map_path=wrong_map
            )
        invalid_utf8 = copy.deepcopy(report)
        native_invalid = b"\xff"
        carrier_invalid = native_invalid.translate(self.stop_table)
        raw_invalid = "".join(chr(0xE000 + value) for value in carrier_invalid)
        for side in ("native", "mixed"):
            for mode in ("nonstream", "stream"):
                invalid_utf8["cases"][0]["parity"][side][mode]["stop_reason"] = "replacement"
        for prefix in audit_paths.values():
            target = invalid_utf8
            for part in prefix:
                target = target[part]
            target.update({
                "transport_stop_reason": raw_invalid, "carrier_bytes_hex": carrier_invalid.hex(),
                "native_bytes_hex": native_invalid.hex(), "native_text": "replacement",
            })
        self._assert_parity_rejected(invalid_utf8, feature="F4")
        transport_tamper = copy.deepcopy(report)
        for side in ("native", "mixed"):
            for mode in ("nonstream", "stream"):
                transport_tamper["cases"][0]["parity"][side][mode]["stop_reason"] = "different restored value"
        self._assert_parity_rejected(transport_tamper, feature="F4")
        with self.assertRaises(acceptance.AcceptanceError):
            acceptance._load_stop_reason_inverse_permutation(self.stop_map_path, "0" * 64, "wrong inventory pin")

    def test_parity_f6_native_adapter_spaces_extension_is_paired_and_conditional(self):
        for backend in P5_BACKENDS:
            for prefix in (False, True):
                with self.subTest(backend=backend, prefix=prefix):
                    report = self._parity_report("canonical-synthetic", backend, "F6")
                    report["cases"] = [self._parity_case(
                        "main", backend, "F6", reasoning_prefix=prefix,
                        native_tiktoken_adapter_required=True,
                    )]
                    acceptance._validate_parity_execution_report(report, "F6", backend, "F6 adapter positive")
        report = self._parity_report("canonical-synthetic", "xgrammar", "F6")
        report["cases"] = [self._parity_case(
            "main", "xgrammar", "F6", native_tiktoken_adapter_required=True
        )]
        self._assert_parity_rejected(
            report, feature="F6",
            path=("cases", 0, "request_extensions", "details", "native_tiktoken_adapter_required"),
            delete=True,
        )
        candidate = copy.deepcopy(report)
        for side in ("native", "mixed"):
            for mode in ("nonstream", "stream"):
                candidate["cases"][0]["parity"][side][mode]["extension_options"]["spaces_between_special_tokens"] = True
            candidate["cases"][0]["request_extensions"]["details"][side]["spaces_between_special_tokens"] = True
        self._assert_parity_rejected(candidate, feature="F6")
        candidate = copy.deepcopy(report)
        del candidate["cases"][0]["parity"]["native"]["stream"]["extension_options"]["spaces_between_special_tokens"]
        self._assert_parity_rejected(candidate, feature="F6")
        forbidden = self._parity_report("canonical-synthetic", "xgrammar", "F6")
        for side in ("native", "mixed"):
            forbidden["cases"][0]["request_extensions"][f"{side}_allowed"].append("spaces_between_special_tokens")
            for mode in ("nonstream", "stream"):
                forbidden["cases"][0]["parity"][side][mode]["extension_options"]["spaces_between_special_tokens"] = False
            forbidden["cases"][0]["request_extensions"]["details"][side]["spaces_between_special_tokens"] = False
        self._assert_parity_rejected(forbidden, feature="F6")

    def test_parity_reasoning_prefix_body_governs_only_body_ids(self):
        for final_accepting in (False, True):
            report = self._parity_report("canonical-synthetic", "xgrammar", "F6")
            report["cases"] = [self._parity_case(
                "main", "xgrammar", "F6", reasoning_prefix=True,
                native_tiktoken_adapter_required=True, final_accepting=final_accepting,
            )]
            acceptance._validate_parity_execution_report(report, "F6", "xgrammar", "BODY positive")
            mask = report["cases"][0]["parity"]["mask_replay"]
            transport = report["cases"][0]["parity"]["native"]["nonstream"]
            self.assertEqual(transport["output_token_ids"], [9001, 101, 7])
            self.assertEqual(mask["governed_output_token_ids"], [101, 7])
            self.assertEqual(len(mask["steps"]), 3)
        report = self._parity_report("canonical-synthetic", "xgrammar", "F6")
        report["cases"] = [self._parity_case(
            "main", "xgrammar", "F6", reasoning_prefix=True,
            native_tiktoken_adapter_required=True,
        )]
        prefix = ("cases", 0, "parity", "mask_replay")
        for name, path, value in (
            ("wrong_scope", prefix + ("scope",), "FULL_OUTPUT"),
            ("governed_ids", prefix + ("governed_output_token_ids",), [101]),
            ("governed_digest", prefix + ("governed_output_ids_sha256",), "6" * 64),
            ("transport_ids_replaced_by_body", prefix + ("output_token_ids",), [101, 7]),
            ("transport_digest_replaced_by_body", prefix + ("output_ids_sha256",), digest_json([101, 7])),
            ("prefix_status", prefix + ("reasoning_prefix", "status"), "FAILED"),
            ("prefix_reason", prefix + ("reasoning_prefix", "reason"), "WRONG"),
            ("prefix_ids", prefix + ("reasoning_prefix", "token_ids"), [9002]),
            ("prefix_digest", prefix + ("reasoning_prefix", "token_ids_sha256"), "6" * 64),
            ("prefix_parity", prefix + ("reasoning_prefix", "native_mixed_equal"), False),
        ):
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, feature="F6", path=path, value=value)
        for field in ("scope", "governed_output_token_ids", "governed_output_ids_sha256", "reasoning_prefix"):
            with self.subTest(negative="legacy_only", field=field):
                self._assert_parity_rejected(report, feature="F6", path=prefix + (field,), delete=True)
        candidate = copy.deepcopy(report)
        candidate["cases"][0]["parity"]["mask_replay"]["steps"].append(
            copy.deepcopy(candidate["cases"][0]["parity"]["mask_replay"]["steps"][-1])
        )
        self._assert_parity_rejected(candidate, feature="F6")
        f2_case = self._parity_case(
            "json_schema", "xgrammar", "F6", reasoning_prefix=True,
            native_tiktoken_adapter_required=True,
        )
        with self.assertRaises(acceptance.AcceptanceError):
            acceptance._validate_parity_case(f2_case, "F2", "xgrammar", "BODY outside F6")

    def test_parity_f6_f8_real_stats_exact_parity_and_accepted_zero(self):
        for feature in ("F6", "F8"):
            with self.subTest(feature=feature, accepted_zero=True):
                report = self._parity_report("canonical-synthetic", "xgrammar", feature)
                acceptance._validate_parity_execution_report(report, feature, "xgrammar", "accepted zero")
            report = self._parity_report("canonical-synthetic", "xgrammar", feature)
            prefix = ("cases", 0, "parity", "speculative_stats")
            for name, path, value in (
                ("source", prefix + ("source",), "synthetic_probe"),
                ("synthetic", prefix + ("synthetic",), True),
                ("exact_flag", prefix + ("exact_equal",), False),
                ("zero_disallowed", prefix + ("accepted_zero_allowed",), False),
                ("negative", prefix + ("native", "drafts"), -1),
                ("native_accepted", prefix + ("native", "accepted_tokens"), 1),
                ("stats_na", prefix + ("status",), "NOT_APPLICABLE"),
            ):
                with self.subTest(feature=feature, negative=name):
                    self._assert_parity_rejected(report, feature=feature, path=path, value=value)
            candidate = copy.deepcopy(report)
            stats = candidate["cases"][0]["parity"]["speculative_stats"]["native"]
            stats["accepted_tokens"] = 1
            stats["rejected_tokens"] = 2
            self._assert_parity_rejected(candidate, feature=feature)
        f2 = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        self._assert_parity_rejected(
            f2, path=("cases", 0, "parity", "speculative_stats", "status"), value="PASS"
        )

    def test_parity_report_identity_and_feature_coverage_fail_closed(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        for name, path, value in (
            ("schema_v1", ("parity_schema",), "scheme3-native-mixed-parity-v1"),
            ("schema_v2", ("parity_schema",), "scheme3-native-mixed-parity-v2"),
            ("case_schema_v2", ("cases", 0, "parity", "schema"), "scheme3-native-mixed-parity-v2"),
            ("basis", ("acceptance_basis",), "semantic_validator"),
            ("semantic_gate", ("semantic_diagnostic_only",), False),
            ("compat_status", ("status",), "COMPATIBILITY_PASS"),
            ("feature", ("p5_feature",), "F3"),
            ("backend", ("grammar_backend",), "guidance"),
            ("effect", ("grammar_backend_effect",), "backend_independent_runtime_repetition"),
            ("mocked", ("model_runner_mocked",), True),
            ("quality", ("native_architecture_or_model_quality_claims",), True),
            ("cases", ("cases",), []),
        ):
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, path=path, value=value)
        for feature in P5_FEATURES:
            with self.subTest(feature=feature, missing_parity=True):
                minimal = self._parity_report("canonical-synthetic", "xgrammar", feature)
                del minimal["cases"][0]["parity"]
                self._assert_parity_rejected(minimal, feature=feature)
        f2 = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        f2["cases"].reverse()
        self._assert_parity_rejected(f2)
        f3 = self._parity_report("canonical-synthetic", "xgrammar", "F3")
        del f3["cases"][-1]
        self._assert_parity_rejected(f3, feature="F3")
        f8 = self._parity_report("canonical-synthetic", "xgrammar", "F8")
        self._assert_parity_rejected(f8, feature="F8", path=("real_mtp_head",), value=True)

    def test_parity_fixture_model_identity_actual_files_and_http_model_omission(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        identity = report["fixture_model_identity"]
        self.assertNotEqual(identity["native"]["model_path"], identity["mixed"]["model_path"])
        self.assertNotEqual(identity["native"]["served_model_name"], identity["mixed"]["served_model_name"])
        acceptance._validate_f2_execution_report(report, "xgrammar", "model identity positive")
        for name, path, value in (
            ("schema", ("fixture_model_identity", "schema"), "wrong"),
            ("native_config", ("fixture_model_identity", "native", "config_sha256"), "0" * 64),
            ("mixed_weights", ("fixture_model_identity", "mixed", "model_weights_sha256"), "0" * 64),
            ("common_config", ("fixture_model_identity", "common_fixture", "config_sha256"), "0" * 64),
            ("common_weights", ("fixture_model_identity", "common_fixture", "model_weights_sha256"), "0" * 64),
            ("empty_path", ("fixture_model_identity", "native", "model_path"), ""),
            ("empty_served", ("fixture_model_identity", "mixed", "served_model_name"), ""),
            ("native_http_model", ("fixture_model_identity", "http_model_field_present", "native"), True),
            ("mixed_http_model", ("fixture_model_identity", "http_model_field_present", "mixed"), True),
        ):
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, path=path, value=value)
        self._assert_parity_rejected(report, path=("fixture_model_identity",), delete=True)
        rogue = self.root / "rogue-fixture"
        rogue.mkdir()
        (rogue / "config.json").write_bytes(b'{"synthetic_fixture":true}\n')
        (rogue / "model.safetensors").write_bytes(b"different weights")
        self._assert_parity_rejected(
            report, path=("fixture_model_identity", "native", "model_path"), value=str(rogue)
        )
        changed_file = self._parity_report("canonical-synthetic", "xgrammar", "F3")
        config_path = Path(changed_file["fixture_model_identity"]["mixed"]["model_path"]) / "config.json"
        config_path.write_bytes(b'{"changed":true}\n')
        self._assert_parity_rejected(changed_file, feature="F3")
        hidden_common = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        self._assert_parity_rejected(
            hidden_common,
            path=("cases", 1, "parity", "native", "stream", "request_options", "model"),
            value="hidden-model",
        )
        hidden_extension = self._parity_report("canonical-synthetic", "xgrammar", "F2")
        case = hidden_extension["cases"][1]
        case["request_extensions"]["mixed_allowed"].append("model")
        case["request_extensions"]["details"]["mixed"]["model"] = "hidden-model"
        for mode in ("nonstream", "stream"):
            case["parity"]["mixed"][mode]["extension_options"]["model"] = "hidden-model"
        self._assert_parity_rejected(hidden_extension)
        async_report = self._parity_report("canonical-synthetic", "xgrammar", "F7")
        self._assert_parity_rejected(
            async_report, feature="F7", path=("operational", "abort", "payload"), delete=True
        )
        self._assert_parity_rejected(
            async_report, feature="F7", path=("operational", "abort", "payload", "model"), value="hidden-model"
        )
        self._assert_parity_rejected(
            async_report, feature="F7",
            path=("cases", 0, "parity", "native", "stream", "request_options", "seed"), delete=True,
        )

    def test_parity_f3_guidance_supported_ast_declaration_and_digest_binding(self):
        guidance = self._parity_report("canonical-synthetic", "guidance", "F3")
        xgrammar = self._parity_report("canonical-synthetic", "xgrammar", "F3")
        acceptance._validate_f3_execution_report(guidance, "guidance", "Guidance lowered auto")
        acceptance._validate_f3_execution_report(xgrammar, "xgrammar", "XGrammar raw auto")
        auto = guidance["cases"][1]["request_extensions"]["details"]
        self.assertNotEqual(auto["raw_ast"], auto["effective_ast"])
        self.assertEqual(auto["lowering"], "lower_qwen_structural_tag")
        self.assertTrue(auto["backend_specific_supported_ast"])
        self.assertFalse(auto["raw_qwen_auto_language_equivalence_claimed"])
        xauto = xgrammar["cases"][1]["request_extensions"]["details"]
        self.assertEqual(xauto["raw_ast"], xauto["effective_ast"])
        self.assertIsNone(xauto["lowering"])
        self.assertFalse(xauto["backend_specific_supported_ast"])
        prefix = ("cases", 1, "request_extensions", "details")
        for field in sorted(acceptance.F3_AST_DECLARATION_FIELDS):
            with self.subTest(negative="missing_declaration", field=field):
                self._assert_parity_rejected(
                    guidance, feature="F3", backend="guidance", path=prefix + (field,), delete=True
                )
        for name, path, value in (
            ("unsupported", prefix + ("backend_specific_supported_ast",), False),
            ("wrong_lowering", prefix + ("lowering",), "lower_extended_structural_tag"),
            ("raw_equivalent", prefix + ("raw_qwen_auto_language_equivalence_claimed",), True),
            ("raw_digest", prefix + ("raw_ast_sha256",), "0" * 64),
            ("effective_digest", prefix + ("effective_ast_sha256",), "0" * 64),
            ("native_http_digest", prefix + ("native_http_ast_sha256",), "0" * 64),
            ("factory_digest", prefix + ("mixed_factory_ast_sha256",), "0" * 64),
            ("replay_digest", prefix + ("mask_replay_ast_sha256",), "0" * 64),
            ("raw_object", prefix + ("raw_ast",), None),
        ):
            with self.subTest(negative=name):
                self._assert_parity_rejected(
                    guidance, feature="F3", backend="guidance", path=path, value=value
                )
        wrong_backend = copy.deepcopy(xgrammar)
        details = wrong_backend["cases"][1]["request_extensions"]["details"]
        details["raw_ast"] = {"type": "structural_tag", "format": {"name": "raw_qwen_auto"}}
        details["raw_ast_sha256"] = digest_json(details["raw_ast"])
        details["backend_specific_supported_ast"] = True
        details["lowering"] = "lower_qwen_structural_tag"
        details["raw_qwen_auto_language_equivalence_claimed"] = False
        self._assert_parity_rejected(wrong_backend, feature="F3", backend="xgrammar")
        actual_native_differs = copy.deepcopy(guidance)
        different_ast = {"type": "structural_tag", "format": {"name": "different_native"}}
        wire = json.dumps(different_ast, sort_keys=True, separators=(",", ":"))
        for mode in ("nonstream", "stream"):
            actual_native_differs["cases"][1]["parity"]["native"][mode]["extension_options"]["structured_outputs"]["structural_tag"] = wire
        actual_native_differs["cases"][1]["request_extensions"]["details"]["native"]["structured_outputs"]["structural_tag"] = wire
        self._assert_parity_rejected(actual_native_differs, feature="F3", backend="guidance")
        grammar_sha_cannot_substitute = copy.deepcopy(guidance)
        details = grammar_sha_cannot_substitute["cases"][1]["request_extensions"]["details"]
        details["mixed_factory_ast_sha256"] = "0" * 64
        grammar_sha_cannot_substitute["cases"][1]["parity"]["mask_replay"]["native_grammar_sha256"] = details["effective_ast_sha256"]
        self._assert_parity_rejected(grammar_sha_cannot_substitute, feature="F3", backend="guidance")
        none = copy.deepcopy(guidance)
        none["cases"][0]["request_extensions"]["details"]["raw_ast"] = {}
        self._assert_parity_rejected(none, feature="F3", backend="guidance")
        other_feature = self._parity_report("canonical-synthetic", "guidance", "F2")
        other_feature["cases"][1]["request_extensions"]["details"]["backend_specific_supported_ast"] = True
        self._assert_parity_rejected(other_feature, feature="F2", backend="guidance")
        extended = copy.deepcopy(guidance)
        details = extended["cases"][2]["request_extensions"]["details"]
        details["raw_ast"] = {"type": "structural_tag", "format": {"type": "json_schema", "style": "glm_xml"}}
        details["raw_ast_sha256"] = digest_json(details["raw_ast"])
        details["backend_specific_supported_ast"] = True
        details["lowering"] = "lower_extended_structural_tag"
        acceptance._validate_f3_execution_report(extended, "guidance", "truthful extended required lowering")
        extended_auto = copy.deepcopy(guidance)
        details = extended_auto["cases"][1]["request_extensions"]["details"]
        details["raw_ast"] = {"type": "structural_tag", "format": {"type": "triggered_tags", "content": {"type": "json_schema", "style": "glm_xml"}}}
        details["raw_ast_sha256"] = digest_json(details["raw_ast"])
        details["backend_specific_supported_ast"] = True
        details["lowering"] = "lower_extended_structural_tag"
        acceptance._validate_f3_execution_report(extended_auto, "guidance", "authorized extended Guidance auto")
        minimax_auto = copy.deepcopy(guidance)
        details = minimax_auto["cases"][1]["request_extensions"]["details"]
        details["raw_ast"] = {"type": "structural_tag", "format": {"type": "triggered_tags", "content": {"type": "json_schema", "style": "minimax_m3_xml"}}}
        details["raw_ast_sha256"] = digest_json(details["raw_ast"])
        details["backend_specific_supported_ast"] = True
        details["lowering"] = "lower_minimax_triggered_tags"
        acceptance._validate_f3_execution_report(minimax_auto, "guidance", "authorized MiniMax Guidance auto")
        wrong_minimax_case = copy.deepcopy(guidance)
        details = wrong_minimax_case["cases"][2]["request_extensions"]["details"]
        details["raw_ast"] = {"type": "structural_tag", "format": {"type": "json_schema", "style": "minimax_m3_xml"}}
        details["raw_ast_sha256"] = digest_json(details["raw_ast"])
        details["backend_specific_supported_ast"] = True
        details["lowering"] = "lower_minimax_triggered_tags"
        self._assert_parity_rejected(wrong_minimax_case, feature="F3", backend="guidance")

    def test_parity_f7_operational_abort_timeout_idle_and_recovery_remain_hard_gates(self):
        report = self._parity_report("canonical-synthetic", "xgrammar", "F7")
        acceptance._validate_parity_execution_report(report, "F7", "xgrammar", "operational positive")
        for name, path, value in (
            ("abort_token", ("operational", "abort", "first_token_observed"), False),
            ("abort_log", ("operational", "abort", "native_abort_log_lines"), []),
            ("client_timeout", ("operational", "timeout", "client"), False),
            ("native_timeout", ("operational", "timeout", "native"), True),
            ("after_abort", ("operational", "post_recovery", "after_abort"), False),
            ("after_timeout", ("operational", "post_recovery", "after_timeout"), False),
            ("recovery_status", ("operational", "post_recovery", "status"), "FAILED"),
            ("recovery_cases", ("operational", "post_recovery", "cases"), []),
            ("active", ("operational", "gauges", "after_abort", "active"), 1),
            ("active_bool", ("operational", "gauges", "after_abort", "active"), False),
            ("peaks_shape", ("operational", "peaks"), []),
            ("waiting", ("operational", "gauges", "final", "waiting"), 1),
            ("concurrency", ("operational", "peaks", "active"), 1),
            ("idle_assertion", ("assertions", "operational_idle_checks"), False),
        ):
            with self.subTest(negative=name):
                self._assert_parity_rejected(report, feature="F7", path=path, value=value)

    def test_parity_hash_rebound_invalid_report_is_rejected_by_full_aggregator(self):
        attempt = self._attempt(self.p5_output, ("qwen36", "xgrammar", "F6"))
        path = attempt / "work/report.json"
        report = json.loads(path.read_text())
        report["cases"][0]["parity"]["mixed"]["stream"]["stock_text"] = "mismatch"
        self._write_json(path, report)
        cell_path = attempt / "cell.json"
        cell = json.loads(cell_path.read_text())
        cell["files_sha256"]["work/report.json"] = sha256_file(path)
        self._write_json(cell_path, cell)
        self._assert_cell_error(("qwen36", "xgrammar", "F6"), "recomputed four-way parity")
        self.assertFalse((self.output / "summary.json").exists())

    def test_parity_scope_has_no_f2_f3_compatibility_or_semantic_gate(self):
        summary = self._run()
        scope = summary["scope"]["parity_acceptance_scope"]
        self.assertEqual(scope["acceptance_basis"], "native_mixed_parity")
        self.assertTrue(scope["semantic_diagnostic_only"])
        self.assertFalse(scope["semantic_validity_changes_acceptance_status"])
        self.assertFalse(scope["f2_f3_compatibility_or_out_of_scope_acceptance_categories"])
        self.assertTrue(scope["f7_operational_abort_timeout_idle_required"])
        self.assertFalse(scope["offline_semantic_unit_tests_are_random_cell_gates"])
        self.assertNotIn("f2_acceptance_scope", summary["scope"])
        self.assertNotIn("f3_acceptance_scope", summary["scope"])
        serialized = json.dumps(summary["scope"])
        self.assertNotIn("strict_original_semantics_required", serialized)
        self.assertNotIn("COMPATIBILITY_PASS", serialized)

    def test_existing_outputs_are_never_overwritten(self):
        self._run()
        before = {name: (self.output / name).read_bytes() for name in acceptance.OUTPUT_NAMES}
        with self.assertRaises(FileExistsError):
            self._run()
        after = {name: (self.output / name).read_bytes() for name in acceptance.OUTPUT_NAMES}
        self.assertEqual(before, after)
        self.assertEqual(set(self.output.iterdir()), {self.output / name for name in acceptance.OUTPUT_NAMES})


if __name__ == "__main__":
    unittest.main()