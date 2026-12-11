from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import run_p4_deepseek_f9 as harness
from mixed_tokenizer.codec import canonical_json


def flow(output_ids=None):
    ids = [93, 4, 1] if output_ids is None else list(output_ids)
    return {
        "output_ids": ids,
        "restored_text": '{"city":"Paris"}',
        "prompt_token_ids": [10, 129264, 129264, 129264, 129264, 11],
        "original_token_ids_returned": True,
    }


def mode_result():
    result = {
        "status": "PASS",
        "image_forward_count": 5,
        "repeat_event_log_byte_offset_before_request": 100,
        "repeat_cache_events": [{"kind": "mm_processor_cache", "hit": True}],
        "repeat_processor_vit_aligner_recompute_events": [],
        "bad_media": {
            "status": 400,
            "event_log_byte_offset_before_request": 200,
            "processing_events_after_rejection": [],
        },
    }
    for key in harness.FLOW_KEYS:
        result[key] = flow()
    return result


def synthetic_execution():
    native, mixed = mode_result(), mode_result()
    flows, full_ids = {}, {}
    for key in harness.FLOW_KEYS:
        flows[key] = {"output_ids_equal": True, "restored_text_equal": True}
        full_ids[key] = {
            "output_ids": native[key]["output_ids"],
            "restored_text_sha256": hashlib.sha256(
                native[key]["restored_text"].encode()
            ).hexdigest(),
            "native_prompt_token_ids": native[key]["prompt_token_ids"],
            "mixed_prompt_token_ids": mixed[key]["prompt_token_ids"],
            "native_original_token_ids_returned": True,
            "mixed_original_token_ids_returned": True,
        }
    cache, bad = {}, {}
    for name, value in (("native", native), ("mixed", mixed)):
        cache[name] = {
            "event_log_byte_offset_before_request": 100,
            "cache_events": value["repeat_cache_events"],
            "processor_vit_aligner_recompute_events": [],
            "fresh_cache_hit": True,
        }
        bad[name] = copy.deepcopy(value["bad_media"])
    return {
        "native": native,
        "mixed": mixed,
        "native_mixed_plain_stream_guided_repeat_original_ids_and_text_equal": True,
        "plain_stream_guided_repeat": flows,
        "full_id_binding": full_ids,
        "media_binding": {
            "native_token_ids": [10, 129264, 11],
            "mixed_envelope_token_ids": [10, 129264, 11],
            "exact_original_id_match": True,
        },
        "cache_binding": cache,
        "http400_binding": bad,
        "direct_binding": {
            "path": "/existing/parity.json",
            "sha256": "1" * 64,
            "evidence": {
                "status": "PASS",
                "real_native_and_permuted_native_models": True,
                "generic_qwen_substitute": False,
            },
        },
        "build_binding": {
            "path": "/existing/build.json", "sha256": "2" * 64,
            "evidence": {"status": "PASS"},
        },
        "grammar_handle": "synthetic-only",
    }


class DeepSeekF9HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.output = self.root / "outputs"
        self.lock = self.root / "http.lock"
        self.evidence = harness.read_evidence_binding()

    def tearDown(self):
        self.temporary.cleanup()

    def freeze_document(self):
        return {
            "schema": harness.FREEZE_SCHEMA,
            "id": "deepseek-f9-unit-test-freeze",
            "sources_sha256": {
                name: harness.sha256(harness.source_path(name))
                for name in sorted(harness.REQUIRED_FROZEN_SOURCES)
            },
        }

    def write_freeze(self, document, name="freeze.json"):
        path = self.root / name
        raw = canonical_json(document)
        path.write_bytes(raw)
        return path, hashlib.sha256(raw).hexdigest()

    def valid_freeze(self):
        return self.write_freeze(self.freeze_document())

    def cli(self, freeze_path, freeze_sha, attempt=1001, backend="xgrammar", output=None):
        return [
            "--backend", backend,
            "--attempt", str(attempt),
            "--freeze-id", "deepseek-f9-unit-test-freeze",
            "--freeze-path", str(freeze_path),
            "--freeze-sha256", freeze_sha,
            "--output-root", str(output or self.output),
            "--lock-path", str(self.lock),
        ]

    def invoke(self, argv):
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = harness.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_missing_freeze_refused_before_execution(self):
        with mock.patch.object(harness, "execute_cell") as execute:
            code, stdout, _ = self.invoke(self.cli(self.root / "missing.json", "0" * 64))
        self.assertEqual(code, 2)
        self.assertIn("REFUSED", stdout)
        execute.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_missing_required_source_refused_before_execution(self):
        document = self.freeze_document()
        document["sources_sha256"].pop("scripts/run_p4_deepseek_f9.py")
        path, digest = self.write_freeze(document)
        with mock.patch.object(harness, "execute_cell") as execute:
            code, stdout, _ = self.invoke(self.cli(path, digest))
        self.assertEqual(code, 2)
        self.assertIn("missing required F9 sources", stdout)
        execute.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_stale_pre_source_drift_refused_before_execution(self):
        document = self.freeze_document()
        document["sources_sha256"]["scripts/run_p4_deepseek_http.py"] = "0" * 64
        path, digest = self.write_freeze(document)
        with mock.patch.object(harness, "execute_cell") as execute:
            code, stdout, _ = self.invoke(self.cli(path, digest))
        self.assertEqual(code, 2)
        self.assertIn("frozen source drift", stdout)
        execute.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_post_source_drift_publishes_failed_never_pass(self):
        path, digest = self.valid_freeze()
        reference = harness.read_freeze_reference(
            "deepseek-f9-unit-test-freeze", path, digest
        )
        pre = harness.verify_current_sources(reference)
        with (
            mock.patch.object(harness, "execute_cell", return_value=synthetic_execution()),
            mock.patch.object(
                harness, "verify_current_sources",
                side_effect=[pre, harness.FreezeError("post source drift")],
            ),
        ):
            code, _, _ = self.invoke(self.cli(path, digest))
        self.assertEqual(code, 1)
        report = json.loads((self.output / "xgrammar/attempt-1001/report.json").read_text())
        self.assertEqual(report["status"], "FAILED")
        self.assertEqual(report["source_freeze_validation"]["post"], "FAILED")
        self.assertIn("post source drift", report["error"])
        self.assertNotEqual(report["status"], "PASS")

    def test_post_evidence_drift_retains_original_binding_and_fails(self):
        path, digest = self.valid_freeze()
        with (
            mock.patch.object(harness, "execute_cell", return_value=synthetic_execution()),
            mock.patch.object(
                harness, "verify_evidence_binding",
                side_effect=harness.EvidenceBindingError("evidence changed during execution"),
            ),
        ):
            code, _, _ = self.invoke(self.cli(path, digest))
        self.assertEqual(code, 1)
        report = json.loads((self.output / "xgrammar/attempt-1001/report.json").read_text())
        self.assertEqual(report["status"], "FAILED")
        self.assertEqual(report["evidence"], harness.EVIDENCE_REPOSITORY_PATH)
        self.assertEqual(report["evidence_sha256"], self.evidence.evidence_sha256)
        self.assertEqual(report["scope"], self.evidence.scope)
        self.assertIn("evidence changed during execution", report["error"])

    def test_no_overwrite_attempt_preserves_report_and_skips_execution(self):
        path, digest = self.valid_freeze()
        with mock.patch.object(
            harness, "execute_cell", return_value=synthetic_execution()
        ) as execute:
            first, _, _ = self.invoke(self.cli(path, digest))
            report_path = self.output / "xgrammar/attempt-1001/report.json"
            original = report_path.read_bytes()
            second, stdout, _ = self.invoke(self.cli(path, digest))
        self.assertEqual(first, 0)
        self.assertEqual(second, 2)
        self.assertIn("already exists", stdout)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(report_path.read_bytes(), original)

    def test_schema_run_dir_and_evidence_rebinding_negative(self):
        path, digest = self.valid_freeze()
        with mock.patch.object(harness, "execute_cell", return_value=synthetic_execution()):
            code, _, _ = self.invoke(self.cli(path, digest, backend="guidance"))
        self.assertEqual(code, 0)
        report_path = self.output / "guidance/attempt-1001/report.json"
        report = json.loads(report_path.read_text())
        self.assertEqual(report["schema"], "scheme3-nine-model-p4-f9-execution-cell-v1")
        self.assertEqual(report["profile"], "deepseek41")
        self.assertEqual(report["feature"], "F9")
        self.assertEqual(report["run_dir"], str(report_path.parent.resolve()))
        self.assertNotEqual(report_path.resolve(), harness.EVIDENCE_PATH.resolve())
        self.assertEqual(set(report["source_freeze"]), {"id", "path", "sha256"})
        self.assertEqual(report["evidence"], harness.EVIDENCE_REPOSITORY_PATH)
        self.assertEqual(report["evidence_sha256"], self.evidence.evidence_sha256)
        self.assertEqual(report["scope"], self.evidence.scope)
        for field, value in (
            ("evidence", "verification/reports/nine-model-p4/other.json"),
            ("evidence_sha256", "0" * 64),
            ("scope", self.evidence.scope + " [rebound]"),
        ):
            changed = copy.deepcopy(report)
            changed[field] = value
            with self.subTest(rebind=field), self.assertRaises(ValueError):
                harness.validate_execution_report(changed, report_path, self.evidence)
        harness.validate_execution_report(report, report_path, self.evidence)

    def test_environment_freeze_and_large_output_root(self):
        path, digest = self.valid_freeze()
        large_output = self.root / "mnt-d/Constrained-Decoding/scheme3-outputs/p4-final"
        environment = {
            "P4_DEEPSEEK_F9_FREEZE_ID": "deepseek-f9-unit-test-freeze",
            "P4_DEEPSEEK_F9_FREEZE_PATH": str(path),
            "P4_DEEPSEEK_F9_FREEZE_SHA256": digest,
            "P4_DEEPSEEK_F9_OUTPUT_ROOT": str(large_output),
        }
        argv = [
            "--backend", "xgrammar", "--attempt", "1002", "--lock-path", str(self.lock)
        ]
        with (
            mock.patch.dict(os.environ, environment, clear=False),
            mock.patch.object(harness, "execute_cell", return_value=synthetic_execution()),
        ):
            code, _, _ = self.invoke(argv)
        self.assertEqual(code, 0)
        self.assertTrue((large_output / "xgrammar/attempt-1002/report.json").is_file())
        self.assertEqual(
            harness.resolve_output_root(
                "/mnt/d/Constrained-Decoding/scheme3-outputs/p4-final"
            ),
            Path("/mnt/d/Constrained-Decoding/scheme3-outputs/p4-final"),
        )

    def test_real_aggregator_contract_and_summary_rebinding_negative(self):
        import aggregate_nine_model_acceptance as aggregator

        path, digest = self.valid_freeze()
        with mock.patch.object(harness, "execute_cell", return_value=synthetic_execution()):
            code, _, _ = self.invoke(self.cli(path, digest, attempt=1003))
        self.assertEqual(code, 0)
        report_path = self.output / "xgrammar/attempt-1003/report.json"
        report = json.loads(report_path.read_text())
        summary_cell = {
            "status": "PASS",
            "profile": "deepseek41",
            "backend": "xgrammar",
            "feature": "F9",
            "attempt": 1003,
            "evidence": report["evidence"],
            "evidence_sha256": report["evidence_sha256"],
            "scope": report["scope"],
            "cell_report": str(report_path),
            "cell_report_sha256": harness.sha256(report_path),
        }
        model_evidence = {
            "path": str(harness.EVIDENCE_PATH),
            "sha256": self.evidence.evidence_sha256,
        }
        report_record = {
            "path": str(report_path), "sha256": harness.sha256(report_path)
        }
        freeze = {
            "id": "deepseek-f9-unit-test-freeze",
            "path": str(path),
            "sha256": digest,
            "identity": aggregator._path_identity(path),
        }
        manifest = aggregator.load_p5_text_manifest(aggregator.DEFAULT_MANIFEST)
        aggregator._validate_execution_cell_report(
            manifest, summary_cell, report_record, model_evidence, freeze,
            ("deepseek41", "xgrammar", "F9"),
        )
        rebound = dict(summary_cell)
        rebound["scope"] = report["scope"] + " [summary-only rebound]"
        with self.assertRaises(aggregator.AcceptanceError):
            aggregator._validate_execution_cell_report(
                manifest, rebound, report_record, model_evidence, freeze,
                ("deepseek41", "xgrammar", "F9"),
            )

    def test_llguidance_rust_binary_and_cargo_positive(self):
        workspace = self.root / "positive/mixed-tokenizer"
        workspace.mkdir(parents=True)
        payloads = {
            "../llguidance/parser/src/scheme3.rs": b"pub fn scheme3() {}\n",
            "../llguidance/parser/src/scheme3/wire.rs": b"pub struct Wire;\n",
            "../llguidance/Cargo.lock": b"version = 4\n",
            "../llguidance/rust-toolchain.toml": b"[toolchain]\nchannel = 'stable'\n",
            "../llguidance/parser/Cargo.toml": b"[package]\nname = 'scheme3-test'\n",
            "../llguidance/target/wheels/_lib.abi3.so": b"\x7fELF\x00\xff\x80binary",
        }
        for name, payload in payloads.items():
            path = workspace / Path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            resolved = harness.source_path(name, workspace)
            self.assertEqual(resolved, path.resolve())
            self.assertEqual(resolved.read_bytes(), payload)
            self.assertEqual(
                harness.sha256(resolved), hashlib.sha256(payload).hexdigest()
            )
        required = {
            "../llguidance/parser/src/scheme3.rs",
            "../llguidance/parser/src/scheme3/wire.rs",
            "../llguidance/Cargo.lock",
            "../llguidance/rust-toolchain.toml",
        }
        self.assertTrue(required <= harness.REQUIRED_FROZEN_SOURCES)

    def test_llguidance_traversal_and_noncanonical_paths_negative(self):
        workspace = self.root / "traversal/mixed-tokenizer"
        for name in (
            "../llguidance/../outside",
            "../llguidance/parser/../../../outside",
            "../llguidance/parser//scheme3.rs",
            "../llguidance/parser/./scheme3.rs",
            "../llguidance",
            "../other/Cargo.lock",
            "/llguidance/Cargo.lock",
        ):
            with self.subTest(name=name), self.assertRaises(harness.FreezeError):
                harness.source_path(name, workspace)

    def test_symlink_escape_negative_for_every_reviewed_root(self):
        workspace = self.root / "symlink/mixed-tokenizer"
        outside = self.root / "outside"
        outside.mkdir()
        (outside / "secret.bin").write_bytes(b"not-a-reviewed-source")
        cases = (
            ("../llguidance/escape/secret.bin", workspace / "../llguidance/escape"),
            ("../vllm/escape/secret.bin", workspace / "../vllm/escape"),
            ("scripts/escape/secret.bin", workspace / "scripts/escape"),
        )
        for name, link in cases:
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(outside, target_is_directory=True)
            with self.subTest(name=name), self.assertRaises(harness.FreezeError):
                harness.source_path(name, workspace)

    def test_atomic_publisher_never_overwrites_existing_bytes(self):
        path = self.root / "report.json"
        path.write_bytes(b"historical-report")
        with self.assertRaises(FileExistsError):
            harness.publish_no_overwrite(path, b"replacement")
        self.assertEqual(path.read_bytes(), b"historical-report")


if __name__ == "__main__":
    unittest.main(verbosity=2)
