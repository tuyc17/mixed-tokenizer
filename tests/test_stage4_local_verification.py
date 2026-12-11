"""Focused tests for the Scheme-3 local campaign and aggregate contracts."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import verify_stage4_local as local


class Stage4LocalVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="scheme3-local-verifier-")
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)

    def test_child_python_preserves_the_active_virtual_environment(self):
        self.assertEqual(local.PYTHON, Path(sys.executable))

    def test_every_source_repository_has_an_explicit_status_scope(self):
        self.assertEqual(
            set(local.REPOSITORIES),
            {"mixed-tokenizer", "vllm", "llguidance", "xgrammar"},
        )
        for definition in local.REPOSITORIES.values():
            self.assertTrue(definition["status_paths"])
            self.assertTrue(definition["path"].is_dir())

    def test_ruff_scope_is_explicit_without_narrowing_compile_scope(self):
        self.assertTrue(local.ruff_scope_includes("mixed-tokenizer", "src/x.py"))
        self.assertTrue(
            local.ruff_scope_includes(
                "mixed-tokenizer", "scripts/verify_stage4_local.py"
            )
        )
        self.assertFalse(
            local.ruff_scope_includes(
                "mixed-tokenizer", "tests/test_tiny_constrained_generation.py"
            )
        )
        self.assertTrue(local.ruff_scope_includes("vllm", "tests/v1/example.py"))

    def test_source_filter_excludes_only_generated_python_cache(self):
        self.assertTrue(local.source_path_included("scripts/verify_stage4_local.py"))
        self.assertTrue(local.source_path_included("tests/data/fixture.json"))
        self.assertFalse(
            local.source_path_included(
                "scripts/__pycache__/sitecustomize.cpython-312.pyc"
            )
        )
        self.assertFalse(local.source_path_included("tests/.pytest_cache/data.json"))

    def test_junit_accounting_and_failure_rejection(self):
        path = self.output / "evidence.xml"
        path.write_text(
            '<testsuite tests="3" failures="0" errors="0" skipped="0">'
            '<testcase classname="tests.example.Scope" name="one" />'
            '<testcase classname="tests.example.Scope" name="two" />'
            "</testsuite>"
        )
        result = local.junit_evidence(
            path, expected_tests=3, required_classes=("tests.example.Scope",)
        )
        self.assertEqual(
            (result["tests"], result["testcases"], result["subtests"]), (3, 2, 1)
        )
        path.write_text(path.read_text().replace('failures="0"', 'failures="1"'))
        with self.assertRaisesRegex(local.EvidenceError, "not green"):
            local.junit_evidence(path)

    def test_campaign_requires_every_functional_step(self):
        state = {
            "format": "scheme3-local-campaign-v1",
            "status": "PASS",
            "campaign": str(self.output),
            "steps": [
                {
                    "name": name,
                    "log": str(self.output / "logs" / f"{name}.log"),
                }
                for name in local.EXPECTED_STEPS
            ],
            "source_unchanged": True,
            "shm_exactly_unchanged": True,
        }
        (self.output / "run-state.json").write_text("{}")
        local.campaign_state_valid(state, self.output)
        with self.assertRaisesRegex(local.EvidenceError, "different campaign"):
            local.campaign_state_valid(state, self.output / "other")
        state["shm_exactly_unchanged"] = False
        with self.assertRaisesRegex(local.EvidenceError, "name/size snapshot changed"):
            local.campaign_state_valid(state, self.output)
        state["shm_exactly_unchanged"] = True
        state["steps"].pop()
        with self.assertRaisesRegex(local.EvidenceError, "incomplete"):
            local.campaign_state_valid(state, self.output)

    def test_source_binding_rejects_current_worktree_drift(self):
        before = {"format": "test-manifest", "repositories": {}}
        before["sha256"] = local.canonical_hash(before)
        before_path = self.output / "before.json"
        after_path = self.output / "after.json"
        local.write_json(before_path, before)
        local.write_json(after_path, before)
        state = {
            "source_before": local.file_record(before_path),
            "source_after": local.file_record(after_path),
        }
        with patch.object(local, "source_manifest", return_value=before):
            local.validate_source_binding(state)
        with (
            patch.object(local, "source_manifest", return_value=before),
            self.assertRaisesRegex(local.EvidenceError, "foreign source-before"),
        ):
            local.validate_source_binding(state, self.output)
        with (
            patch.object(local, "source_manifest", return_value={"changed": True}),
            self.assertRaisesRegex(local.EvidenceError, "current source differs"),
        ):
            local.validate_source_binding(state)

    def _service_driver(self):
        return {
            "driver_sha256": local.sha256(local.ROOT / "scripts/run_stage4_service.py"),
            "implementation_sha256": {
                key: local.sha256(local.REPOSITORY / relative)
                for key, relative in local.IMPLEMENTATION_SOURCES.items()
            },
        }

    def _runtime_log(self, name):
        path = self.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("normal shutdown\n")
        return str(path)

    def test_service_expected_diagnostic_does_not_fake_engine_death(self):
        names = (
            "mgram",
            "lgram",
            "explicit-guidance",
            "explicit-xgrammar",
            "fault",
            "restart-0",
            "restart-1",
        )
        services = []
        for index, name in enumerate(names):
            services.append(
                {
                    "log": self._runtime_log(f"logs/{name}.log"),
                    "engine_core_dead": False,
                    # This can be left by an expected rejected request. It is not
                    # sufficient evidence that EngineCore actually died.
                    "engine_dead_error_diagnostic": index == 1,
                    "privacy_probe_hits": [],
                    "resource_tracker_leaked_objects": {
                        "semaphore": 0,
                        "shared_memory": 0,
                    },
                    "resource_cleanup_clean": True,
                }
            )
        builds = {}
        for index, (case, prefix, backend) in enumerate(
            (
                ("mgram_regex", "mgram_", "xgrammar"),
                ("lgram_number", "lgram_", "guidance"),
                ("lgram_structural", "lgram_", "guidance"),
            )
        ):
            handle = prefix + str(index) * 64
            prepared = self.output / "grammars" / f"{handle}.json"
            prepared.parent.mkdir(exist_ok=True)
            prepared.write_text("{}")
            builds[case] = {
                "backend": backend,
                "handle": handle,
                "path": str(prepared),
            }
        deployment = local.ROOT / "artifacts/t03/e2e/P6/service"
        report = {
            **self._service_driver(),
            "status": "PASS",
            "validation_scope": "all",
            "matrix_scope": "non-destructive-functional",
            "complete_non_destructive_matrix": True,
            "destructive_enginecore_included": False,
            "resource_cleanup_gate_open": False,
            "model_execution_mocked": False,
            "sampler_mocked": False,
            "model_quality_evidence": False,
            "production_rollout_approval": False,
            "deployment": str(deployment),
            "model_sha256": local.sha256(deployment / "model/model.safetensors"),
            "mixed_artifact_sha256": local.sha256(
                deployment / "tokenizer/mixed_tokenizer.json"
            ),
            "native_oracle_bridge_sha256": local.sha256(local.TINY_BRIDGE),
            "builds": builds,
            "services": services,
            "generations": [
                {"case": "mgram_regex"},
                {"case": "lgram_number"},
                {"case": "lgram_structural"},
            ],
            "request_failures": [
                {"case": "real_http_post_consume_false", "status": 500},
                {"case": "real_http_post_consume_exception", "status": 500},
            ],
            "fault_events": [
                {
                    "mode": "false",
                    "accepted": True,
                    "grammar_type": "NativeProcessGrammar",
                },
                {
                    "mode": "exception",
                    "accepted": True,
                    "grammar_type": "NativeProcessGrammar",
                },
            ],
            "negative_replays": [{"error_or_stopped": True, "accepting": False}],
            "lifecycle": [
                {
                    "parent_pid": 10,
                    "all_stopped_or_zombie": True,
                    "prepared_digest_unchanged": True,
                },
                {
                    "parent_pid": 20,
                    "all_stopped_or_zombie": True,
                    "prepared_digest_unchanged": True,
                },
            ],
        }
        path = self.output / "service.json"
        local.write_json(path, report)
        local.validate_service(path)
        report["services"][0]["engine_core_dead"] = True
        local.write_json(path, report)
        with self.assertRaisesRegex(local.EvidenceError, "EngineCore death"):
            local.validate_service(path)

    def test_enginecore_requires_empty_precise_lease_set(self):
        report = {
            **self._service_driver(),
            "status": "PASS_SUBSET",
            "resource_cleanup_gate_open": False,
            "services": [
                {
                    "log": self._runtime_log("logs/old.log"),
                    "resource_cleanup_clean": True,
                    "engine_core_dead": False,
                    "engine_dead_error_diagnostic": True,
                    "privacy_probe_hits": [],
                    "resource_tracker_leaked_objects": {
                        "semaphore": 0,
                        "shared_memory": 0,
                    },
                },
                {
                    "log": self._runtime_log("logs/new.log"),
                    "resource_cleanup_clean": True,
                    "engine_core_dead": False,
                    "engine_dead_error_diagnostic": False,
                    "privacy_probe_hits": [],
                    "resource_tracker_leaked_objects": {
                        "semaphore": 0,
                        "shared_memory": 0,
                    },
                },
            ],
            "enginecore_failure": {
                "owned_engine_core_only_sigkill": True,
                "old_tree_stopped_or_zombie": True,
                "leased_shm_cleanup_clean": True,
                "recovery_leased_shm_cleanup_clean": True,
                "recovery_generation_accepting": True,
                "leased_shm_after_reap": [],
                "parent_pid": 10,
                "recovery_parent_pid": 20,
                "old_service_failure": {"status": 500},
                "engine_dead_error_diagnostic": True,
            },
        }
        path = self.output / "enginecore.json"
        local.write_json(path, report)
        local.validate_enginecore(path)
        report["enginecore_failure"]["leased_shm_after_reap"] = ["vllm_stale"]
        local.write_json(path, report)
        with self.assertRaisesRegex(local.EvidenceError, "shared memory remains"):
            local.validate_enginecore(path)

    def test_signed_and_staged_manifest_records_follow_their_actual_schema(self):
        signed = {
            "release": {"path": "/signed/release"},
            "signing_results": "/signed/results.json",
        }
        staged = {"path": "/staged/release"}
        self.assertEqual(
            local.signed_manifest_record("signed_releases", signed),
            signed["release"],
        )
        self.assertIs(local.signed_manifest_record("staged_releases", staged), staged)

    def test_release_manifest_is_recomputed_from_disk(self):
        release = self.output / "release"
        release.mkdir()
        artifact = release / "grammar.json"
        artifact.write_text('{"prepared":true}')
        local.write_json(
            release / "manifest.json",
            {
                "selected": {},
                "files": [
                    {
                        "path": "grammar.json",
                        "bytes": artifact.stat().st_size,
                        "sha256": local.sha256(artifact),
                    }
                ],
            },
        )
        local.validate_release_manifest(release)
        artifact.write_text('{"prepared":false}')
        with self.assertRaisesRegex(local.EvidenceError, "content mismatch"):
            local.validate_release_manifest(release)

    def test_unsigned_manifest_selected_cannot_diverge_from_results(self):
        service = self.output / "service.json"
        service.write_text("{}")
        unsigned = self.output / "unsigned/results.json"
        release = unsigned.parent / "release"
        release.mkdir(parents=True)
        selected = {"mgram_regex": {"handle": "mgram_" + "a" * 64}}
        local.write_json(
            unsigned,
            {
                "status": "PASS",
                "driver_sha256": local.sha256(
                    local.ROOT / "scripts/verify_stage4_distribution.py"
                ),
                "functional_source": str(service),
                "functional_source_sha256": local.sha256(service),
                "release": str(release),
                "selected": selected,
            },
        )
        local.write_json(release / "manifest.json", {"selected": {}, "files": []})
        with self.assertRaisesRegex(local.EvidenceError, "selected mapping differs"):
            local.validate_unsigned(unsigned, service)

    def test_interrupted_step_terminates_its_owned_process_group(self):
        with (
            patch.object(local.subprocess, "Popen") as popen,
            patch.object(local, "terminate_process_group") as terminate,
        ):
            process = popen.return_value
            process.pid = 123456
            process.wait.side_effect = [KeyboardInterrupt(), 0]
            with self.assertRaises(KeyboardInterrupt):
                local.run_step(
                    "interrupted",
                    ["owned-command"],
                    cwd=local.ROOT,
                    environment=os.environ.copy(),
                    log=self.output / "interrupted.log",
                    timeout_seconds=30,
                )
            terminate.assert_called_once()
            self.assertEqual(terminate.call_args.args, (123456, {}))

    def test_new_session_grandchild_is_detected_and_cleaned(self):
        code = (
            "import subprocess,sys,time; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],"
            "start_new_session=True); "
            "print(p.pid,flush=True); time.sleep(0.25)"
        )
        log = self.output / "nested-session.log"
        record = local.run_step(
            "nested-session",
            [sys.executable, "-c", code],
            cwd=local.ROOT,
            environment=os.environ.copy(),
            log=log,
            timeout_seconds=30,
        )
        self.assertEqual(record["returncode"], 0)
        self.assertEqual(record["status"], "FAIL")
        self.assertTrue(record["orphan_cleanup_attempted"])
        self.assertEqual(record["live_processes_after"], [])
        grandchild_pid = int(log.read_text().splitlines()[0])
        if local.psutil.pid_exists(grandchild_pid):
            self.assertEqual(local.psutil.Process(grandchild_pid).status(), "zombie")

    def test_timeout_cleans_new_session_descendant(self):
        code = (
            "import subprocess,sys,time; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'],"
            "start_new_session=True); "
            "print(p.pid,flush=True); time.sleep(30)"
        )
        log = self.output / "nested-timeout.log"
        record = local.run_step(
            "nested-timeout",
            [sys.executable, "-c", code],
            cwd=local.ROOT,
            environment=os.environ.copy(),
            log=log,
            timeout_seconds=0.3,
        )
        self.assertTrue(record["timed_out"])
        self.assertEqual(record["status"], "FAIL")
        self.assertGreaterEqual(record["owned_processes_observed"], 1)
        self.assertEqual(record["live_processes_after"], [])
        grandchild_pid = int(log.read_text().splitlines()[0])
        if local.psutil.pid_exists(grandchild_pid):
            self.assertEqual(local.psutil.Process(grandchild_pid).status(), "zombie")

    def test_successful_step_has_no_live_process_group_members(self):
        log = self.output / "step.log"
        record = local.run_step(
            "smoke",
            [sys.executable, "-c", "print('ok')"],
            cwd=local.ROOT,
            environment=os.environ.copy(),
            log=log,
            timeout_seconds=30,
        )
        self.assertEqual(record["status"], "PASS")
        self.assertEqual(record["live_processes_after"], [])
        self.assertIn("ok", log.read_text())


if __name__ == "__main__":
    unittest.main(verbosity=2)
