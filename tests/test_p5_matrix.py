"""P5 text matrix contracts; no server, model execution, or download."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import run_features_e2e as features
import run_p5_text_matrix as matrix

from mixed_tokenizer.p5_inputs import (
    ProfileParserBindings,
    build_profile_parser_bindings,
    native_tokenizer,
    thinking_contract,
)
from mixed_tokenizer.p5_text import (
    P5_BACKENDS,
    P5_FEATURES,
    P5InputError,
    load_p5_text_manifest,
    sha256_file,
)

MANIFEST = ROOT / "verification/manifests/nine-model-p5-text-v1.json"
INVENTORY = ROOT / "verification/reports/nine-model-p5/inventory-v1.json"


class P5ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_p5_text_manifest(MANIFEST)
        cls.inventory = json.loads(INVENTORY.read_text())

    def test_exact_nine_profiles_and_parser_registrations(self):
        self.assertEqual(len(self.manifest.profiles), 9)
        self.assertEqual(
            {p.canonical_profile for p in self.manifest.profiles.values()},
            {
                entry["canonical_profile"]
                for entry in self.inventory["profiles"].values()
            },
        )
        expected = {
            "qwen38": ("qwen3", "mixed_qwen3"),
            "glm52": ("glm47_moe", "mixed_glm47"),
            "deepseek-v4-flash": ("deepseek_v4", "mixed_deepseek_v4"),
            "deepseek41": ("deepseek_v41", "mixed_deepseek_v41"),
            "kimi26": ("kimi_k2", "mixed_kimi_k2"),
            "kimi3": ("kimi_k3", "mixed_kimi_k3"),
            "minimax3": ("minimax_m3", "mixed_minimax_m3"),
        }
        for alias, names in expected.items():
            profile = self.manifest.by_alias(alias)
            self.assertEqual(
                (profile.native_reasoner, profile.mixed_reasoner), names
            )
            self.assertEqual(
                profile.modalities,
                tuple(
                    ["text"]
                    + self.inventory["profiles"][alias]["modalities"]["p5_normalized"]
                ),
            )
            self.assertEqual(
                profile.model_profile.revision,
                self.inventory["profiles"][alias]["material"]["pinned_revision"],
            )

    def test_material_revision_mismatch_fails_closed(self):
        changed = copy.deepcopy(self.inventory)
        changed["profiles"]["qwen38"]["material"]["pinned_revision"] = "0" * 40
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inventory.json"
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(P5InputError, "material identity/revision"):
                load_p5_text_manifest(
                    MANIFEST, inventory_path=path, verify_inventory=False
                )

    def test_inventory_hash_mismatch_fails_before_parser_policy_use(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inventory.json"
            path.write_text(json.dumps(self.inventory) + " ")
            with self.assertRaisesRegex(P5InputError, "inventory SHA-256"):
                load_p5_text_manifest(MANIFEST, inventory_path=path)

    def test_runtime_profile_binding_mismatch_fails_closed(self):
        profile = self.manifest.by_alias("qwen38")
        bundle = self.inventory["profiles"]["qwen38"]["trusted_bundle"]
        runtime = SimpleNamespace(
            profile_id="00000000-0000-4000-8000-000000000000",
            artifact_digest=bundle["bound_artifact_sha256"],
            permutation_commitment="unused",
        )

        def hashes(path):
            path = Path(path)
            if path == profile.material_manifest:
                return profile.inventory_entry["material"]["manifest_sha256"]
            if path == profile.runtime_artifact:
                return "f" * 64
            if path == profile.trusted_map:
                return bundle["byte_permutation_file_sha256"]
            raise AssertionError(path)

        with (
            patch("mixed_tokenizer.p5_text.sha256_file", side_effect=hashes),
            patch("mixed_tokenizer.runtime.MixedTokenizer.from_file", return_value=runtime) as loader,
        ):
            with self.assertRaisesRegex(P5InputError, "runtime profile_id mismatch"):
                profile.verify_files(verify_material=False)
            loader.assert_called_once_with(
                profile.runtime_artifact,
                expected_digest=bundle["bound_artifact_sha256"],
            )

    def test_real_envelope_file_sha_differs_from_digest_and_tamper_fails(self):
        from mixed_tokenizer.codec import digest_json
        from mixed_tokenizer.runtime import MixedTokenizer

        profile = self.manifest.by_alias("qwen38")
        bundle = profile.inventory_entry["trusted_bundle"]
        expected = bundle["bound_artifact_sha256"]
        envelope_file_sha = sha256_file(profile.runtime_artifact)
        runtime = MixedTokenizer.from_file(
            profile.runtime_artifact, expected_digest=expected
        )
        self.assertEqual(runtime.artifact_digest, expected)
        self.assertNotEqual(envelope_file_sha, runtime.artifact_digest)
        with self.assertRaisesRegex(ValueError, "expected digest"):
            MixedTokenizer.from_file(
                profile.runtime_artifact, expected_digest=envelope_file_sha
            )

        original = json.loads(profile.runtime_artifact.read_text())
        forged_profile_id = self.inventory["profiles"]["qwen36"]["trusted_bundle"][
            "profile_id"
        ]
        cases = {}
        payload_only = copy.deepcopy(original)
        payload_only["payload"]["profile_id"] = forged_profile_id
        cases["payload_only_checksum"] = (payload_only, "artifact checksum mismatch")
        digest_only = copy.deepcopy(original)
        digest_only["sha256"] = "0" * 64
        cases["digest_only_checksum"] = (digest_only, "artifact checksum mismatch")
        consistent_forgery = copy.deepcopy(payload_only)
        consistent_forgery["sha256"] = digest_json(consistent_forgery["payload"])
        cases["consistent_forgery_binding"] = (
            consistent_forgery,
            "expected digest",
        )
        with tempfile.TemporaryDirectory() as temporary:
            for name, (envelope, error) in cases.items():
                with self.subTest(case=name):
                    path = Path(temporary) / f"{name}.json"
                    path.write_text(json.dumps(envelope, sort_keys=True))
                    with self.assertRaisesRegex(ValueError, error):
                        MixedTokenizer.from_file(path, expected_digest=expected)

    def test_real_parser_bindings_and_terminal_ids_for_all_profiles(self):
        for alias, profile in self.manifest.profiles.items():
            with self.subTest(profile=alias):
                bound = build_profile_parser_bindings(profile)
                contract = thinking_contract(profile, bound)
                original = native_tokenizer(bound.reference, bound.chat_template)
                encoded = original.encode(
                    contract["think_end"], add_special_tokens=False
                )
                self.assertEqual(
                    list(encoded), list(contract["think_end_ids"]), contract
                )
                if alias == "kimi3":
                    self.assertIsNone(bound.parser_terminal_bindings)
                    self.assertIsNotNone(bound.legacy_parser_bindings)
                else:
                    self.assertIsNotNone(bound.parser_terminal_bindings)

    def test_kimi_tiktoken_frontend_exact_mixed_id_roundtrip(self):
        from mixed_tokenizer.build import load_trusted_mapping
        from mixed_tokenizer.frontend import TrustedFrontend, serialize_envelope
        from mixed_tokenizer.runtime import MixedTokenizer
        from mixed_tokenizer.transport import encode_envelope

        for alias in ("kimi26", "kimi3"):
            profile = self.manifest.by_alias(alias)
            with self.subTest(profile=alias):
                bound = build_profile_parser_bindings(profile)
                original = native_tokenizer(bound.reference, bound.chat_template)
                runtime = MixedTokenizer.from_file(profile.runtime_artifact)
                mapping = load_trusted_mapping(
                    profile.trusted_map,
                    profile_id=runtime.profile_id,
                    artifact_digest=runtime.artifact_digest,
                    permutation_commitment=runtime.permutation_commitment,
                )
                frontend = TrustedFrontend(
                    profile.source_dir,
                    mapping,
                    profile_id=runtime.profile_id,
                    artifact_digest=runtime.artifact_digest,
                    permutation_commitment=runtime.permutation_commitment,
                    model_profile=profile.model_profile,
                    mixed_runtime=runtime,
                )
                marker = bound.reference.tokenizer["added_tokens"][0]["content"]
                text = "P5 Café 😀 " + marker + " tail"
                request = frontend.prepare_text(text)
                actual = encode_envelope(serialize_envelope(request), runtime)
                expected = original.encode(text, add_special_tokens=False)
                self.assertEqual(actual, list(expected))

    def test_native_and_legacy_thinking_terminal_sequences(self):
        kimi = self.manifest.by_alias("kimi3")
        legacy = {
            "configs": {
                "kimi_k3": {"roles": {"think_close": [163610, 163626, 163612]}}
            }
        }
        bound = ProfileParserBindings(None, None, None, None, legacy, None)
        contract = thinking_contract(kimi, bound)
        self.assertEqual(contract["think_end_ids"], (163610, 163626, 163612))
        self.assertIn("response", contract["response_open"])
        closed_prompt = features.structured_cases(
            "thinking", "probe", thinking=contract
        )[1]["prompt"]
        self.assertIn(contract["think_start"], closed_prompt)
        self.assertIn(contract["think_end"], closed_prompt)
        self.assertTrue(closed_prompt.endswith(contract["response_open"]))

        from mixed_tokenizer.trusted_thinking import native_thinking_response_spec

        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "weather", "schema": {"type": "object"}},
        }
        for state, begin in (("open", contract["response_open"]), ("closed", "")):
            spec = native_thinking_response_spec(
                response_format,
                prompt_state=state,
                enable_in_reasoning=False,
                thinking_end=contract["think_end"],
                response_open=contract["response_open"],
                response_close=contract["response_close"],
            )
            self.assertEqual(spec.kind, "structural_tag")
            self.assertEqual(spec.source["format"]["begin"], begin)
            self.assertEqual(spec.source["format"]["end"], contract["response_close"])

        minimax = self.manifest.by_alias("minimax3")
        legacy = {
            "configs": {"minimax_m3": {"roles": {"think_end": [200060]}}}
        }
        bound = ProfileParserBindings(None, None, None, None, legacy, None)
        self.assertEqual(thinking_contract(minimax, bound)["think_end_ids"], (200060,))


class P5BackendTests(unittest.TestCase):
    def test_factory_propagates_profile_and_backend(self):
        for backend in P5_BACKENDS:
            for canonical in (
                "qwen38-27b-current",
                "glm53",
                "deepseek-v41-flash",
                "kimi-k3",
                "minimax-m3",
            ):
                args = SimpleNamespace(
                    profile=canonical, p5_manifest=MANIFEST, grammar_backend=backend
                )
                with patch.object(features, "TrustedGrammarFactory") as factory:
                    features._grammar_factory(args, source_dir=Path("source"))
                kwargs = factory.call_args.kwargs
                self.assertEqual(kwargs["backend"], backend)
                self.assertEqual(kwargs["model_profile"].name, canonical)

    def test_profile_driven_s3b_reasoner_commands(self):
        manifest = load_p5_text_manifest(MANIFEST)
        for profile in manifest.profiles.values():
            for backend in P5_BACKENDS:
                native = features._s3b_reasoner_command(
                    ["server"],
                    reasoning_parser=features._s3b_native_reasoner_cli(
                        profile.native_reasoner
                    ),
                    grammar_backend=backend,
                    enable_in_reasoning=False,
                )
                mixed = features._s3b_reasoner_command(
                    ["server"],
                    reasoning_parser=profile.mixed_reasoner,
                    grammar_backend=backend,
                    enable_in_reasoning=True,
                )
                expected_native = features._s3b_native_reasoner_cli(
                    profile.native_reasoner
                )
                self.assertEqual(native[2], expected_native)
                if profile.alias in {"glm52", "glm53"}:
                    self.assertEqual(profile.native_reasoner, "glm47_moe")
                    self.assertEqual(native[2], "glm47")
                else:
                    self.assertEqual(native[2], profile.native_reasoner)
                self.assertEqual(mixed[2], profile.mixed_reasoner)
                self.assertIn('"backend": "' + backend + '"', " ".join(mixed))

    def test_glm_native_cli_alias_uses_the_same_adapter(self):
        from vllm.reasoning import ReasoningParserManager
        from vllm.reasoning.glm47_moe_reasoning_parser import (
            Glm47MoeParserReasoningAdapter,
        )

        for alias in ("glm45", "glm47"):
            self.assertIs(
                ReasoningParserManager.get_reasoning_parser(alias),
                Glm47MoeParserReasoningAdapter,
            )
        with self.assertRaises(KeyError):
            ReasoningParserManager.get_reasoning_parser("glm47_moe")
        for alias in ("glm52", "glm53"):
            profile = load_p5_text_manifest(MANIFEST).by_alias(alias)
            self.assertEqual(profile.native_reasoner, "glm47_moe")
            self.assertEqual(
                features._s3b_native_reasoner_cli(profile.native_reasoner), "glm47"
            )
        for unchanged in ("qwen3", "deepseek_v4", "mixed_glm47", "unknown-native-reasoner"):
            self.assertEqual(features._s3b_native_reasoner_cli(unchanged), unchanged)

    def test_f1_f4_are_runtime_repetitions_not_two_algorithm_proofs(self):
        manifest = load_p5_text_manifest(MANIFEST)
        for feature in ("F1", "F4"):
            self.assertEqual(
                manifest.features[feature]["grammar_backend_effect"],
                "backend_independent_runtime_repetition",
            )


class P5MatrixTests(unittest.TestCase):
    def setUp(self):
        self.manifest = load_p5_text_manifest(MANIFEST)
        self.keys = matrix.matrix_keys(self.manifest)

    def test_dry_run_is_exact_144_and_has_no_side_effects(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "must-not-exist"
            args = SimpleNamespace(
                manifest=MANIFEST,
                output=output,
                input_root=Path(temporary) / "inputs",
                python=Path(sys.executable),
                profile=None,
                backend=None,
                feature=None,
                dry_run=True,
                cell_timeout_seconds=1,
            )
            with (
                patch.object(matrix.subprocess, "Popen") as popen,
                patch.object(matrix, "prepare_profile_inputs") as prepare,
            ):
                result = matrix.run_matrix(args)
            self.assertEqual(result["status"], "DRY_RUN")
            self.assertEqual(result["selected_cells"], 144)
            self.assertEqual(len(result["commands"]), 144)
            self.assertFalse(output.exists())
            popen.assert_not_called()
            prepare.assert_not_called()
            self.assertEqual(
                {tuple(command["key"]) for command in result["commands"]},
                set(self.keys),
            )

    def test_dry_run_preserves_symlinked_venv_interpreter_without_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            interpreter = Path(temporary) / "venv/bin/python"
            interpreter.parent.mkdir(parents=True)
            interpreter.symlink_to(Path(sys.executable))
            output = Path(temporary) / "must-not-exist"
            input_root = Path(temporary) / "inputs-must-not-exist"
            args = SimpleNamespace(
                manifest=MANIFEST,
                output=output,
                input_root=input_root,
                python=interpreter,
                profile=["qwen38"],
                backend=["xgrammar"],
                feature=["F1"],
                dry_run=True,
                cell_timeout_seconds=1,
            )
            with (
                patch.object(matrix.subprocess, "Popen") as popen,
                patch.object(matrix, "prepare_profile_inputs") as prepare,
            ):
                result = matrix.run_matrix(args)
            self.assertEqual(result["status"], "DRY_RUN")
            self.assertEqual(result["selected_cells"], 1)
            planned = result["commands"][0]["argv"][0]
            self.assertEqual(planned, str(interpreter.absolute()))
            self.assertNotEqual(planned, str(interpreter.resolve(strict=True)))
            self.assertFalse(output.exists())
            self.assertFalse(input_root.exists())
            popen.assert_not_called()
            prepare.assert_not_called()

    def test_interpreter_validation_rejects_missing_nonfile_and_nonexecutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing-python"
            directory = Path(temporary) / "directory-python"
            directory.mkdir()
            nonexecutable = Path(temporary) / "nonexecutable-python"
            nonexecutable.write_text("not an executable\n")
            nonexecutable.chmod(0o600)
            cases = (
                (missing, "not accessible"),
                (directory, "not a regular file"),
                (nonexecutable, "not executable"),
            )
            for interpreter, error in cases:
                with self.subTest(error=error):
                    with self.assertRaisesRegex(ValueError, error):
                        matrix._validated_interpreter(interpreter)

    def test_execute_attempt_preserves_real_venv_symlink(self):
        python = ROOT / ".venv-t03/bin/python"
        self.assertTrue(python.is_symlink())
        self.assertEqual(matrix._validated_interpreter(python), python)
        profile = self.manifest.by_alias("qwen38")
        key = ("qwen38", "xgrammar", "F1")
        report = {
            "status": "PASS",
            "profile": profile.canonical_profile,
            "p5_feature": "F1",
            "grammar_backend": "xgrammar",
        }
        script = (
            "import httpx, json, pathlib, sys; "
            "work = pathlib.Path(sys.argv[1]); work.mkdir(parents=True); "
            "(work / 'observed.json').write_text(json.dumps("
            "{'executable': sys.executable, 'prefix': sys.prefix})); "
            "(work / 'report.json').write_text(sys.argv[2])"
        )
        with tempfile.TemporaryDirectory() as temporary:
            attempt = Path(temporary) / "attempts/0001"
            attempt.mkdir(parents=True)
            argv = [
                str(python),
                "-c",
                script,
                str(attempt / "work"),
                json.dumps(report),
            ]
            result = matrix._execute_attempt(
                self.manifest,
                profile,
                key,
                argv,
                attempt,
                hashes={},
                timeout_seconds=30,
            )
            self.assertEqual(
                result["status"], "PASS", (attempt / "driver.log").read_text()
            )
            command = json.loads((attempt / "command.json").read_text())
            cell = json.loads((attempt / "cell.json").read_text())
            for document in (result, command, cell):
                self.assertEqual(document["argv"][0], str(python))
            observed = json.loads((attempt / "work/observed.json").read_text())
            self.assertEqual(observed["executable"], str(python))
            self.assertEqual(observed["prefix"], str(ROOT / ".venv-t03"))
            self.assertNotEqual(observed["executable"], str(python.resolve(strict=True)))

    def test_aggregation_fail_closed_for_missing_failed_and_extra_cells(self):
        one = {self.keys[0]: {"status": "PASS"}}
        summary = matrix.aggregate_matrix(one, self.keys)
        self.assertEqual(summary["status"], "INCOMPLETE")
        self.assertEqual(len(summary["missing_cells"]), 143)
        subset = matrix.aggregate_matrix(one, [self.keys[0]])
        self.assertEqual(subset["status"], "INCOMPLETE")
        self.assertTrue(subset["selected_pass"])
        full = {key: {"status": "PASS"} for key in self.keys}
        self.assertEqual(matrix.aggregate_matrix(full, self.keys)["status"], "PASS")
        full[self.keys[5]]["status"] = "FAILED"
        self.assertEqual(matrix.aggregate_matrix(full, self.keys)["status"], "FAILED")
        with self.assertRaisesRegex(ValueError, "unselected"):
            matrix.aggregate_matrix({("extra", "xgrammar", "F1"): {"status": "PASS"}}, self.keys)

    def test_cell_checksum_and_pass_identity_are_strict(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            attempt = output / "cells/qwen38/xgrammar/F1/attempts/0001"
            (attempt / "work").mkdir(parents=True)
            argv = ["python", "driver"]
            command = {"argv": argv}
            (attempt / "command.json").write_text(json.dumps(command))
            (attempt / "driver.log").write_text("real log\n")
            (attempt / "work/report.json").write_text(json.dumps({"status": "PASS"}))
            cell = {
                "schema": matrix.CELL_SCHEMA,
                "profile_alias": "qwen38",
                "canonical_profile": "qwen38-27b-current",
                "backend": "xgrammar",
                "feature": "F1",
                "attempt": 1,
                "status": "PASS",
                "argv": argv,
                "files_sha256": {},
            }
            (attempt / "cell.json").write_text(json.dumps(cell))
            with self.assertRaisesRegex(ValueError, "PASS cell lacks matching"):
                matrix.collect_latest_results(output)
            report = {
                "status": "PASS",
                "profile": "qwen38-27b-current",
                "p5_feature": "F1",
                "grammar_backend": "xgrammar",
            }
            (attempt / "work/report.json").write_text(json.dumps(report))
            self.assertEqual(len(matrix.collect_latest_results(output)), 1)
            cell["files_sha256"] = {"driver.log": "0" * 64}
            (attempt / "cell.json").write_text(json.dumps(cell))
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                matrix.collect_latest_results(output)

    def test_immutable_command_writer_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "command.json"
            matrix._json_write_new(path, {"value": 1})
            with self.assertRaises(FileExistsError):
                matrix._json_write_new(path, {"value": 2})
            self.assertEqual(json.loads(path.read_text()), {"value": 1})


if __name__ == "__main__":
    unittest.main()
