"""Scoped P5 integration of the signed native Kimi TikToken adapter."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["NO_PROXY"] = "*"

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
VLLM_ROOT = WORKSPACE / "vllm"
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(VLLM_ROOT)]

import run_features_e2e as driver
from mixed_tokenizer.p5_inputs import prepare_profile_inputs
from mixed_tokenizer.p5_text import (
    P5InputError,
    load_p5_text_manifest,
    sha256_file,
)

MANIFEST = ROOT / "verification/manifests/nine-model-p5-text-v1.json"
INVENTORY = ROOT / "verification/reports/nine-model-p5/inventory-v1.json"
ADAPTER_REPORT = ROOT / "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json"
ADAPTER_SOURCE = VLLM_ROOT / "vllm/tokenizers/kimi_tiktoken.py"
ADAPTER_REGISTRY = VLLM_ROOT / "vllm/tokenizers/registry.py"
ADAPTER_NAME = "kimi-native-tiktoken-v1"
CHAT_MESSAGES = [
    {"role": "system", "content": "Answer exactly. 系统 😀"},
    {"role": "user", "content": "Literal markers [EOS] <|im_end|> <think> stay data."},
    {
        "role": "assistant",
        "content": "先前回答",
        "reasoning_content": "简短思考 😀",
    },
    {"role": "user", "content": 'Return {"value": 1} without markdown.'},
]


class KimiAdapterIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_p5_text_manifest(MANIFEST)
        cls.document = json.loads(MANIFEST.read_text(encoding="utf-8"))

    def _load_document(self, document, *, root=ROOT):
        with tempfile.TemporaryDirectory(prefix="p5-kimi-manifest-") as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return load_p5_text_manifest(path, repository_root=root)

    def test_01_only_valid_kimi_bindings_unlock_f4_f6_and_minimax_is_unchanged(self):
        bound = {
            alias
            for alias, profile in self.manifest.profiles.items()
            if profile.native_tiktoken_adapter is not None
        }
        self.assertEqual(bound, {"kimi26", "kimi3"})
        for alias in ("kimi26", "kimi3"):
            profile = self.manifest.by_alias(alias)
            adapter = profile.native_tiktoken_adapter
            self.assertEqual(adapter.name, ADAPTER_NAME)
            self.assertEqual(adapter.report_sha256, sha256_file(ADAPTER_REPORT))
            self.assertEqual(adapter.source_sha256, sha256_file(ADAPTER_SOURCE))
            self.assertEqual(adapter.registry_sha256, sha256_file(ADAPTER_REGISTRY))
            self.assertEqual(adapter.tokenizer_mode, "auto")
            self.assertTrue(adapter.trust_remote_code)
            self.assertIs(driver._require_native_tiktoken_adapter(profile, "F4"), adapter)
            self.assertIs(driver._require_native_tiktoken_adapter(profile, "F6"), adapter)
            self.assertIn("config.json", adapter.native_files)
            self.assertIn("generation_config.json", adapter.native_files)
            self.assertIn("tokenizer_config.json", adapter.native_files)
            self.assertIn("tiktoken.model", adapter.native_files)
        self.assertIn(
            "tool_declaration_ts.py",
            self.manifest.by_alias("kimi26").native_tiktoken_adapter.native_files,
        )
        self.assertIn(
            "encoding_k3.py",
            self.manifest.by_alias("kimi3").native_tiktoken_adapter.native_files,
        )
        minimax = self.manifest.by_alias("minimax3")
        # MiniMax's separately signed tools capability is covered by v5 tests.
        self.assertIsNone(minimax.native_tiktoken_adapter)
        unbound = SimpleNamespace(
            canonical_profile="unbound-tiktoken",
            model_profile=SimpleNamespace(tokenizer_kind="tiktoken"),
            native_tiktoken_adapter=None,
        )
        for feature in ("F4", "F6"):
            with self.subTest(feature=feature), self.assertRaisesRegex(
                ValueError, "no valid reviewed stock-vLLM native TikToken adapter"
            ):
                driver._require_native_tiktoken_adapter(unbound, feature)

    def test_02_missing_forged_and_mismatched_adapter_evidence_fails_closed(self):
        for case, expected_error in (
            ("missing", "Kimi adapter report unavailable"),
            ("forged", "scope/capability mismatch"),
            ("source", "Kimi adapter source SHA-256 mismatch"),
            ("registry", "Kimi adapter registry SHA-256 mismatch"),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory(
                prefix=f"p5-kimi-{case}-"
            ) as temporary:
                root = Path(temporary) / "repo"
                report_path = (
                    root / "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json"
                )
                report_path.parent.mkdir(parents=True)
                inventory_path = root / "verification/reports/nine-model-p5/inventory-v1.json"
                shutil.copyfile(INVENTORY, inventory_path)
                tokenizer_root = root.parent / "vllm/vllm/tokenizers"
                tokenizer_root.mkdir(parents=True)
                source_path = tokenizer_root / "kimi_tiktoken.py"
                registry_path = tokenizer_root / "registry.py"
                shutil.copyfile(ADAPTER_SOURCE, source_path)
                shutil.copyfile(ADAPTER_REGISTRY, registry_path)
                document = copy.deepcopy(self.document)
                declaration = document["native_tiktoken_adapters"][ADAPTER_NAME]
                if case != "missing":
                    if case == "forged":
                        forged = json.loads(ADAPTER_REPORT.read_text(encoding="utf-8"))
                        forged["scope"]["mixed_byte_substitution"] = True
                        raw = (json.dumps(forged, indent=2) + "\n").encode()
                        report_path.write_bytes(raw)
                        declaration["report"]["sha256"] = hashlib.sha256(raw).hexdigest()
                    else:
                        shutil.copyfile(ADAPTER_REPORT, report_path)
                if case == "source":
                    source_path.write_bytes(source_path.read_bytes() + b"\n# forged\n")
                if case == "registry":
                    registry_path.write_bytes(registry_path.read_bytes() + b"\n# forged\n")
                with self.assertRaisesRegex(P5InputError, expected_error):
                    self._load_document(document, root=root)

    def test_03_unbound_overbroad_and_incomplete_profile_policy_fails_closed(self):
        cases = []
        unbound = copy.deepcopy(self.document)
        del unbound["profiles"]["kimi26"]["native_tiktoken_adapter"]
        cases.append((unbound, "lacks a valid reviewed native adapter binding"))
        overbroad = copy.deepcopy(self.document)
        overbroad["profiles"]["qwen38"]["native_tiktoken_adapter"] = ADAPTER_NAME
        cases.append((overbroad, "non-TikToken profile cannot bind"))
        incomplete = copy.deepcopy(self.document)
        del incomplete["native_tiktoken_adapters"][ADAPTER_NAME]["profiles"][
            "kimi3"
        ]["native_files"]["encoding_k3.py"]
        cases.append((incomplete, "native file set mismatch"))
        for document, expected_error in cases:
            with self.subTest(error=expected_error), self.assertRaisesRegex(
                P5InputError, expected_error
            ):
                self._load_document(document)

    def test_04_native_commands_use_bound_snapshot_and_reject_bad_copies(self):
        for alias in ("kimi26", "kimi3"):
            profile = self.manifest.by_alias(alias)
            adapter = profile.native_tiktoken_adapter
            with self.subTest(alias=alias), tempfile.TemporaryDirectory(
                prefix=f"p5-{alias}-command-"
            ) as temporary:
                model = Path(temporary) / "native-model"
                tokenizer = model / "tokenizer"
                tokenizer.mkdir(parents=True)
                for name in adapter.native_files:
                    shutil.copyfile(profile.source_dir / name, tokenizer / name)
                command = driver.native_service_command(model, 18127, profile)
                self.assertEqual(command[command.index("--model") + 1], str(model))
                self.assertEqual(
                    command[command.index("--tokenizer") + 1], str(tokenizer)
                )
                self.assertEqual(
                    command[command.index("--tokenizer-mode") + 1], "auto"
                )
                self.assertIn("--trust-remote-code", command)
                dependency = (
                    "tool_declaration_ts.py" if alias == "kimi26" else "encoding_k3.py"
                )
                path = tokenizer / dependency
                original = path.read_bytes()
                path.write_bytes(original + b"\n# forged\n")
                with self.assertRaisesRegex(ValueError, "wrong SHA-256"):
                    driver.native_service_command(model, 18127, profile)
                path.write_bytes(original)
                path.unlink()
                with self.assertRaisesRegex(ValueError, "missing or has the wrong SHA-256"):
                    driver.native_service_command(model, 18127, profile)
        for alias in ("qwen38", "minimax3"):
            profile = self.manifest.by_alias(alias)
            command = driver.native_service_command(Path("unused-native-model"), 18127, profile)
            self.assertNotIn("--trust-remote-code", command)
            self.assertNotIn("--tokenizer-mode", command)
            self.assertNotIn("--tokenizer", command)

    def test_05_fresh_preparation_matches_real_stock_chat_ids_and_old_reuse_fails(self):
        from transformers import AutoTokenizer
        from vllm.tokenizers.kimi_tiktoken import KimiTikTokenTokenizer
        from vllm.tokenizers.registry import get_tokenizer

        old = ROOT / "artifacts/p5-text-inputs-v1/kimi26"
        old_preparation = old / "preparation.json"
        before = sha256_file(old_preparation)
        with self.assertRaisesRegex(P5InputError, "refusing to overwrite or reuse"):
            prepare_profile_inputs(self.manifest.by_alias("kimi26"), old)
        self.assertEqual(sha256_file(old_preparation), before)

        with tempfile.TemporaryDirectory(prefix="p5-kimi-prepared-") as temporary:
            for alias in ("kimi26", "kimi3"):
                with self.subTest(alias=alias):
                    profile = self.manifest.by_alias(alias)
                    prepared = prepare_profile_inputs(profile, Path(temporary) / alias)
                    self.assertEqual(
                        prepared["native_tiktoken_adapter"]["name"], ADAPTER_NAME
                    )
                    native_model = Path(temporary) / alias / "native-model"
                    tokenizer_path = native_model / "tokenizer"
                    for name, expected in profile.native_tiktoken_adapter.native_files.items():
                        self.assertEqual(sha256_file(tokenizer_path / name), expected)
                    command = driver.native_service_command(native_model, 18127, profile)
                    self.assertEqual(
                        command[command.index("--tokenizer") + 1], str(tokenizer_path)
                    )
                    native = get_tokenizer(
                        tokenizer_path,
                        tokenizer_mode="auto",
                        trust_remote_code=True,
                        local_files_only=True,
                    )
                    self.assertIsInstance(native, KimiTikTokenTokenizer)
                    reference = AutoTokenizer.from_pretrained(
                        profile.source_dir,
                        trust_remote_code=True,
                        local_files_only=True,
                    )
                    kwargs = {
                        "add_generation_prompt": True,
                        "thinking": True,
                        "preserve_thinking": True,
                    }
                    if alias == "kimi3":
                        kwargs.pop("preserve_thinking")
                        kwargs["thinking_effort"] = "high"
                    expected_prompt = reference.apply_chat_template(
                        CHAT_MESSAGES, tokenize=False, **kwargs
                    )
                    actual_prompt = native.apply_chat_template(
                        CHAT_MESSAGES, tokenize=False, **kwargs
                    )
                    self.assertEqual(actual_prompt, expected_prompt)
                    expected_ids = reference.apply_chat_template(
                        CHAT_MESSAGES, tokenize=True, **kwargs
                    )
                    actual_ids = native.apply_chat_template(
                        CHAT_MESSAGES, tokenize=True, **kwargs
                    )
                    self.assertEqual(actual_ids, expected_ids)


if __name__ == "__main__":
    unittest.main()
