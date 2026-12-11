"""Scoped v5 integration of the signed MiniMax required/named tools path."""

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

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(WORKSPACE / "vllm")]

import run_p5_text_matrix as matrix
from mixed_tokenizer.p5_text import (
    P5InputError,
    load_p5_text_manifest,
    sha256_file,
)
from mixed_tokenizer.vllm_minimax_m3_tools import MixedMinimaxM3ToolAdapter
from vllm.parser.engine.registered_adapters import MinimaxM3ParserToolAdapter
from vllm.tool_parsers.minimax_m3_tool_parser import MinimaxM3ToolParser

MANIFEST = ROOT / "verification/manifests/nine-model-p5-text-v1.json"
INVENTORY = ROOT / "verification/reports/nine-model-p5/inventory-v1.json"
TOOLS_NAME = "minimax-tools-v1"
TOOLS_REPORT = ROOT / "verification/reports/nine-model-p5/minimax-tools-v1.json"
KIMI_NAME = "kimi-native-tiktoken-v1"
KIMI_REPORT = ROOT / "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json"
KIMI_SOURCES = (
    "../vllm/vllm/tokenizers/kimi_tiktoken.py",
    "../vllm/vllm/tokenizers/registry.py",
)


class MiniMaxToolsIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_p5_text_manifest(MANIFEST)
        cls.document = json.loads(MANIFEST.read_text(encoding="utf-8"))
        cls.adapter = cls.manifest.by_alias("minimax3").native_tools_adapter

    def _load_document(self, document, *, root=ROOT):
        with tempfile.TemporaryDirectory(prefix="p5-minimax-manifest-") as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return load_p5_text_manifest(path, repository_root=root)

    def _load_isolated(
        self,
        document,
        *,
        missing_report=False,
        report_mutation=None,
        tamper=None,
    ):
        with tempfile.TemporaryDirectory(prefix="p5-minimax-evidence-") as temporary:
            root = Path(temporary) / "repo"
            inventory = root / "verification/reports/nine-model-p5/inventory-v1.json"
            inventory.parent.mkdir(parents=True)
            shutil.copyfile(INVENTORY, inventory)
            kimi_report = root / "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json"
            shutil.copyfile(KIMI_REPORT, kimi_report)
            for name in KIMI_SOURCES:
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            tools_report = root / "verification/reports/nine-model-p5/minimax-tools-v1.json"
            declaration = document["native_tools_adapters"][TOOLS_NAME]
            if not missing_report:
                if report_mutation is None:
                    shutil.copyfile(TOOLS_REPORT, tools_report)
                else:
                    forged = json.loads(TOOLS_REPORT.read_text(encoding="utf-8"))
                    report_mutation(forged)
                    raw = (json.dumps(forged, indent=2) + "\n").encode()
                    tools_report.write_bytes(raw)
                    declaration["report"]["sha256"] = hashlib.sha256(raw).hexdigest()
            for name in self.adapter.source_sha256:
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, destination)
            if tamper is not None:
                path = root / tamper
                path.write_bytes(path.read_bytes() + b"\n# forged\n")
            return self._load_document(document, root=root)

    def test_01_external_capability_is_minimax_only_and_internal_flags_stay_false(self):
        profile = self.manifest.by_alias("minimax3")
        self.assertEqual(profile.structural_tag_model, "minimax_m3")
        self.assertIs(profile.parser.get("supports_required_and_named_tools"), True)
        self.assertIs(profile.native_tools_adapter, self.adapter)
        self.assertEqual(self.adapter.name, TOOLS_NAME)
        self.assertEqual(self.adapter.report_sha256, sha256_file(TOOLS_REPORT))
        self.assertEqual(self.adapter.structural_tag_model, "minimax_m3")
        self.assertIs(self.adapter.supports_required_and_named_tools, True)
        current = MANIFEST.read_text(encoding="utf-8")
        start = current.index('  "native_tools_adapters":')
        end = current.index('  "evidence_scope":', start)
        base = current[:start] + current[end:]
        base = base.replace(
            '"structural_tag_model": "minimax_m3", "supports_required_and_named_tools": true',
            '"structural_tag_model": null, "supports_required_and_named_tools": false',
        )
        self.assertEqual(
            hashlib.sha256(base.encode()).hexdigest(),
            self.document["native_tools_adapters"][TOOLS_NAME][
                "reviewed_manifest_sha256"
            ],
            "v5 must differ from v4 only by the declaration and two parser values",
        )
        for alias, other in self.manifest.profiles.items():
            if alias != "minimax3":
                self.assertIsNone(other.native_tools_adapter)
                self.assertNotEqual(other.structural_tag_model, "minimax_m3")
        # These false flags select the native XML parser, not the JSON branch.
        # They are intentionally distinct from the external P5 capability.
        for parser_class in (
            MinimaxM3ParserToolAdapter,
            MinimaxM3ToolParser,
            MixedMinimaxM3ToolAdapter,
        ):
            with self.subTest(parser_class=parser_class.__name__):
                self.assertIs(parser_class.supports_required_and_named, False)
                self.assertEqual(parser_class.structural_tag_model, "minimax_m3")

    def test_02_missing_forged_and_tampered_signed_evidence_fails_closed(self):
        builder = "../vllm/vllm/v1/structured_output/minimax_m3_structural_tag.py"
        registry = "../vllm/vllm/tool_parsers/structural_tag_registry.py"

        def fail_status(report):
            report["scoped_status"] = "fail"

        def flip_internal_flag(report):
            report["implementation"]["internal_parser_flags"][
                "vllm/vllm/parser/engine/registered_adapters.py:54"
            ] = True

        for case, expected in (
            ("missing", "MiniMax tools report unavailable"),
            ("status", "MiniMax tools report schema/status mismatch"),
            ("internal", "MiniMax tools internal parser flags must remain false"),
            ("builder", "MiniMax tools source .* SHA-256 mismatch"),
            ("registry", "MiniMax tools source .* SHA-256 mismatch"),
        ):
            with self.subTest(case=case), self.assertRaisesRegex(P5InputError, expected):
                self._load_isolated(
                    copy.deepcopy(self.document),
                    missing_report=case == "missing",
                    report_mutation=(
                        fail_status
                        if case == "status"
                        else flip_internal_flag
                        if case == "internal"
                        else None
                    ),
                    tamper=builder if case == "builder" else registry if case == "registry" else None,
                )

    def test_03_external_policy_and_scope_changes_fail_closed(self):
        cases = []
        disabled = copy.deepcopy(self.document)
        disabled["profiles"]["minimax3"]["parser"][
            "supports_required_and_named_tools"
        ] = False
        cases.append((disabled, "MiniMax external capability mismatch"))
        no_model = copy.deepcopy(self.document)
        no_model["profiles"]["minimax3"]["parser"]["structural_tag_model"] = None
        cases.append((no_model, "MiniMax external capability mismatch"))
        overbroad = copy.deepcopy(self.document)
        overbroad["profiles"]["qwen38"]["parser"]["structural_tag_model"] = "minimax_m3"
        cases.append((overbroad, "MiniMax tool capability is scoped to minimax3"))
        missing = copy.deepcopy(self.document)
        del missing["native_tools_adapters"]
        cases.append((missing, "must declare exactly the reviewed MiniMax tools adapter"))
        incomplete = copy.deepcopy(self.document)
        del incomplete["native_tools_adapters"][TOOLS_NAME]["sources"][
            "tests/test_p5_minimax_tools.py"
        ]
        cases.append((incomplete, "MiniMax tools source set mismatch"))
        for document, expected in cases:
            with self.subTest(error=expected), self.assertRaisesRegex(P5InputError, expected):
                self._load_document(document)

    def test_04_matrix_provenance_pins_both_signed_adapter_families(self):
        hashes = matrix.source_hashes()
        expected = {
            "verification/reports/nine-model-p5/minimax-tools-v1.json": sha256_file(
                TOOLS_REPORT
            ),
            "verification/reports/nine-model-p5/kimi-native-tiktoken-v1.json": sha256_file(
                KIMI_REPORT
            ),
            **self.adapter.source_sha256,
        }
        kimi = self.manifest.by_alias("kimi26").native_tiktoken_adapter
        expected["../vllm/vllm/tokenizers/kimi_tiktoken.py"] = kimi.source_sha256
        expected["../vllm/vllm/tokenizers/registry.py"] = kimi.registry_sha256
        for name, digest in expected.items():
            with self.subTest(source=name):
                self.assertIn(name, matrix.SOURCE_FILES)
                self.assertEqual(hashes[name], digest)
        self.assertEqual(len(matrix.SOURCE_FILES), len(set(matrix.SOURCE_FILES)))
        limits = json.dumps(
            json.loads(TOOLS_REPORT.read_text(encoding="utf-8"))["residual_limits"]
        )
        self.assertIn("rejects raw-string pattern and length constraints", limits)
        self.assertIn("LLGuidance M3 serializer rejects pattern", limits)


if __name__ == "__main__":
    unittest.main()
