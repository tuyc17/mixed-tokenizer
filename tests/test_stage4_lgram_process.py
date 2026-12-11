"""Stage-4 real spawned-process validation for deployed lgram artifacts."""

from __future__ import annotations

import hashlib
import multiprocessing
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mixed_tokenizer.grammar_build import build_grammar
from mixed_tokenizer.lgram_runtime import MixedLLGuidanceCompiler
from mixed_tokenizer.vllm_tokenizer import MixedVllmTokenizer

ROOT = Path(__file__).resolve().parents[1]
VOCAB_SIZE = 248320


def _compiler(payload):
    tokenizer_root = Path(payload["deployment"]) / "tokenizer"
    mixed_frontend_digest = hashlib.sha256(
        (tokenizer_root / "tokenizer.json").read_bytes()
    ).hexdigest()
    assert mixed_frontend_digest != payload["native_tokenizer_sha256"]
    assert not (tokenizer_root / "byte_permutation.json").exists()
    return MixedLLGuidanceCompiler(MixedVllmTokenizer(tokenizer_root), VOCAB_SIZE)


def _verify_handle(handle):
    path = Path(os.environ["MIXED_GRAMMAR_DIRECTORY"]) / (handle + ".json")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == handle.removeprefix("lgram_")
    return len(raw)


def _single_process(payload, rendezvous=None):
    compiler = _compiler(payload)
    size = _verify_handle(payload["handles"][0])
    matcher = compiler.create_matcher(payload["handles"][0])
    token = payload["token"]
    assert matcher.consume_tokens([token])
    assert matcher.is_accepting()
    if rendezvous is not None:
        rendezvous.wait(timeout=60)
    return {
        "pid": os.getpid(),
        "prepared_bytes": size,
        "accepting": matcher.is_accepting(),
    }


def _single_process_entry(payload, rendezvous, output):
    try:
        output.put(_single_process(payload, rendezvous))
    except Exception as exc:  # noqa: BLE001 - report worker type without internals
        output.put({"pid": os.getpid(), "error_type": type(exc).__name__})
        rendezvous.abort()


def _eviction_process(payload):
    compiler = _compiler(payload)
    matchers = []
    prepared_bytes = []
    for handle in payload["handles"]:
        prepared_bytes.append(_verify_handle(handle))
        matchers.append(compiler.create_matcher(handle))
    assert len({id(matcher) for matcher in matchers}) == len(matchers)
    assert len(compiler._registry._snapshots) == 8
    assert payload["handles"][0].removeprefix("lgram_") not in (
        compiler._registry._snapshots
    )
    token = payload["token"]
    # Nine live matchers exceed the eight-entry prepared-byte LRU. Creation of
    # later matchers must not invalidate any earlier request-local matcher.
    for index, matcher in enumerate(matchers, start=1):
        assert matcher.consume_tokens([token] * index)
        assert matcher.is_accepting(), index
    return {
        "pid": os.getpid(),
        "prepared_bytes": prepared_bytes,
        "live_matchers": len(matchers),
    }


def _isolation_process(payload):
    compiler = _compiler(payload)
    first = compiler.create_matcher(payload["handles"][0])
    second = compiler.create_matcher(payload["handles"][1])
    token = payload["token"]
    assert first.consume_tokens([token])
    assert second.consume_tokens([token])
    assert first.is_accepting()
    assert not second.is_accepting()
    assert second.consume_tokens([token])
    assert second.is_accepting()
    assert first.is_accepting()
    return {"pid": os.getpid(), "isolated": True}


class Stage4LgramProcessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="stage4-lgram-process-")
        cls.output = Path(cls.temporary.name)
        cls.bundle = ROOT / "artifacts/t03/e2e/P6"
        cls.deployment = cls.bundle / "service"
        source = ROOT / "artifacts/t03/source-qwen38-27b"
        artifact = cls.deployment / "tokenizer/mixed_tokenizer.json"
        mapping = cls.bundle / "trusted-bundle/trusted/byte_permutation.json"
        profile = cls.deployment / "tokenizer/grammar_profile.json"
        cls.handles = []
        for count in range(1, 10):
            built = build_grammar(
                source,
                artifact,
                mapping,
                profile,
                "regex",
                f"a{{{count},}}",
                cls.output,
                backend="guidance",
            )
            assert built["handle"].startswith("lgram_")
            cls.handles.append(built["handle"])
        import tokenizers

        ids = (
            tokenizers.Tokenizer.from_file(str(source / "tokenizer.json"))
            .encode("a", add_special_tokens=False)
            .ids
        )
        assert len(ids) == 1
        cls.token = ids[0]
        cls.payload = {
            "deployment": str(cls.deployment),
            "handles": cls.handles,
            "token": cls.token,
            "native_tokenizer_sha256": hashlib.sha256(
                (source / "tokenizer.json").read_bytes()
            ).hexdigest(),
        }
        cls.environment = patch.dict(
            os.environ,
            {
                "MIXED_GRAMMAR_DIRECTORY": str(cls.output),
                "MIXED_GRAMMAR_DEBUG_VALIDATION": "0",
                "MIXED_GRAMMAR_MAX_THREADS": "1",
            },
        )
        cls.environment.start()

    @classmethod
    def tearDownClass(cls):
        cls.environment.stop()
        cls.temporary.cleanup()

    def test_real_spawn_four_processes_bind_exact_bytes_and_accept(self):
        context = multiprocessing.get_context("spawn")
        payloads = [dict(self.payload, handles=self.handles[:1]) for _ in range(4)]
        rendezvous = context.Barrier(4)
        output = context.Queue()
        processes = [
            context.Process(
                target=_single_process_entry,
                args=(payload, rendezvous, output),
            )
            for payload in payloads
        ]
        for process in processes:
            process.start()
        try:
            results = [output.get(timeout=90) for _ in range(4)]
        finally:
            for process in processes:
                process.join(timeout=30)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=10)
            output.close()
        self.assertFalse([result for result in results if "error_type" in result])
        self.assertEqual(len({result["pid"] for result in results}), 4)
        self.assertNotIn(os.getpid(), {result["pid"] for result in results})
        self.assertTrue(all(result["accepting"] for result in results))
        self.assertEqual(len({result["prepared_bytes"] for result in results}), 1)

    def test_real_spawn_lru_eviction_preserves_all_live_matchers(self):
        context = multiprocessing.get_context("spawn")
        with context.Pool(1) as pool:
            result = pool.apply(_eviction_process, (self.payload,))
        self.assertEqual(result["live_matchers"], 9)
        self.assertEqual(len(result["prepared_bytes"]), 9)

    def test_real_spawn_interleaved_matchers_do_not_share_progress(self):
        context = multiprocessing.get_context("spawn")
        with context.Pool(1) as pool:
            result = pool.apply(_isolation_process, (self.payload,))
        self.assertTrue(result["isolated"])


if __name__ == "__main__":
    unittest.main()
