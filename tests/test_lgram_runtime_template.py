"""Focused contract tests for the deployed lgram runtime template cache."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

from mixed_tokenizer.lgram_runtime import (
    LGRAM_FORMAT,
    LGRAM_RELAXED_FORMAT,
    MixedLLGuidanceCompiler,
)
from mixed_tokenizer.runtime import MixedTokenizer

ARTIFACT = Path('/home/administrator/Constrained-Decoding2-perf-opt/mixed-tokenizer/artifacts/t03/e2e/P6/service/tokenizer/mixed_tokenizer.json')


class FakeMatcher:
    def __init__(self):
        self.state = []

    def is_error(self):
        return False


class FakeTemplate:
    def __init__(self, raw):
        self.raw = raw
        self.matchers = []

    def create_matcher(self):
        matcher = FakeMatcher()
        self.matchers.append(matcher)
        return matcher


class FakeEnv:
    def __init__(self, delay=0.0):
        self.raws = []
        self.templates = []
        self.legacy_raws = []
        self.relaxed_raws = []
        self.relaxed_legacy_raws = []
        self.delay = delay
        self.failures = 0

    def create_runtime_template(self, raw):
        if self.delay:
            time.sleep(self.delay)
        if self.failures:
            self.failures -= 1
            raise ValueError('injected import failure')
        self.raws.append(raw)
        template = FakeTemplate(raw)
        self.templates.append(template)
        return template

    def create_matcher(self, raw):
        self.legacy_raws.append(raw)
        return FakeMatcher()

    def create_relaxed_runtime_template(self, raw):
        self.relaxed_raws.append(raw)
        template = FakeTemplate(raw)
        self.templates.append(template)
        return template

    def create_relaxed_matcher(self, raw):
        self.relaxed_legacy_raws.append(raw)
        return FakeMatcher()


class RuntimeTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mixed = MixedTokenizer.from_file(ARTIFACT)

    def compiler(self, env, snapshot_format=LGRAM_FORMAT):
        tokenizer = SimpleNamespace(mixed=self.mixed, deployment_directory=ARTIFACT.parent)
        with (
            patch.dict(
                os.environ, {'MIXED_GRAMMAR_DIRECTORY': str(ARTIFACT.parent)}
            ),
            patch('llguidance.LLScheme3Env', return_value=env),
        ):
            compiler = MixedLLGuidanceCompiler(tokenizer, 248320)
        snapshots = {f'lgram_{index:064x}': f'raw-{index}'.encode() for index in range(16)}
        patcher = patch.object(
            compiler._registry,
            'snapshot',
            side_effect=lambda _tokenizer, handle: SimpleNamespace(
                raw=snapshots[handle], format=snapshot_format
            ),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        return compiler

    def test_hit_reuses_template_but_not_matcher(self):
        env = FakeEnv()
        compiler = self.compiler(env)
        handle = 'lgram_' + '0' * 64
        first = compiler.create_matcher(handle)
        second = compiler.create_matcher(handle)
        self.assertIsNot(first, second)
        self.assertEqual(env.raws, [b'raw-0'])
        self.assertEqual(len(env.templates[0].matchers), 2)
        self.assertEqual(compiler.template_cache_info, {
            'size': 1, 'capacity': 8, 'hits': 1, 'misses': 1, 'builds': 1, 'evictions': 0,
        })

    def test_lru_is_bounded_and_eviction_rebuilds_from_snapshot(self):
        env = FakeEnv()
        compiler = self.compiler(env)
        handles = [f'lgram_{index:064x}' for index in range(9)]
        for handle in handles:
            compiler.create_matcher(handle)
        self.assertEqual(len(compiler._templates), 8)
        self.assertNotIn(handles[0], compiler._templates)
        compiler.create_matcher(handles[0])
        self.assertEqual(len(env.raws), 10)
        self.assertEqual(compiler.template_cache_info['builds'], 10)
        self.assertEqual(compiler.template_cache_info['evictions'], 2)

    def test_concurrent_cold_build_is_single_flight(self):
        env = FakeEnv(delay=0.03)
        compiler = self.compiler(env)
        handle = 'lgram_' + '0' * 64
        with ThreadPoolExecutor(max_workers=8) as pool:
            matchers = list(pool.map(lambda _: compiler.create_matcher(handle), range(8)))
        self.assertEqual(len({id(matcher) for matcher in matchers}), 8)
        self.assertEqual(len(env.raws), 1)
        self.assertEqual(compiler.template_cache_info['builds'], 1)
        self.assertEqual(compiler.template_cache_info['hits'], 7)
        self.assertEqual(compiler.template_cache_info['misses'], 1)

    def test_failed_import_is_not_cached(self):
        env = FakeEnv()
        env.failures = 1
        compiler = self.compiler(env)
        handle = 'lgram_' + '0' * 64
        with self.assertRaisesRegex(ValueError, 'injected'):
            compiler.create_matcher(handle)
        compiler.create_matcher(handle)
        self.assertEqual(len(env.raws), 1)
        self.assertEqual(compiler.template_cache_info['builds'], 1)
        self.assertEqual(compiler.template_cache_info['misses'], 2)

    def test_debug_revalidates_without_template_cache(self):
        env = FakeEnv()
        compiler = self.compiler(env)
        handle = 'lgram_' + '0' * 64
        with patch.dict(os.environ, {'MIXED_GRAMMAR_DEBUG_VALIDATION': '1'}):
            compiler.create_matcher(handle)
            compiler.create_matcher(handle)
        self.assertEqual(env.legacy_raws, [b'raw-0', b'raw-0'])
        self.assertEqual(env.raws, [])
        self.assertEqual(compiler.template_cache_info['size'], 0)

    def test_relaxed_hit_debug_and_semantic_rejection(self):
        env = FakeEnv()
        compiler = self.compiler(env, LGRAM_RELAXED_FORMAT)
        handle = 'lgram_' + '0' * 64
        first = compiler.create_relaxed_matcher(handle)
        second = compiler.create_relaxed_matcher(handle)
        self.assertIsNot(first, second)
        self.assertEqual(env.relaxed_raws, [b'raw-0'])
        self.assertEqual(len(env.templates), 1)
        self.assertEqual(len(env.templates[0].matchers), 2)
        self.assertEqual(compiler.template_cache_info['hits'], 1)
        with self.assertRaisesRegex(ValueError, 'exact .*rejects relaxed'):
            compiler.create_matcher(handle)
        exact_compiler = self.compiler(FakeEnv(), LGRAM_FORMAT)
        with self.assertRaisesRegex(ValueError, 'relaxed .*requires relaxed'):
            exact_compiler.create_relaxed_matcher(handle)

        debug_env = FakeEnv()
        debug_compiler = self.compiler(debug_env, LGRAM_RELAXED_FORMAT)
        with patch.dict(os.environ, {'MIXED_GRAMMAR_DEBUG_VALIDATION': '1'}):
            debug_compiler.create_relaxed_matcher(handle)
            debug_compiler.create_relaxed_matcher(handle)
        self.assertEqual(debug_env.relaxed_legacy_raws, [b'raw-0', b'raw-0'])
        self.assertEqual(debug_env.relaxed_raws, [])
        self.assertEqual(debug_compiler.template_cache_info['size'], 0)

    def test_deployed_dispatch_alternates_formats_without_sharing_templates(self):
        exact_handle = 'lgram_' + '0' * 64
        relaxed_handle = 'lgram_' + '1' * 64
        formats = {exact_handle: LGRAM_FORMAT, relaxed_handle: LGRAM_RELAXED_FORMAT}

        def snapshots(_tokenizer, handle):
            return SimpleNamespace(
                raw=f'raw-{int(handle[-1])}'.encode(), format=formats[handle]
            )

        env = FakeEnv()
        compiler = self.compiler(env)
        compiler._registry.snapshot.side_effect = snapshots
        exact_first = compiler.create_deployed_matcher(exact_handle)
        relaxed_first = compiler.create_deployed_matcher(relaxed_handle)
        exact_second = compiler.create_deployed_matcher(exact_handle)
        relaxed_second = compiler.create_deployed_matcher(relaxed_handle)
        self.assertIsNot(exact_first, exact_second)
        self.assertIsNot(relaxed_first, relaxed_second)
        self.assertEqual(env.raws, [b'raw-0'])
        self.assertEqual(env.relaxed_raws, [b'raw-1'])
        self.assertEqual(set(compiler._templates), {exact_handle, relaxed_handle})
        self.assertEqual(compiler.template_cache_info['builds'], 2)
        self.assertEqual(compiler.template_cache_info['hits'], 2)

        debug_env = FakeEnv()
        debug_compiler = self.compiler(debug_env)
        debug_compiler._registry.snapshot.side_effect = snapshots
        with patch.dict(os.environ, {'MIXED_GRAMMAR_DEBUG_VALIDATION': '1'}):
            debug_compiler.create_deployed_matcher(exact_handle)
            debug_compiler.create_deployed_matcher(relaxed_handle)
        self.assertEqual(debug_env.legacy_raws, [b'raw-0'])
        self.assertEqual(debug_env.relaxed_legacy_raws, [b'raw-1'])
        self.assertEqual(debug_env.raws, [])
        self.assertEqual(debug_env.relaxed_raws, [])
        self.assertEqual(debug_compiler.template_cache_info['size'], 0)

    def test_process_boundary_fails_closed(self):
        env = FakeEnv()
        compiler = self.compiler(env)
        compiler._pid += 1
        try:
            with self.assertRaisesRegex(RuntimeError, 'process boundary'):
                compiler.create_matcher('lgram_' + '0' * 64)
            with self.assertRaisesRegex(RuntimeError, 'process boundary'):
                _ = compiler.template_cache_info
        finally:
            compiler._pid -= 1


if __name__ == '__main__':
    unittest.main(verbosity=2)
