"""XE1 factory-local trusted context/result reuse contract tests."""
from __future__ import annotations

import copy
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from mixed_tokenizer import grammar_build as gb
from mixed_tokenizer import trusted_constraints as tc


class _Context:
    def __init__(self, root: Path):
        self.source_dir = root / 'source'
        self.artifact = root / 'artifact'
        self.trusted_map = root / 'map'
        self.identity = {'binding': 'test-immutable-binding'}


class TrustedFactoryReuseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.context = _Context(self.root)
        self.calls = []
        self.contexts = []

        def build(*args, **kwargs):
            self.calls.append((copy.deepcopy(args), copy.deepcopy(kwargs)))
            self.contexts.append(kwargs['_context'])
            return {
                'backend': kwargs['backend'],
                'handle': f"handle-{len(self.calls)}",
                'nested': {'items': []},
                'prepare_and_export_seconds': 1.0,
            }

        self.build = build
        self.context_patch = patch.object(
            tc, 'TrustedBuildContext', return_value=self.context
        )
        self.build_patch = patch.object(tc, 'build_grammar', side_effect=build)
        self.context_type = self.context_patch.start()
        self.build_mock = self.build_patch.start()
        self.addCleanup(self.context_patch.stop)
        self.addCleanup(self.build_patch.stop)
        self.addCleanup(self.temp.cleanup)

    def factory(self, backend='xgrammar'):
        return tc.TrustedGrammarFactory(
            source_dir=self.root / 'source', artifact=self.root / 'artifact',
            trusted_map=self.root / 'map', profile=self.root / 'profile',
            output_dir=self.root / 'out', backend=backend,
        )

    def test_factory_forwards_native_options_into_reused_context(self):
        from mixed_tokenizer.native_source import NativeSourceOptions

        options = NativeSourceOptions('hf_bytelevel_bpe', 'none')
        factory = tc.TrustedGrammarFactory(
            source_dir=self.root / 'source', artifact=self.root / 'artifact',
            trusted_map=self.root / 'map', profile=self.root / 'profile',
            output_dir=self.root / 'out', native_options=options,
        )
        factory.compile(tc.GrammarSpec('regex', 'a+'))
        factory.compile(tc.GrammarSpec('regex', 'b+'))

        assert self.context_type.call_count == 1
        assert self.context_type.call_args.kwargs['native_options'] is options
        assert self.build_mock.call_count == 2

    def test_same_semantics_hits_and_returns_independent_metadata(self):
        factory = self.factory()
        spec = tc.GrammarSpec('json_schema', {'type': 'object'})
        first = factory.compile(spec)
        first['nested']['items'].append('caller mutation')
        second = factory.compile(spec)
        self.assertEqual(self.build_mock.call_count, 1)
        self.assertEqual(first['handle'], second['handle'])
        self.assertEqual(second['nested'], {'items': []})
        self.assertLess(second['prepare_and_export_seconds'], 1.0)

    def test_different_specs_reuse_one_context_and_none_empty_stay_distinct(self):
        factory = self.factory()
        factory.compile(tc.GrammarSpec('json_schema', {'type': 'object'}, None))
        factory.compile(tc.GrammarSpec('json_schema', {'type': 'object'}, {}))
        factory.compile(tc.GrammarSpec('json_schema', {'type': 'string'}, None))
        self.assertEqual(self.context_type.call_count, 1)
        self.assertEqual(self.build_mock.call_count, 3)
        self.assertEqual(self.contexts, [self.context] * 3)

    def test_output_backend_and_direct_tail_environment_are_keyed(self):
        factory = self.factory('guidance')
        spec = tc.GrammarSpec('regex', 'a+')
        with patch.dict(os.environ, {'MIXED_LLG_DIRECT_TAIL_MAX_STATES': '64'}):
            factory.compile(spec)
            factory.compile(spec)
        with patch.dict(os.environ, {'MIXED_LLG_DIRECT_TAIL_MAX_STATES': '65'}):
            factory.compile(spec)
        factory.output_dir = self.root / 'other-output'
        factory.compile(spec)
        factory.backend = 'xgrammar'
        factory.compile(spec)
        self.assertEqual(self.build_mock.call_count, 4)
        self.assertEqual(self.context_type.call_count, 1)

    def test_failure_is_not_cached_and_lru_is_bounded(self):
        factory = self.factory()
        factory._CACHE_LIMIT = 2
        spec = tc.GrammarSpec('regex', 'a+')
        with patch.object(tc, 'build_grammar', side_effect=[RuntimeError('fail'), {
            'backend': 'xgrammar', 'handle': 'ok', 'prepare_and_export_seconds': 1.0,
        }]) as retry:
            with self.assertRaisesRegex(RuntimeError, 'fail'):
                factory.compile(spec)
            self.assertEqual(factory.compile(spec)['handle'], 'ok')
            self.assertEqual(retry.call_count, 2)
        for source in ('b+', 'c+'):
            factory.compile(tc.GrammarSpec('regex', source))
        self.assertLessEqual(len(factory._cache), 2)
        factory.compile(spec)
        self.assertEqual(self.build_mock.call_count, 3)

    def test_gzip_diagnostic_environment_is_keyed(self):
        factory = self.factory()
        spec = tc.GrammarSpec('regex', 'a+')
        with patch.dict(os.environ, {'MIXED_GRAMMAR_GZIP_DIAGNOSTICS': '0'}):
            factory.compile(spec)
            factory.compile(spec)
        with patch.dict(os.environ, {'MIXED_GRAMMAR_GZIP_DIAGNOSTICS': '1'}):
            factory.compile(spec)
        self.assertEqual(self.build_mock.call_count, 2)

    def test_hot_lookup_does_not_wait_for_unrelated_cold_build(self):
        factory = self.factory()
        hot = tc.GrammarSpec('regex', 'hot')
        cold = tc.GrammarSpec('regex', 'cold')
        factory.compile(hot)
        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocking_build(*args, **kwargs):
            if args[5] == 'cold':
                entered.set()
                self.assertTrue(release.wait(5))
            return {'backend': 'xgrammar', 'handle': args[5], 'prepare_and_export_seconds': 1.0}

        with patch.object(tc, 'build_grammar', side_effect=blocking_build):
            cold_thread = threading.Thread(target=lambda: factory.compile(cold))
            cold_thread.start()
            self.assertTrue(entered.wait(2))
            hot_thread = threading.Thread(target=lambda: (factory.compile(hot), finished.set()))
            hot_thread.start()
            try:
                self.assertTrue(finished.wait(1), 'hot lookup blocked behind cold build')
            finally:
                release.set()
                cold_thread.join(5)
                hot_thread.join(5)

    def test_factory_rejects_cross_fork_use(self):
        factory = self.factory()
        factory._pid = os.getpid() + 1
        with self.assertRaisesRegex(RuntimeError, 'after fork'):
            factory.compile(tc.GrammarSpec('regex', 'a+'))


class NativeSourceRecoveryTests(unittest.TestCase):
    def test_recovers_options_only_when_complete_source_identity_matches(self):
        from mixed_tokenizer.codec import canonical_json, digest_json
        from mixed_tokenizer.native_source import recover_native_options

        source = {
            'model_id': 'local:qwen',
            'revision': 'content-sha256:' + 'a' * 64,
            'files_sha256': {'tokenizer.json': 'b' * 64},
        }
        payload = {'source': source}
        with tempfile.TemporaryDirectory() as directory:
            artifact = Path(directory) / 'mixed_tokenizer.json'
            artifact.write_bytes(canonical_json({
                'payload': payload, 'sha256': digest_json(payload),
            }))
            with (
                patch('mixed_tokenizer.runtime.MixedTokenizer.from_file'),
                patch('mixed_tokenizer.reference.load_reference') as load,
            ):
                from types import SimpleNamespace
                load.side_effect = (
                    SimpleNamespace(source={'different': True}),
                    SimpleNamespace(source=source),
                )
                options = recover_native_options(Path(directory), artifact)

        assert options.tokenizer_kind == 'hf_bytelevel_bpe'
        assert options.added_policy == 'config_overlay'
        assert options.frontend_adapter == 'default'
        assert load.call_args.kwargs['native_options'] is options
        assert load.call_args.kwargs.get('model_profile') is None
        assert load.call_args.kwargs['native_options'] == options

    def test_grammar_build_cli_forwards_native_options(self):
        import sys
        from mixed_tokenizer import grammar_build

        argv = [
            'grammar_build', 'profile', '--source-dir', 'source',
            '--artifact', 'artifact', '--trusted-map', 'map',
            '--tokenizer-dir', 'deployment', '--tokenizer-kind',
            'hf_bytelevel_bpe', '--added-policy', 'none',
        ]
        with (
            patch.object(sys, 'argv', argv),
            patch.object(grammar_build, 'build_profile', return_value={}) as build,
            patch('builtins.print'),
        ):
            grammar_build.main()

        options = build.call_args.kwargs['native_options']
        assert options.tokenizer_kind == 'hf_bytelevel_bpe'
        assert options.added_policy == 'none'


class AutoFallbackContextTests(unittest.TestCase):
    def test_auto_fallback_receives_the_same_private_context(self):
        context = object()
        expected = {'backend': 'guidance', 'handle': 'lgram_' + 'a' * 64}
        with (
            patch.object(
                gb, '_build_xgrammar_grammar',
                side_effect=gb.XGrammarCapabilityError('known'),
            ) as xg,
            patch('mixed_tokenizer.llguidance_build.build_llguidance_grammar', return_value=expected) as llg,
        ):
            result = gb.build_grammar(
                Path('source'), Path('artifact'), Path('map'), Path('profile'),
                'regex', 'a+', Path('out'), backend='auto', _context=context,
            )
        self.assertIs(result, expected)
        self.assertIs(xg.call_args.kwargs['_context'], context)
        self.assertIs(llg.call_args.kwargs['_context'], context)


if __name__ == '__main__':
    unittest.main()
