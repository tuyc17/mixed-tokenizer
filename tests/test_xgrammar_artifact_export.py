"""XE9 canonical artifact export and optional gzip diagnostic tests."""
from __future__ import annotations

import gzip
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from mixed_tokenizer import grammar_build as gb
from mixed_tokenizer.codec import canonical_json, load_json


class ArtifactExportTests(unittest.TestCase):
    def test_size_record_reuses_raw_and_retains_opt_in_gzip(self):
        value = {'text': '你好', 'nested': [1, True, None]}
        raw = canonical_json(value)
        without = gb.size_record(value, raw=raw, gzip_diagnostic=False)
        with_gzip = gb.size_record(value, raw=raw, gzip_diagnostic=True)
        self.assertEqual(without, {'raw_bytes': len(raw), 'gzip9_bytes': None})
        self.assertEqual(with_gzip, {
            'raw_bytes': len(raw),
            'gzip9_bytes': len(gzip.compress(raw, compresslevel=9, mtime=0)),
        })
        # The standalone helper keeps its historical opt-in-by-default behavior.
        self.assertEqual(gb.size_record(value), with_gzip)

    def test_canonical_envelope_bytes_exactly_match_codec(self):
        for payload in (
            {},
            {'unicode': '你好', 'nested': {'b': [1, 2], 'a': None}},
            {'format': 'mgram', 'flag': False, 'items': ['x', '\"', '\\']},
        ):
            with self.subTest(payload=payload):
                payload_raw = canonical_json(payload)
                digest = hashlib.sha256(payload_raw).hexdigest()
                envelope = {'payload': payload, 'sha256': digest}
                self.assertEqual(
                    gb._canonical_envelope_bytes(payload_raw, digest),
                    canonical_json(envelope),
                )

    def test_atomic_publication_uses_final_bytes_and_checks_collisions(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'mgram.json'
            payload = {'grammar': {'rules': [1, 2]}, 'plan': {'states': [3]}}
            payload_raw = canonical_json(payload)
            digest = hashlib.sha256(payload_raw).hexdigest()
            envelope = {'payload': payload, 'sha256': digest}
            raw = gb._canonical_envelope_bytes(payload_raw, digest)
            gb._publish_mgram(path, envelope, raw=raw)
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(load_json(path), envelope)
            gb._publish_mgram(path, envelope, raw=raw)
            self.assertEqual(path.read_bytes(), raw)
            with self.assertRaisesRegex(ValueError, 'different content'):
                gb._publish_mgram(path, {'payload': {'changed': True}, 'sha256': digest}, raw=raw)

    def test_gzip_diagnostic_flag_is_strict(self):
        with patch.dict(os.environ, {gb._GZIP_DIAGNOSTICS_ENV: '0'}):
            self.assertFalse(gb._gzip_diagnostics_enabled())
        with patch.dict(os.environ, {gb._GZIP_DIAGNOSTICS_ENV: '1'}):
            self.assertTrue(gb._gzip_diagnostics_enabled())
        with patch.dict(os.environ, {gb._GZIP_DIAGNOSTICS_ENV: 'yes'}):
            with self.assertRaisesRegex(ValueError, 'must be 0 or 1'):
                gb._gzip_diagnostics_enabled()


if __name__ == '__main__':
    unittest.main()
