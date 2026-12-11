from __future__ import annotations
import json
import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import run_features_e2e as driver
import aggregate_nine_model_acceptance as acceptance
from mixed_tokenizer.p5_text import load_p5_text_manifest
from mixed_tokenizer.grammar_build import (
    lower_extended_structural_tag,
    uses_extended_native_structural_tag,
    uses_minimax_native_structural_tag,
)
from mixed_tokenizer.grammar_options import normalize_frontend_options
from mixed_tokenizer.llguidance_build import serialize_llguidance_grammar

class F3ProfileLoweringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest=load_p5_text_manifest(ROOT/'verification/manifests/nine-model-p5-text-v1.json')
        cls.references={}
        cls.byte_vocabs={}
        cls.cases={c['name']:c for c in driver.structured_cases('tools','test')}
    def _raw(self,alias,name):
        p=self.manifest.by_alias(alias)
        if alias not in self.references:
            self.references[alias]=driver.load_reference(p.source_dir,p.model_profile)
            self.byte_vocabs[alias]=driver._native_byte_vocab(self.references[alias])
        c=self.cases[name]
        return p,driver.tools_spec(c['tools'],c['tool_choice'],model=p.structural_tag_model,parallel_tool_calls=c['parallel_tool_calls'])
    def _check(self,alias,backend,name):
        p,raw=self._raw(alias,name);vocab=self.byte_vocabs[alias]
        effective=driver._f3_effective_spec(raw,backend=backend,case_name=name,native_byte_vocab=vocab)
        native={'structured_outputs':{'structural_tag':driver.canonical_json(effective.source).decode()}}
        decl=driver._f3_ast_declarations(raw,effective,backend=backend,case_name=name,native_request=native);decl['native']=native
        acceptance._validate_f3_ast_declaration(decl,name,True,backend,f'{alias}/{backend}/{name}')
        if backend=='xgrammar' and name=='auto':
            self.assertEqual(raw.source,effective.source)
            self.assertIsNone(decl['lowering'])
            self.assertEqual((effective.frontend_options or {}).get('native_raw_auto',False),uses_extended_native_structural_tag(raw.source))
        if backend=='guidance' and name=='auto':
            self.assertFalse(decl['raw_qwen_auto_language_equivalence_claimed'])
        if decl['lowering']=='lower_extended_structural_tag':
            self.assertTrue(uses_extended_native_structural_tag(raw.source))
            self.assertEqual(
                lower_extended_structural_tag(effective.source,vocab,guidance_auto=backend=='guidance' and name=='auto'),
                effective.source,
                'extended lowering must be idempotent after factory pre-lowering',
            )
        return raw,effective,decl
    def test_extended_profile_families_and_idempotence(self):
        for alias in ('glm52','glm53','deepseek-v4-flash','deepseek41','kimi26','kimi3'):
            for backend in (('xgrammar',) if alias in {'kimi26','kimi3'} else ('xgrammar','guidance')):
                for name in ('auto','required','named'):
                    raw,effective,decl=self._check(alias,backend,name)
                    expected=None if backend=='xgrammar' and name=='auto' else 'lower_extended_structural_tag'
                    self.assertEqual(decl['lowering'],expected,(alias,backend,name))
    def test_minimax_guidance_auto_only(self):
        for backend in ('xgrammar','guidance'):
            for name in ('auto','required','named'):
                raw,effective,decl=self._check('minimax3',backend,name)
                self.assertTrue(uses_minimax_native_structural_tag(raw.source))
                expected='lower_minimax_triggered_tags' if backend=='guidance' and name=='auto' else None
                self.assertEqual(decl['lowering'],expected)
    def test_qwen_declaration_unchanged(self):
        for backend in ('xgrammar','guidance'):
            for name in ('auto','required','named'):
                raw,effective,decl=self._check('qwen36',backend,name)
                expected=None if backend=='xgrammar' and name=='auto' else 'lower_qwen_structural_tag'
                self.assertEqual(decl['lowering'],expected)
                self.assertNotIn('native_raw_auto',effective.frontend_options or {})
    def test_raw_auto_option_is_typed_and_guidance_rejects_it(self):
        self.assertEqual(normalize_frontend_options('structural_tag',{'native_raw_auto':True}),{'native_raw_auto':True})
        with self.assertRaises(ValueError):
            normalize_frontend_options('structural_tag',{'native_raw_auto':'yes'})
        with self.assertRaisesRegex(ValueError,'XGrammar-only'):
            serialize_llguidance_grammar('structural_tag',{'type':'structural_tag','format':{'type':'const_string','value':'x'}},{'native_raw_auto':True})

if __name__=='__main__':unittest.main()
