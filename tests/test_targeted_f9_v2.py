import unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"src"),str(ROOT/"scripts")]
import run_targeted_f9_v2 as targeted
import run_p4_final_f9 as common
class TargetedF9ScopeTests(unittest.TestCase):
 def test_exact_ten_executable_eight_na_and_modalities(self):
  specs=targeted.build_inventory();self.assertEqual(len(specs),10);self.assertEqual(len({s.key for s in specs}),10);self.assertTrue(all(s.attempt==1 for s in specs))
  expected={('qwen36','xgrammar'),('qwen36','guidance'),('qwen38','xgrammar'),('qwen38','guidance'),('minimax3','xgrammar'),('minimax3','guidance'),('deepseek41','xgrammar'),('deepseek41','guidance'),('kimi26','xgrammar'),('kimi3','xgrammar')}
  self.assertEqual({(s.alias,s.backend) for s in specs},expected)
  for s in specs:
   if s.alias in {'qwen36','qwen38','minimax3'}:self.assertEqual(s.modalities,('image','video'))
   elif s.alias=='kimi26':self.assertEqual(s.modalities,('image','predecoded_video_chunks'))
   else:self.assertEqual(s.modalities,('image',))
  na=targeted.na_records();self.assertEqual(len(na),8);self.assertEqual(sum(r['reason_code']=='INTRINSIC_TEXT_ONLY' for r in na),6);self.assertEqual(sum(r['reason_code']=='UNSUPPORTED_NATIVE_TOKENIZER_TYPE' for r in na),2);self.assertTrue(all(r['http_requests']==0 for r in na))
 def test_no_kimi_guidance_or_text_only_job_and_unique_reports(self):
  cfg=targeted.config();ref={'id':'test','path':'/tmp/f9-freeze.json','sha256':'0'*64};jobs=[common.make_job(cfg,s,ref) for s in targeted.build_inventory()]
  self.assertFalse(any(j.spec.alias in {'kimi26','kimi3'} and j.spec.backend=='guidance' for j in jobs));self.assertFalse(any(j.spec.alias in {'glm52','glm53','deepseek-v4-flash'} for j in jobs));self.assertEqual(len({j.report_path for j in jobs}),10);self.assertTrue(all(j.spec.attempt==1 for j in jobs))
 def test_existing_common_orchestrator_remains_twelve_but_not_used(self):
  self.assertEqual(len(common.build_inventory(common.Attempts(qwen=1,minimax=1,deepseek=1,kimi=1))),12);self.assertNotEqual(targeted.build_inventory(),common.build_inventory())
if __name__=='__main__':unittest.main()
