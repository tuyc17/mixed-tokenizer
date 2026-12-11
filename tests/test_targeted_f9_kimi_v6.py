import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import run_targeted_f9_kimi_v6 as targeted
import verify_p4_kimi_http_weights as verifier
import run_p4_kimi_http as http
class TargetedKimiV6Tests(unittest.TestCase):
 def test_exact_two_failed_cells_three_modalities(self):
  specs=targeted.build_inventory();self.assertEqual([(s.alias,s.backend,s.attempt,s.modalities) for s in specs],[('kimi26','xgrammar',1,('image','predecoded_video_chunks')),('kimi3','xgrammar',1,('image',))]);self.assertEqual(len(targeted.base.na_records()),8)
 def test_direct_prerequisites_are_fresh(self):
  jobs=targeted.direct_jobs();self.assertEqual(len(jobs),2);self.assertEqual([j.argv[j.argv.index('--profile')+1] for j in jobs],['kimi-k26','kimi-k3']);self.assertTrue(all(j.argv[-1]=='1' for j in jobs));self.assertEqual(len({j.report_path for j in jobs}),2)
 def test_direct_verifier_and_consumer_source_sets_are_identical(self):
  expected={'scripts/run_p4_kimi_http.py','scripts/p4_native_output.py','scripts/p4_kimi_http_runtime.py','scripts/verify_p4_kimi_http_weights.py','scripts/build_p4_kimi_fixtures.py'};self.assertEqual(set(verifier.source_hashes()),expected);self.assertEqual(verifier.source_hashes(),http.direct_source_evidence())
 def test_eight_prior_pass_cells_and_fresh_identity(self):
  retained=targeted.retained_previous();self.assertEqual(len(retained),8);self.assertTrue(all(c['status']=='PASS' and c['strict_validation_status']=='VALID' for c in retained));self.assertEqual(sum(c['profile']=='minimax3' for c in retained),2);self.assertEqual(targeted.base.reference()['id'],'implementation-v10-targeted-f9-native-mm-kimi-v6');self.assertNotEqual(targeted.OUT,targeted.PREVIOUS)
if __name__=='__main__':unittest.main()
