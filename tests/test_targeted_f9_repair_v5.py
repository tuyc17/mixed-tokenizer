import sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import run_targeted_f9_repair_v5 as targeted
class TargetedRepairV3Tests(unittest.TestCase):
 def test_exact_four_failed_cells_and_seven_modalities(self):
  specs=targeted.build_inventory();self.assertEqual([(s.alias,s.backend) for s in specs],[('kimi26','xgrammar'),('kimi3','xgrammar'),('minimax3','xgrammar'),('minimax3','guidance')]);self.assertTrue(all(s.attempt==1 for s in specs));self.assertEqual(sum(len(s.modalities) for s in specs),7);self.assertEqual(len(targeted.base.na_records()),8)
 def test_minimax_removes_only_duplicate_outer_lock(self):
  jobs=targeted.jobs();mm=[j for j in jobs if j.spec.family=='minimax'];self.assertEqual(len(mm),2)
  for job in mm:
   self.assertNotEqual(job.argv[:3],('flock','-x','/tmp/scheme3-p4-http.lock'));self.assertTrue(job.argv[0].endswith('/.venv-t03/bin/python'));self.assertTrue(job.argv[1].endswith('/scripts/run_p4_minimax_f9.py'));self.assertEqual(job.spec.attempt,1)
  kimi=[j for j in jobs if j.spec.family=='kimi'];self.assertTrue(all(j.argv[:3]==('flock','-x','/tmp/scheme3-p4-http.lock') for j in kimi))
 def test_direct_prerequisites_fresh_and_correct(self):
  jobs=targeted.direct_jobs();self.assertEqual(len(jobs),2);self.assertEqual([j.argv[j.argv.index('--profile')+1] for j in jobs],['kimi-k26','kimi-k3']);self.assertTrue(all(j.argv[-1]=='1' and j.spec.attempt==1 for j in jobs));self.assertEqual(len({j.report_path for j in jobs}),2)
 def test_fresh_roots_and_six_pass_cells_retained(self):
  retained=targeted.retained_previous();self.assertEqual(len(retained),6);self.assertTrue(all(c['status']=='PASS' and c['strict_validation_status']=='VALID' for c in retained));self.assertNotEqual(targeted.PREVIOUS,targeted.OUT);self.assertIs(targeted.base.OUT,targeted.OUT)
if __name__=='__main__':unittest.main()
