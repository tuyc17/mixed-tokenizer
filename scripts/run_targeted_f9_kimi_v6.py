#!/usr/bin/env python3
"""Fresh two-cell Kimi F9 repair with monitored direct parity prerequisites."""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import run_targeted_f9_v2 as base
common=base.common;resource=base.resource
P=Path('/mnt/d/Constrained-Decoding/scheme3-outputs/p5');B=P/'implementation-v10-source62-final-v1';PREVIOUS=B/'targeted-f9-native-mm-v2';OUT=B/'targeted-f9-native-mm-kimi-v6';DRIVER_OUTPUT=OUT/'driver-output';CELLS=OUT/'cells';FREEZE=OUT/'source-freeze.json';DIRECT=OUT/'direct-prerequisites'
# Parameterize the already tested monitor/validator for this fresh root only.
base.OUT=OUT;base.DRIVER_OUTPUT=DRIVER_OUTPUT;base.CELLS=CELLS;base.FREEZE=FREEZE
def _fresh_reference():return {'id':'implementation-v10-targeted-f9-native-mm-kimi-v6','path':str(FREEZE.resolve()),'sha256':base.sha(FREEZE)}
base.reference=_fresh_reference
sha=base.sha;binding=base.binding;dump=base.dump
def build_inventory():return tuple(s for s in base.build_inventory() if s.alias in {'kimi26','kimi3'} and s.backend=='xgrammar')
def jobs():
 result=[]
 for spec in build_inventory():
  job=common.make_job(base.config(),spec,base.reference())
  if spec.family=='minimax':
   # This driver already holds the same shared flock around every server.
   assert job.argv[:3]==('flock','-x','/tmp/scheme3-p4-http.lock');argv=job.argv[3:]
   identity={'schema':'scheme3-nine-model-p4-f9-single-shot-job-v1','job_id':spec.job_id,'profile':spec.alias,'driver_profile':spec.driver_profile,'backend':spec.backend,'feature':'F9','attempt':spec.attempt,'modalities':list(spec.modalities),'argv':list(argv),'cwd':str(job.cwd),'cell_report':str(job.report_path),'invocation':1,'retry_to_pass':False}
   job=common.Job(spec,argv,job.cwd,job.report_path,hashlib.sha256(common._compact_json(identity)).hexdigest())
  result.append(job)
 return result
def direct_jobs():
 result=[]
 for index,alias in enumerate(('kimi26','kimi3'),1):
  spec=common.CellSpec(index,alias,'kimi',alias,'xgrammar',1,());driver='kimi-k26' if alias=='kimi26' else 'kimi-k3';argv=('flock','-x','/tmp/scheme3-p4-http.lock',str(ROOT/'.venv-t03/bin/python'),str(ROOT/'scripts/verify_p4_kimi_http_weights.py'),'run','--profile',driver,'--attempt','1');report=DRIVER_OUTPUT/alias/'direct/attempt1/report.json';identity={'kind':'kimi-direct-prerequisite','alias':alias,'attempt':1,'argv':list(argv),'source_freeze':base.reference()};result.append(common.Job(spec,argv,ROOT,report,hashlib.sha256(common._compact_json(identity)).hexdigest()))
 return tuple(result)
def retained_previous():
 doc2=json.loads((PREVIOUS/'run-summary.json').read_text());doc5=json.loads((B/'targeted-f9-native-mm-repair-v5/run-summary.json').read_text())
 keys2={('qwen36','xgrammar'),('qwen36','guidance'),('qwen38','xgrammar'),('qwen38','guidance'),('deepseek41','xgrammar'),('deepseek41','guidance')};keys5={('minimax3','xgrammar'),('minimax3','guidance')}
 cells=[c for c in doc2['cells'] if (c['profile'],c['backend']) in keys2]+[c for c in doc5['cells'] if (c['profile'],c['backend']) in keys5]
 assert len(cells)==8 and {(c['profile'],c['backend']) for c in cells}==keys2|keys5 and all(c['status']=='PASS' and c['strict_validation_status']=='VALID' for c in cells),'prior retained evidence is not eight valid PASS cells';return cells
def resource_totals(resources):
 mem=[r['min_mem_available_kib'] for r in resources if r['min_mem_available_kib'] is not None];swap=[r['min_swap_free_kib'] for r in resources if r['min_swap_free_kib'] is not None]
 return {'sample_count':sum(r['sample_count'] for r in resources),'min_mem_available_kib':min(mem) if mem else None,'min_swap_free_kib':min(swap) if swap else None,'max_owned_cell_rss_kib':max([r['max_owned_cell_rss_kib'] for r in resources] or [0]),'max_interval_seconds':max([r['interval_seconds_max'] for r in resources] or [0]),'resource_abort_processes':sum(r['resource_aborted'] for r in resources),'remaining_survivor_pids':sum(len(x.get('remaining_survivor_pids',[])) for r in resources for x in r['cleanup_records'])}
def main(argv=None):
 parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');args=parser.parse_args(argv);retained=retained_previous();assert len(build_inventory())==2 and len(direct_jobs())==2;lineage=json.loads((OUT/'lineage.json').read_text());assert lineage['targeted_executable_cells']==2 and lineage['retained_prior_pass_cells']==8 and lineage['na_cells']==8
 formal_plan=[{'key':list(j.spec.key),'modalities':list(j.spec.modalities),'attempt':1,'argv':list(j.argv),'report':str(j.report_path),'job_sha256':j.job_sha256} for j in jobs()];direct_plan=[{'profile':j.spec.alias,'attempt':1,'argv':list(j.argv),'report':str(j.report_path),'job_sha256':j.job_sha256} for j in direct_jobs()]
 if args.dry_run:
  assert not os.path.lexists(DRIVER_OUTPUT) and not os.path.lexists(CELLS) and not os.path.lexists(DIRECT);report={'schema':'implementation-v10-targeted-f9-kimi-v6-dry-run-v1','status':'DRY_RUN','targeted_executable_cells':2,'retained_prior_pass_cells':8,'na_cells':8,'direct_prerequisites':direct_plan,'commands':formal_plan,'source_freeze':base.reference(),'processes_started':False,'cell_writes_performed':False,'prior_pass_cells_rerun':0,'marker_or_official_final':False};dump(OUT/'dry-run.json',report);print(json.dumps({'status':'DRY_RUN','targeted_cells':2,'direct_prerequisites':2,'dry_run_sha256':sha(OUT/'dry-run.json')},indent=2));return 0
 dry=json.loads((OUT/'dry-run.json').read_text());assert dry['commands']==formal_plan and dry['direct_prerequisites']==direct_plan;assert not os.path.lexists(DRIVER_OUTPUT) and not os.path.lexists(CELLS) and not os.path.lexists(DIRECT);DRIVER_OUTPUT.mkdir();CELLS.mkdir();DIRECT.mkdir();os.environ['P4_KIMI_LARGE_OUTPUT_ROOT']=str(DRIVER_OUTPUT);resources=[];direct_results=[]
 for job in direct_jobs():
  attempt=DIRECT/job.spec.alias/'attempts/0001';record,rs=base.execute_monitored(job,base.config(),attempt);resources.append(rs);report=json.loads(job.report_path.read_text()) if job.report_path.exists() else {};status='PASS' if record['exit_code']==0 and report.get('status')=='PASS' else 'FAILED';result={'profile':job.spec.alias,'status':status,'attempt':1,'report':binding(job.report_path) if job.report_path.exists() else None,'job_record':binding(attempt/'job.json'),'resource_summary':binding(attempt/'resource-summary.json'),'exit_code':record['exit_code'],'error':report.get('error')};dump(attempt/'collected-direct.json',result);direct_results.append(result);print(json.dumps({'direct_profile':job.spec.alias,'status':status,'exit_code':record['exit_code']},sort_keys=True),flush=True)
 dump(OUT/'direct-results.json',{'schema':'implementation-v10-targeted-f9-kimi-v6-direct-results-v1','results':direct_results,'resource_summary':resource_totals(resources),'http_requests':0,'all_pass':all(r['status']=='PASS' for r in direct_results)})
 cells=[];job_records=[];global_errors=[]
 if not all(r['status']=='PASS' for r in direct_results):
  summary={'schema':'implementation-v10-targeted-f9-kimi-v6-run-summary-v1','status':'TARGETED_PREREQUISITE_FAILURE','created_utc':common._utc_now(),'targeted_executable_cells':2,'completed_cells':0,'outcomes':{},'direct_results':direct_results,'retained_prior_pass_cells':8,'na_cells':base.na_records(),'na_count':8,'selected_pass':False,'current_f9_pass_count':8,'source_freeze':base.reference(),'lineage':binding(OUT/'lineage.json'),'resource_summary':resource_totals(resources),'text_cells_rerun':0,'official_aggregate162':False,'marker_created':False,'final_acceptance':False};dump(OUT/'run-summary.json',summary);print(json.dumps({'status':summary['status'],'run_summary_sha256':sha(OUT/'run-summary.json')},indent=2));return 1
 context=base.validation_context()
 for job in jobs():
  attempt=CELLS/job.spec.alias/job.spec.backend/'F9/attempts/0001';record,rs=base.execute_monitored(job,base.config(),attempt);resources.append(rs);cell=common.collect_cell(job,record,context);record['cell_report_sha256']=cell['cell_report_sha256'];cell['resource_aborted']=record['resource_aborted'];cell['timed_out']=record['timed_out'];cell['resource_summary']=binding(attempt/'resource-summary.json');cell['job_record']=binding(attempt/'job.json');cell['direct_prerequisite']=binding(DIRECT/job.spec.alias/'attempts/0001/collected-direct.json') if job.spec.family=='kimi' else None
  if record['resource_aborted']:cell['status']='RESOURCE_ABORT';cell['strict_validation_status']='NOT_VALIDATED_RESOURCE_ABORT';cell['final_acceptance_eligible']=False
  cells.append(cell);job_records.append(record);dump(attempt/'collected-cell.json',cell);print(json.dumps({'key':list(job.spec.key),'status':cell['status'],'reported_status':cell['reported_status'],'exit_code':record['exit_code'],'seconds':record['duration_seconds'],'resource_aborted':record['resource_aborted']},sort_keys=True),flush=True)
 try:assert context.revalidate()==context.freeze
 except Exception as error:global_errors.append(common._error_record(error))
 counts=Counter(c['status'] for c in cells);selected_pass=len(cells)==2 and counts==Counter({'PASS':2}) and not global_errors and all(r['status']=='PASS' for r in direct_results);combined=retained+cells;current_pass=sum(c['status']=='PASS' for c in combined);resource_summary=resource_totals(resources)
 summary={'schema':'implementation-v10-targeted-f9-kimi-v6-run-summary-v1','status':'TARGETED_2_PASS_CURRENT_10_PASS_8_NA' if selected_pass and current_pass==10 else 'TARGETED_ACTUAL_FAILURES','created_utc':common._utc_now(),'targeted_executable_cells':2,'completed_cells':len(cells),'outcomes':dict(counts),'direct_results':direct_results,'direct_results_report':binding(OUT/'direct-results.json'),'retained_prior_pass_cells':8,'retained_prior_evidence':[{'key':[c['profile'],c['backend'],c['feature']],'status':c['status'],'cell_report_sha256':c['cell_report_sha256']} for c in retained],'na_cells':base.na_records(),'na_count':8,'logical_f9_cells':18,'selected_pass':selected_pass,'current_f9_pass_count':current_pass,'current_f9_complete':len(combined)==10 and current_pass==10,'source_freeze':base.reference(),'lineage':binding(OUT/'lineage.json'),'preflight':binding(OUT/'preflight-report.json'),'dry_run':binding(OUT/'dry-run.json'),'cells':cells,'jobs':job_records,'jobs_sha256':hashlib.sha256(common._compact_json(job_records)).hexdigest(),'resource_summary':resource_summary,'post_inventory_global_errors':global_errors,'canonical_per_cell_validator':'aggregate_nine_model_acceptance._validate_execution_cell_report','prior_pass_cells_rerun':0,'text_cells_rerun':0,'new_http_routes':False,'full_weights_downloaded':False,'kimi_guidance_executed':False,'official_aggregate162':False,'marker_created':False,'final_acceptance':False,'model_quality_claimed':False};dump(OUT/'run-summary.json',summary);print(json.dumps({'status':summary['status'],'outcomes':dict(counts),'current_f9_pass_count':current_pass,'na':8,'selected_pass':selected_pass,'run_summary_sha256':sha(OUT/'run-summary.json'),'resource_summary':resource_summary},indent=2));return 0 if selected_pass else 1
if __name__=='__main__':raise SystemExit(main())
