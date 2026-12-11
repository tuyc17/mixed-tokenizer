#!/usr/bin/env python3
"""Fresh ten-cell native-MM F9 targeted orchestrator; no marker/final aggregation."""
from __future__ import annotations
import argparse,datetime,hashlib,json,os,subprocess,sys,time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import aggregate_nine_model_acceptance as acceptance
import run_p4_final_f9 as common
import run_p5_text_matrix as resource
from mixed_tokenizer.p5_text import load_p5_text_manifest
P=Path('/mnt/d/Constrained-Decoding/scheme3-outputs/p5');B=P/'implementation-v10-source62-final-v1';OUT=B/'targeted-f9-native-mm-v2';DRIVER_OUTPUT=OUT/'driver-output';CELLS=OUT/'cells';FREEZE=OUT/'source-freeze.json'
sha=lambda p:acceptance.sha256_file(Path(p));binding=lambda p:{'path':str(Path(p).resolve()),'sha256':sha(p)}
def dump(p,v):resource._json_write_new(Path(p),v)
def reference():return {'id':'implementation-v10-targeted-f9-native-mm-v2','path':str(FREEZE.resolve()),'sha256':sha(FREEZE)}
def build_inventory():
 families=(('qwen36','qwen','qwen36-27b',('image','video')),('qwen38','qwen','qwen38-27b-current',('image','video')),('deepseek41','deepseek','deepseek41',('image',)),('kimi26','kimi','kimi26',('image','predecoded_video_chunks')),('kimi3','kimi','kimi3',('image',)),('minimax3','minimax','minimax3',('image','video')))
 specs=[]
 for alias,family,driver,modalities in families:
  backends=('xgrammar',) if alias in {'kimi26','kimi3'} else ('xgrammar','guidance')
  for backend in backends:specs.append(common.CellSpec(len(specs)+1,alias,family,driver,backend,1,modalities))
 return tuple(specs)
def na_records():
 rows=[]
 for alias in ('glm52','glm53','deepseek-v4-flash'):
  for backend in ('xgrammar','guidance'):rows.append({'key':[alias,backend,'F9'],'status':'N/A','reason_code':'INTRINSIC_TEXT_ONLY','http_requests':0})
 for alias in ('kimi26','kimi3'):rows.append({'key':[alias,'guidance','F9'],'status':'N/A','reason_code':'UNSUPPORTED_NATIVE_TOKENIZER_TYPE','http_requests':0})
 return rows
def config():
 return common.RunConfig(freeze_reference=FREEZE,output_root=DRIVER_OUTPUT,report_path=DRIVER_OUTPUT/'http-summary-v4.json',python=resource._validated_interpreter(ROOT/'.venv-t03/bin/python'),attempts=common.Attempts(qwen=1,minimax=1,deepseek=1,kimi=1),root=ROOT,kimi_evidence=ROOT/'verification/reports/nine-model-p4/kimi-http-v1.json',kimi_evidence_sha256=sha(ROOT/'verification/reports/nine-model-p4/kimi-http-v1.json'))
def jobs():
 c=config();r=reference();return [common.make_job(c,s,r) for s in build_inventory()]
def validation_context():
 _,provenance,excluded=acceptance._load_exclusions(acceptance.DEFAULT_P4_EXCLUSIONS);r=reference();freeze=acceptance._load_f9_source_freeze({'source_freeze':r},excluded);manifest=load_p5_text_manifest(ROOT/'verification/manifests/nine-model-p5-text-v1.json')
 def revalidate():return acceptance._load_f9_source_freeze({'source_freeze':r},excluded)
 return common.ValidationContext(reference=r,freeze=freeze,manifest=manifest,excluded=excluded,revalidate_callback=revalidate,provenance={'targeted_scope':'10 executable native-MM F9 cells plus 8 scoped N/A','exclusions':provenance,'lineage':binding(OUT/'lineage.json'),'preflight':binding(OUT/'preflight-report.json'),'marker_or_official_final':False})
def execute_monitored(job,cfg,attempt,timeout=10800):
 attempt.mkdir(parents=True,exist_ok=False);started=common._utc_now();start=time.monotonic();wall_start=time.time();env=os.environ.copy();env.update({'HF_HUB_OFFLINE':'1','HF_DATASETS_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','VLLM_TARGET_DEVICE':'cpu','VLLM_NO_USAGE_STATS':'1','PYTHONFAULTHANDLER':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONPYCACHEPREFIX':'/tmp/scheme3-tmp/pycache','TMPDIR':'/tmp/scheme3-tmp','OMP_NUM_THREADS':'1','MIXED_GRAMMAR_WORKER_MAX_PROCESSES':'1','MIXED_GRAMMAR_MAX_THREADS':'1','MIXED_GRAMMAR_RULE_CACHE':'0'})
 command={'schema':'implementation-v10-targeted-f9-command-v1','job_id':job.spec.job_id,'key':list(job.spec.key),'modalities':list(job.spec.modalities),'attempt':1,'argv':list(job.argv),'cwd':str(job.cwd),'source_freeze':reference(),'started_utc':started,'timeout_seconds':timeout};dump(attempt/'command.json',command)
 stdout_path=attempt/'driver.stdout.log';stderr_path=attempt/'driver.stderr.log';process=None;launch_error=None;returncode=None;timed_out=False;aborted=None;owned=set();cleanup=[];count=0;max_rss=0;min_mem=None;min_swap=None;max_swap=0
 with stdout_path.open('xb') as stdout,stderr_path.open('xb') as stderr,(attempt/'resource-monitor.jsonl').open('x',encoding='utf-8',buffering=1) as monitor:
  try:
   try:process=subprocess.Popen(list(job.argv),cwd=job.cwd,env=env,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,start_new_session=True)
   except Exception as error:launch_error=common._error_record(error)
   if process is not None:
    deadline=time.monotonic()+timeout
    while True:
     owned.update(resource._descendant_service_groups(process.pid));sample=resource._resource_sample(process.pid,owned);count+=1;max_rss=max(max_rss,sample['owned_cell_rss_kib']);min_mem=sample['mem_available_kib'] if min_mem is None else min(min_mem,sample['mem_available_kib']);min_swap=sample['swap_free_kib'] if min_swap is None else min(min_swap,sample['swap_free_kib']);max_swap=max(max_swap,sample['swap_total_kib']-sample['swap_free_kib']);monitor.write(json.dumps(sample,sort_keys=True)+'\n')
     low=sample['mem_available_kib']<2*1024*1024 and sample['swap_free_kib']<2*1024*1024;swap=sample['swap_free_kib']<2*1024*1024
     if (low or swap) and process.poll() is None:
      aborted={'reason':'MEM_AND_SWAP_LOW' if low else 'SWAP_IMMINENT_EXHAUSTION','sample':sample,'matrix_wide_kill':False};owned.update(resource._descendant_service_groups(process.pid));cleanup.extend(resource._cleanup_service_groups(owned,process.pid,wall_start));resource._terminate_process(process);returncode=process.returncode;break
     remaining=deadline-time.monotonic()
     try:returncode=process.wait(timeout=max(.001,min(1.,remaining)));owned.update(resource._descendant_service_groups(process.pid));break
     except subprocess.TimeoutExpired:
      if time.monotonic()>=deadline:timed_out=True;owned.update(resource._descendant_service_groups(process.pid));resource._terminate_process(process);returncode=process.returncode;break
  except BaseException:
   if process is not None:owned.update(resource._descendant_service_groups(process.pid));resource._terminate_process(process)
   raise
  finally:
   cleanup.extend(resource._cleanup_service_groups(owned,process.pid if process is not None else -1,wall_start))
 summary={'schema':'scheme3-p5-cell-resource-summary-v1','sample_count':count,'interval_seconds_max':1.0,'max_owned_cell_rss_kib':max_rss,'min_mem_available_kib':min_mem,'min_swap_free_kib':min_swap,'max_swap_used_kib':max_swap,'resource_aborted':aborted is not None,'abort_condition':'(MemAvailable<2GiB AND SwapFree<2GiB) OR SwapFree<2GiB','owned_cell_groups_only':True,'matrix_wide_kill':False,'cleanup_records':cleanup,'timed_out':timed_out};dump(attempt/'resource-summary.json',summary)
 record={'schema':'scheme3-nine-model-p4-f9-single-shot-job-v1','job_id':job.spec.job_id,'job_sha256':job.job_sha256,'profile':job.spec.alias,'driver_profile':job.spec.driver_profile,'backend':job.spec.backend,'feature':'F9','attempt':1,'modalities':list(job.spec.modalities),'invocation':1,'retry_to_pass':False,'argv':list(job.argv),'cwd':str(job.cwd),'started_at':started,'finished_at':common._utc_now(),'duration_seconds':max(0.,time.monotonic()-start),'exit_code':returncode,'process_error':launch_error,'stdout':binding(stdout_path),'stderr':binding(stderr_path),'expected_cell_report':str(job.report_path),'cell_report_sha256':None,'resource_aborted':aborted is not None,'resource_abort':aborted,'timed_out':timed_out,'attempt_evidence':str(attempt),'command_sha256':sha(attempt/'command.json'),'resource_summary_sha256':sha(attempt/'resource-summary.json'),'resource_monitor_sha256':sha(attempt/'resource-monitor.jsonl')};dump(attempt/'job.json',record);return record,summary
def main(argv=None):
 parser=argparse.ArgumentParser();parser.add_argument('--dry-run',action='store_true');args=parser.parse_args(argv);lineage=json.loads((OUT/'lineage.json').read_text());assert lineage['executable_cells']==10 and lineage['na_cells']==8;plan=[{'key':list(j.spec.key),'modalities':list(j.spec.modalities),'attempt':1,'argv':list(j.argv),'report':str(j.report_path),'job_sha256':j.job_sha256} for j in jobs()];assert len(plan)==10 and not any(k['key'][0] in {'kimi26','kimi3'} and k['key'][1]=='guidance' for k in plan)
 if args.dry_run:
  assert not os.path.lexists(DRIVER_OUTPUT) and not os.path.lexists(CELLS);report={'schema':'implementation-v10-targeted-f9-dry-run-v1','status':'DRY_RUN','executable_cells':10,'na_cells':8,'commands':plan,'source_freeze':reference(),'processes_started':False,'cell_writes_performed':False,'text_cells_rerun':0,'marker_or_official_final':False};dump(OUT/'dry-run.json',report);print(json.dumps({'status':'DRY_RUN','executable_cells':10,'na_cells':8,'dry_run_sha256':sha(OUT/'dry-run.json')},indent=2));return 0
 dry=json.loads((OUT/'dry-run.json').read_text());assert dry['commands']==plan and not os.path.lexists(DRIVER_OUTPUT) and not os.path.lexists(CELLS);DRIVER_OUTPUT.mkdir();CELLS.mkdir();cfg=config();context=validation_context();cells=[];job_records=[];resources=[];global_errors=[]
 for job in jobs():
  attempt=CELLS/job.spec.alias/job.spec.backend/'F9/attempts/0001';record,rs=execute_monitored(job,cfg,attempt);cell=common.collect_cell(job,record,context);record['cell_report_sha256']=cell['cell_report_sha256'];cell['resource_aborted']=record['resource_aborted'];cell['timed_out']=record['timed_out'];cell['resource_summary']=binding(attempt/'resource-summary.json');cell['job_record']=binding(attempt/'job.json')
  if record['resource_aborted']:cell['status']='RESOURCE_ABORT';cell['strict_validation_status']='NOT_VALIDATED_RESOURCE_ABORT';cell['final_acceptance_eligible']=False
  cells.append(cell);job_records.append(record);resources.append(rs);dump(attempt/'collected-cell.json',cell);print(json.dumps({'key':list(job.spec.key),'status':cell['status'],'reported_status':cell['reported_status'],'exit_code':record['exit_code'],'seconds':record['duration_seconds'],'resource_aborted':record['resource_aborted']},sort_keys=True),flush=True)
 try:assert context.revalidate()==context.freeze
 except Exception as error:global_errors.append(common._error_record(error))
 counts=Counter(c['status'] for c in cells);selected_pass=len(cells)==10 and counts==Counter({'PASS':10}) and not global_errors;resource_summary={'sample_count':sum(r['sample_count'] for r in resources),'min_mem_available_kib':min(r['min_mem_available_kib'] for r in resources if r['min_mem_available_kib'] is not None),'min_swap_free_kib':min(r['min_swap_free_kib'] for r in resources if r['min_swap_free_kib'] is not None),'max_owned_cell_rss_kib':max(r['max_owned_cell_rss_kib'] for r in resources),'max_interval_seconds':max(r['interval_seconds_max'] for r in resources),'resource_abort_cells':sum(r['resource_aborted'] for r in resources),'survivor_pids':sum(len(x.get('remaining_survivor_pids',[])) for r in resources for x in r['cleanup_records'])}
 summary={'schema':'implementation-v10-targeted-f9-run-summary-v1','status':'TARGETED_10_PASS_8_NA' if selected_pass else 'TARGETED_ACTUAL_FAILURES','created_utc':common._utc_now(),'executable_cells':10,'completed_cells':len(cells),'outcomes':dict(counts),'na_cells':na_records(),'na_count':8,'logical_f9_cells':18,'selected_pass':selected_pass,'inventory_complete':len(cells)==10,'source_freeze':reference(),'lineage':binding(OUT/'lineage.json'),'preflight':binding(OUT/'preflight-report.json'),'dry_run':binding(OUT/'dry-run.json'),'cells':cells,'jobs':job_records,'jobs_sha256':hashlib.sha256(common._compact_json(job_records)).hexdigest(),'resource_summary':resource_summary,'post_inventory_global_errors':global_errors,'canonical_per_cell_validator':'aggregate_nine_model_acceptance._validate_execution_cell_report','text_cells_rerun':0,'new_http_routes':False,'full_weights_downloaded':False,'kimi_guidance_executed':False,'official_aggregate162':False,'marker_created':False,'final_acceptance':False,'model_quality_claimed':False};dump(OUT/'run-summary.json',summary);print(json.dumps({'status':summary['status'],'outcomes':dict(counts),'na':8,'selected_pass':selected_pass,'run_summary_sha256':sha(OUT/'run-summary.json'),'resource_summary':resource_summary},indent=2));return 0 if selected_pass else 1
if __name__=='__main__':raise SystemExit(main())
