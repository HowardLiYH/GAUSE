"""Static/preservation audit of the stopped Stage 9A intake. No model execution."""
from pathlib import Path
import ast,collections,hashlib,json,math,re,subprocess
from fractions import Fraction
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
BASE='38fb697eeb9521866dd0d9bd3a5b94258f2f4113'

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 (ROOT/'verification/checks.json').write_text('{"status":"CHECKING"}\n')
 prior=json.loads((ROOT/'verification/prior_files_sha256.json').read_text())
 names=subprocess.check_output(['git','ls-tree','-r','--name-only','-z',BASE],cwd=REPO).decode().split('\0')
 assert set(filter(None,names))==set(prior) and len(prior)==19479
 for name,digest in prior.items():
  p=ROOT/'archive/README-at-38fb697.md' if name=='README.md' else REPO/name
  assert sha(p)==digest,name
 changed=subprocess.check_output(['git','diff','--name-only',BASE],cwd=REPO).decode().splitlines()
 assert all(n=='README.md' or n.startswith('research/adaptive_modular_gause_stage9a/') for n in changed)
 m=json.loads((ROOT/'intake/manifest.json').read_text());a=json.loads((ROOT/'configs/approved_contract.json').read_text());matrix=json.loads((ROOT/'configs/matrix.json').read_text())
 assert m['status']=='FAILED_AVAILABILITY_GATE_STOP_FOR_REVIEW'
 assert not m['full_intake_passed'] and not m['fitting_authorized_now'] and not m['reporting_authorized_now']
 assert m['actual_model_fits']==m['actual_preflights']==m['actual_reporting_trajectories']==m['actual_feature_extractions']==0
 assert len(matrix['configurations'])==17 and len({r['id'] for r in matrix['configurations']})==17
 assert len(matrix['primary_comparisons'])==16
 assert len({(r['candidate'],r['reference']) for r in matrix['primary_comparisons']})==16
 assert 17*12*2==a['reporting_trajectories']==408
 assert 17*3*2*2==a['development_trajectories']==204
 assert 16*20*12==a['retention_guard_rows']==3840
 assert 2058*11+11==a['linear_parameters']==22649
 assert 22649*4==a['linear_weight_bytes']==90596
 assert 2070*32==a['full_parameters']==66240
 assert 2070*28==a['H_parameters']==57960
 assert a['evidence_manager_ceiling_bytes']==2097152 and a['replay_records']==120
 assert a['cpu_ceiling_seconds']==28800 and a['analysis_reserve_cpu_seconds']==3600
 assert a['preflight_context_identities']==10 and a['preflight_configurations']==17
 assert math.comb(10,5)==252 and 2**10-2==1022
 f=json.loads((ROOT/'configs/evaluation_fixtures.json').read_text())
 for key,prefix in [('equal_half_weighting','half_'),('equal_class_weighting','class')]:
  r=f[key]
  if prefix=='half_':observed=(Fraction(r['half_a_errors'],r['half_a_n'])+Fraction(r['half_b_errors'],r['half_b_n']))/2
  else:observed=(Fraction(r['class0_errors'],r['class0_n'])+Fraction(r['class1_errors'],r['class1_n']))/2
  assert float(observed)==r['expected_error']==.5
 r=f['initializations_then_orders'];effect=100*(sum(Fraction(str(x)) for x in r['candidate_init_errors'])-sum(Fraction(str(x)) for x in r['reference_init_errors']))/2
 assert effect==r['expected_order_difference_percentage_points']==5
 assert 100*(Fraction(22,100)-Fraction(20,100))<=2
 conf=json.loads((ROOT/'intake/confirmed_manifest.json').read_text())
 assert conf['test_archive_full_sha256']==m['archives'][1]['publisher_expected_sha256']==m['archives'][1]['locally_verified_sha256']
 assert conf['test_archive_crc_all_members_pass'] and not conf['test_feature_or_tensor_members']
 assert m['archives'][0]['locally_verified_sha256'] is None
 dirs={s:json.loads((ROOT/f'intake/clear10-{s}.zip.directory.json').read_text()) for s in ['train','test']}
 assert len(dirs['test'])==6319 and len(dirs['train'])==33382
 ids={}
 for split,rows in dirs.items():
  imgs=[r['path'] for r in rows if '/labeled_images/' in r['path'] and not r['path'].endswith('/')]
  ids[split]={Path(n).stem for n in imgs};assert len(ids[split])==len(imgs)
  cnt=collections.Counter(n.split('/')[2] for n in imgs)
  assert sum(v for k,v in cnt.items() if k!='0')==(33000 if split=='train' else 5500)
 assert not ids['train']&ids['test']
 assert not any('/features/' in r['path'] or r['path'].endswith(('.pt','.pth','.npz','.npy')) for r in dirs['test'])
 header=json.loads((ROOT/'intake/training_feature_header.json').read_text())
 assert header['records']==300 and header['observed_dimension']==2048 and header['observed_dtype']=='float32'
 assert header['ids_match_official_training_class'] and header['test_ids_in_this_feature_dictionary']==0
 # Audit server range responses, guarding against a cached mismatched interval.
 requests=0
 for file in ['http_requests.json','confirmation_http_requests.json','header_http_requests.json']:
  for r in json.loads((ROOT/'intake'/file).read_text()):
   assert 'error' not in r,r
   if r['range'][0] is not None:
    lo,hi=r['range'];assert r['bytes']==hi-lo+1
    assert r['content_range'].startswith(f'bytes {lo}-{hi}/')
   requests+=1
 links=0
 for p in [REPO/'README.md']+[p for p in ROOT.rglob('*.md') if 'archive' not in p.parts]:
  for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
   target=target.split('#')[0].strip('<>')
   if not target or re.match(r'[a-z]+:',target):continue
   assert (p.parent/target).exists(),(p,target)
   links+=1
 files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
 assert not any(p.suffix in {'.zip','.jpg','.png','.pth','.pt','.npy','.npz','.pkl'} for p in files)
 assert {p.name for p in files if p.suffix=='.py'}=={'budget.py','intake_availability.py','intake_confirm.py','inspect_feature_header.py','verify_intake.py'}
 for code in ROOT.glob('*.py'):ast.parse(code.read_text(),filename=str(code))
 ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
 cpu=sum(r['charged_cpu_seconds'] for r in ledger);assert cpu<28800
 result={'status':'PASS_STATIC_AND_PRESERVATION_CHECKS','data_gate':'FAIL_MISSING_TEST_FEATURES','study_executed':False,'baseline_commit':BASE,'prior_files_preserved':len(prior),'archived_readme_exact':True,'local_links_checked':links,'http_requests_audited':requests,'planned_configurations':17,'planned_reporting_trajectories':408,'planned_development_trajectories':204,'primary_comparisons':16,'guard_rows':3840,'linear_parameters':22649,'full_preflight_contexts_required':10,'balanced_maps_at_ten_contexts':252,'nonempty_maps_at_ten_contexts':1022,'actual_fits':0,'actual_preflights':0,'actual_feature_extractions':0,'charged_cpu_before_this_wrapper_exits':cpu,'ledger_authoritative_after_wrapper_exit':True,'intake_artifact_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'intake').glob('*.json'))},'limitations':['Only one training tensor dictionary metadata inspected','Full training archive hash, encoder provenance and source-group audit pending','No baseline or learner verification completed','No empirical resource gate or reporting outcome exists']}
 (ROOT/'verification/checks.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='intake_artifact_hashes'},indent=2))
if __name__=='__main__':main()
