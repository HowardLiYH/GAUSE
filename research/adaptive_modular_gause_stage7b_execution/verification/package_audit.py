"""Publication integrity checks; no training, new statistical tests or model changes."""
import hashlib,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=ROOT.parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
lock=json.loads((ROOT/'configs/source_lock.json').read_text())
for name,value in lock['files'].items():assert digest(REPO/name)==value,name
final=json.loads((ROOT/'verification/final_checks.json').read_text());assert final['status']=='passed' and final['reporting_trajectories']==384
assert json.loads((ROOT/'verification/intervals_and_decisions.json').read_text())['status']=='passed'
assert len(list((ROOT/'results/reporting').glob('*/summary.json')))==384
assert len(list((ROOT/'results/preflight').glob('*/summary.json')))==16
prior=json.loads((ROOT/'verification/prior_files_sha256.json').read_text());assert digest(ROOT/'archive/README-at-ff0f28c.md')==prior['README.md']
changed=subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=REPO,text=True).splitlines();assert set(changed)<={'README.md'},changed
broken=[];count=0
for path in [REPO/'README.md',*ROOT.glob('*.md')]:
    for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',path.read_text()):
        if '://' in target or target.startswith('#'):continue
        target=target.split('#')[0]
        if not target:continue
        count+=1
        if not (path.parent/target).exists():broken.append([str(path.relative_to(REPO)),target])
assert not broken,broken
for name,value in json.loads((ROOT/'analysis/analysis_manifest.json').read_text()).items():assert digest(ROOT/'analysis'/name)==value,name
for name,value in json.loads((ROOT/'figures/manifest.json').read_text()).items():assert digest(ROOT/'figures'/name)==value,name
ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()];cpu=sum(x['charged_cpu_seconds'] for x in ledger);assert cpu<7200
# The wrapper appends the ledger and its current output after this function;
# resource_final is the later ledger-derived closing record. Git versions them.
excluded={'artifacts_manifest.json','verification/package_audit.json','verification/package_audit.log','results/resource_ledger.jsonl','verification/resource_final.json'}
files=[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and str(p.relative_to(ROOT)) not in excluded]
large=[str(p.relative_to(ROOT)) for p in files if p.stat().st_size>=95*1024**2];assert not large,large
save(ROOT/'artifacts_manifest.json',dict(files={str(p.relative_to(ROOT)):digest(p) for p in sorted(files)},excluded_mutable_closing_records=sorted(excluded)))
result=dict(status='passed',locked_files=len(lock['files']),historical_files_verified_in_final_audit=final['prior_files_verified'],
            old_tracked_files_changed=changed,local_document_links=count,broken_links=broken,preserved_reporting_runs=384,preserved_preflight_runs=16,
            manifest_files=len(files),manifest_payload_bytes=sum(p.stat().st_size for p in files),cpu_before_current_audit=cpu,
            failed_scientific_commands=[r['command'] for r in ledger if r.get('returncode',0)!=0],
            reviewed_figures=['prediction_effects.png','retention_guards.png','weighted_and_unweighted_paths.png','measured_resources.png'],
            reporting_attempts=1,no_stage7c=True)
save(ROOT/'verification/package_audit.json',result);print(json.dumps(result))
