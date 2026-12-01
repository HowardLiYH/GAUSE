"""Post-reporting publication integrity audit; no training or statistical inference."""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2)+'\n')
def main():
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    for n,h in lock['files'].items():assert sha(REPO/n)==h,n
    prior=json.loads((ROOT/'verification/prior_files_sha256.json').read_text())
    changed=[n for n,h in prior.items() if sha(REPO/n)!=h]
    assert changed==['README.md'],changed
    assert sha(ROOT/'archive/README-at-3bb01d7.md')==prior['README.md']
    checked=0
    for f in [REPO/'README.md',*ROOT.glob('*.md')]:
        s=re.sub(r'\$\$.*?\$\$|\$[^$\n]*\$','',f.read_text(),flags=re.S)
        for target in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)',s):
            if re.match(r'^[a-z]+:|^#',target):continue
            assert (f.parent/target.split('#')[0]).exists(),(f,target)
            checked+=1
    assert len(list((ROOT/'results/reporting').iterdir()))==288
    assert len(list((ROOT/'results/preflight').iterdir()))==12
    for name in ['final_checks','intervals_and_decisions','figure_review']:
        assert json.loads((ROOT/f'verification/{name}.json').read_text())['status']=='passed'
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    total=sum(x['charged_cpu_seconds'] for x in ledger)
    assert total<7200 and all(x.get('returncode',0)==0 for x in ledger)
    save(ROOT/'verification/package_checks.json',dict(status='passed',locked_source_files=len(lock['files']),prior_files=len(prior),
        changed_prior_files=changed,previous_readme_archived_exactly=True,local_links_checked=checked,
        preflight_trajectories=12,reporting_trajectories=288,charged_cpu_seconds=total,
        scope='Publication integrity only; no additional training, test family, endpoints or scientific-source changes'))
    paths=[REPO/'README.md']+[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('.DS_Store','artifact_manifest.json') and p.suffix!='.pyc']
    manifest={str(p.relative_to(REPO)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(paths)}
    save(ROOT/'verification/artifact_manifest.json',dict(scope='Release files except this self-referential manifest; source lock remains prospective',files=manifest))
    for n,r in manifest.items():assert sha(REPO/n)==r['sha256']
    print(json.dumps(dict(status='passed',artifact_files=len(manifest),artifact_bytes=sum(r['bytes'] for r in manifest.values()),charged_cpu_seconds=total)))
if __name__=='__main__':main()
