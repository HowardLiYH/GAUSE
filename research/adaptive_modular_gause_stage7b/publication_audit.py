"""Publication file integrity only; no model evaluation or training."""
from pathlib import Path
import hashlib,json,re
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
    prior=json.loads((ROOT/'verification/prior_files_sha256.json').read_text())
    changed=[n for n,h in prior.items() if sha(REPO/n)!=h]
    assert changed==['README.md'],changed
    assert sha(ROOT/'archive/README-at-2ea33c1.md')==prior['README.md']
    lock=json.loads((ROOT/'configs/diagnosis_lock.json').read_text())
    for n,h in lock['files'].items():assert sha(REPO/n)==h,n
    assert json.loads((ROOT/'verification/design_checks.json').read_text())['status']=='passed'
    assert json.loads((ROOT/'analysis/diagnosis_checks.json').read_text())['neural_training_steps']==0
    links=0
    for f in [REPO/'README.md',*ROOT.glob('*.md')]:
        s=re.sub(r'\$\$.*?\$\$|\$[^$\n]*\$','',f.read_text(),flags=re.S)
        for target in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)\)',s):
            if re.match(r'^[a-z]+:|^#',target):continue
            assert (f.parent/target.split('#')[0]).exists(),(f,target)
            links+=1
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    assert all(r.get('returncode',0)==0 for r in ledger)
    total=sum(r['charged_cpu_seconds'] for r in ledger)
    assert total<7200
    save(ROOT/'verification/publication_checks.json',dict(status='passed',prior_files=len(prior),changed_prior_files=changed,
        previous_readme_archived_exactly=True,locked_diagnosis_files=len(lock['files']),local_links=links,
        charged_cpu_seconds=total,neural_training_steps=0,reporting_environments_opened=False,
        figure_review='PNG visually inspected: labels, legend, target-informed caveat and phase values readable; PNG/PDF exported',
        publication_scope='Bounded saved-state diagnosis, literature, derivation and prospective protocol only'))
    paths=sorted([REPO/'README.md',*ROOT.glob('*.md'),*ROOT.glob('*.py'),*(ROOT/'configs').glob('*.json')])
    save(ROOT/'verification/proposal_lock.json',dict(scope='Proposed protocol and diagnosis/publication code locked after diagnosis, before any future Stage 7B implementation; not an experimental source lock',files={str(f.relative_to(REPO)):sha(f) for f in paths}))
    paths=[REPO/'README.md']+[f for f in ROOT.rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.name not in ('artifact_manifest.json','.DS_Store') and f.suffix!='.pyc']
    manifest={str(f.relative_to(REPO)):dict(bytes=f.stat().st_size,sha256=sha(f)) for f in sorted(paths)}
    save(ROOT/'verification/artifact_manifest.json',dict(scope='Release bytes excluding this self-referential manifest',files=manifest))
    print(json.dumps(dict(status='passed',files=len(manifest),bytes=sum(r['bytes'] for r in manifest.values()),prior_files=len(prior),local_links=links,charged_cpu_seconds=total)))
if __name__=='__main__':main()
