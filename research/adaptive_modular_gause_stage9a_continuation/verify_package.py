"""Final publication checks only; no image inference or model fitting."""
import ast
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):return json.loads((ROOT/path).read_text())


def main():
    prior=read('verification/prior_files_sha256.json')
    changed=[name for name,sha in prior.items() if not (REPO/name).exists() or digest(REPO/name)!=sha]
    assert changed==['README.md'],changed
    assert digest(ROOT/'archive/README-at-810df09.md')==prior['README.md']
    for name,sha in read('verification/publication_lock.json').items():assert digest(REPO/name)==sha,name
    for name,sha in read('intake/manifest_lock.json').items():assert digest(ROOT/name)==sha,name
    for name,sha in read('verification/parity_source_lock.json')['files'].items():assert digest(REPO/name)==sha,name
    for path in ROOT.glob('*.py'):ast.parse(path.read_text(),filename=str(path))
    broken=[]
    for path in [REPO/'README.md',*ROOT.glob('*.md')]:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
            if '://' in target or target.startswith('#'):continue
            resolved=(path.parent/target.split('#')[0]).resolve()
            if not resolved.exists() and resolved!=ROOT/'verification/final_checks.json':broken.append([str(path),target])
    assert not broken,broken
    intake=read('intake/amended_intake.json')
    assert read('verification/amended_intake.json')['passed']
    assert intake['eligible_training']==32983 and intake['excluded_training']==17 and intake['primary_test']==5500
    train=read('intake/training_manifest.json');test=read('intake/test_manifest.json')
    assert len(train)==32983 and len(test)==5500 and all(r['bucket']!=0 for r in test)
    assert not any('source_group' in r or 'USER_ID' in r for r in train+test)
    assert sum(r['source_presence']=='represented' for r in test)==3602
    assert sum(r['source_presence']=='absent' for r in test)==1898
    assert sum(r['deduplicated_within_cell'] for r in test)==5498
    invalid=[r for r in read('intake/test_subgroup_metric_validity.json') if not r['eleven_class_macro_defined']]
    assert invalid==[dict(bucket=10,eleven_class_macro_defined=False,missing_classes=['hockey'],subgroup='absent')]
    packets=read('intake/reporting_packet_counts.json')
    assert packets['total_images']==31663 and packets['batches_per_trajectory']==1993
    assert len(packets['order_checks'])==12 and all(r['minimum_primary_cell']>0 for r in packets['order_checks'])
    parity=read('results/parity.json');gate=read('verification/parity_gate.json')
    assert len(parity['images'])==32 and sum(r['passed'] for r in parity['images'])==27
    assert gate['status']=='STOP_FOR_REVIEW_PARITY_FAILURE' and not gate['full_extraction_authorized_by_gates']
    assert gate['extraction_resource_gate_pass'] and read('verification/parity_result_checks.json')['passed']
    ledger=(ROOT/'results/resource_ledger.jsonl').read_bytes()
    continuity=read('verification/ledger_continuity.json')
    old=(REPO/continuity['source']).read_bytes()
    assert hashlib.sha256(old).hexdigest()==continuity['source_sha256'] and ledger.startswith(old)
    rows=[json.loads(x) for x in ledger.splitlines()]
    total=sum(r['charged_cpu_seconds'] for r in rows)
    parity_cpu=sum(r['charged_cpu_seconds'] for r in rows if r['category'] in ('parity','extraction'))
    assert total+3600<28800 and parity_cpu<2400
    assert not any(r['category'] in ['extraction','development','preflight','reporting'] for r in rows)
    assert max(r.get('child_peak_rss_bytes',0) for r in rows)<=2147483648
    forward_runs=[r for r in rows if r['category']=='parity' and any(str(x).endswith('/parity.py') for x in r['command'])]
    assert len(forward_runs)==1
    assert not any(p.suffix.lower() in {'.jpg','.jpeg','.png','.zip','.pth','.pt','.npy','.npz','.tar'} for p in ROOT.rglob('*') if p.is_file())
    result=dict(passed=True,scientific_status='STOP_FOR_REVIEW_PARITY_FAILURE',
                meaning='Publication consistency verified; numerical feature parity remains failed.',
                prior_tracked_files=len(prior),prior_files_unchanged_except_archived_root_readme=True,
                local_markdown_links_pass=True,source_and_manifest_locks_pass=True,
                complete_prior_cpu_ledger_retained=True,eligible_training_images=32983,primary_test_images=5500,
                parity_passed=27,parity_failed=5,parity_runs=1,test_extraction_runs=0,
                charged_cpu_before_this_verifier=total,parity_extraction_cpu_before_this_verifier=parity_cpu,
                raw_images_weights_feature_arrays_published=False)
    (ROOT/'verification/final_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
