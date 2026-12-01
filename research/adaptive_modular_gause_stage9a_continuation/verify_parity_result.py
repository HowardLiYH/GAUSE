"""Verify saved parity/gate arithmetic and frozen sources; never rerun inference."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]


def read(path):return json.loads((ROOT/path).read_text())


def main():
    parity=read('results/parity.json'); gate=read('verification/parity_gate.json')
    sample=read('intake/parity_sample.json')
    assert [r['image_id'] for r in parity['images']]==[r['image_id'] for r in sample]
    assert len(parity['images'])==32
    for row in parity['images']:
        assert all(math.isfinite(row[k]) and row[k]>=0 for k in ['relative_l2','max_coordinate_error','reference_norm'])
        assert row['relative_l2_pass']==(row['relative_l2']<=1e-4)
        assert row['max_coordinate_pass']==(row['max_coordinate_error']<=5e-4)
        assert row['passed']==(row['relative_l2_pass'] and row['max_coordinate_pass'])
        assert len(row['reference_vector_sha256'])==len(row['extracted_vector_sha256'])==64
    failed=[r for r in parity['images'] if not r['passed']]
    assert len(failed)==5
    assert not parity['all_32_pass'] and not gate['numerical_parity_pass']
    assert gate['status']=='STOP_FOR_REVIEW_PARITY_FAILURE' and not gate['full_extraction_authorized_by_gates']
    assert [p['batch_size'] for p in parity['profiles']]==[10,10,10,2]
    per_image=[]
    for p in parity['profiles']:
        value=p['cpu_seconds']/p['batch_size']; per_image.append(value)
        assert math.isclose(value,p['cpu_seconds_per_image'],rel_tol=1e-14)
    worst=max(per_image)
    assert worst==gate['worst_batch_cpu_per_image']==parity['worst_measured_cpu_per_image']
    projected=gate['charged_extraction_parity_cpu_before_gate']+1+2*worst*5500
    assert math.isclose(projected,gate['subcap_projection_seconds'],rel_tol=1e-14)
    assert projected<2400 and gate['extraction_resource_gate_pass']
    assert hashlib.sha256((ROOT/'results/parity.json').read_bytes()).hexdigest()==gate['parity_result_sha256']
    source_lock=read('verification/parity_source_lock.json')
    for name,digest in source_lock['files'].items():
        assert hashlib.sha256((REPO/name).read_bytes()).hexdigest()==digest
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    parity_runs=[r for r in ledger if r['category']=='parity' and any(str(x).endswith('/parity.py') for x in r['command'])]
    assert len(parity_runs)==1 and parity_runs[0]['returncode']==2
    assert source_lock['created_unix']<parity_runs[0]['started_unix']
    assert not any(r['category'] in ['extraction','development','preflight','reporting'] for r in ledger)
    continuity=read('verification/ledger_continuity.json')
    old=(REPO/continuity['source']).read_bytes()
    assert hashlib.sha256(old).hexdigest()==continuity['source_sha256']
    assert (ROOT/'results/resource_ledger.jsonl').read_bytes().startswith(old)
    with (ROOT/'results/parity_errors.csv').open('w',newline='') as f:
        keys=['image_id','bucket','label','relative_l2','max_coordinate_error','reference_norm','relative_l2_pass','max_coordinate_pass','passed']
        writer=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');writer.writeheader()
        writer.writerows({k:r[k] for k in keys} for r in parity['images'])
    result=dict(passed=True,meaning='Saved measurements and the required parity stop are consistent; numerical parity failed.',
                total_images=32,passed_images=27,failed_images=5,failed_image_ids=[r['image_id'] for r in failed],
                failure_relative_l2_range=[min(r['relative_l2'] for r in failed),max(r['relative_l2'] for r in failed)],
                failure_max_coordinate_range=[min(r['max_coordinate_error'] for r in failed),max(r['max_coordinate_error'] for r in failed)],
                passing_max_relative_l2=max(r['relative_l2'] for r in parity['images'] if r['passed']),
                passing_max_coordinate_error=max(r['max_coordinate_error'] for r in parity['images'] if r['passed']),
                resource_projection_seconds=projected,numerical_gate_pass=False,resource_gate_pass=True,
                frozen_sources_and_sample_unchanged=True,prior_cpu_ledger_preserved_verbatim=True,
                forward_inference_runs=1,test_feature_extraction_runs=0,
                verification_scope='Independent recomputation of decisions/projection from saved per-image measurements and profiles, not a second numerical extraction.')
    (ROOT/'verification/parity_result_checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
