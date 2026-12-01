"""Authorized fixed matrices and fail-closed gates; no selective reruns or thinning."""
import argparse,hashlib,json,platform,sys,time
from pathlib import Path
import numpy as np
import scipy
from data import Data,ROOT,MATRIX
from runner import run


def prerequisites():
    assert json.loads((ROOT/'intake/final_data_gate.json').read_text())['status']=='PASS'
    assert json.loads((ROOT/'verification/learners.json').read_text())['passed']
    assert json.loads((ROOT/'verification/runner.json').read_text())['passed']
    assert json.loads((ROOT/'verification/intake_publication.json').read_text())['published_before_learner_fitting']


def lock(name,extra=None):
    source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py'))}
    files={p:str(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for p in ['BASELINE_ADAPTERS.md','intake/final_data_gate.json','sources/baselines.json']}
    report=dict(frozen_unix=time.time(),python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),source_sha256=source,files_sha256=files,extra=extra)
    (ROOT/f'verification/{name}.json').write_text(json.dumps(report,indent=2)+'\n');return report


def development():
    prerequisites();lock('development_source_lock');data=Data('development');records=[]
    for config in MATRIX:
        for lr in [.01,.03,.1]:
            for order in [801001,801002]:
                for initialization in [809001,809002]:
                    r=run(config,data,order,initialization,lr,ROOT/'results/development');records.append(r)
                    print(json.dumps(dict(completed=len(records),total=204,config=config['id'],lr=lr,score=r['development_score'],cpu=r['process_cpu_seconds'])),flush=True)
    assert len(records)==204
    means={config['id']:{str(lr):float(np.mean([r['development_score'] for r in records if r['config']==config['id'] and r['lr']==lr])) for lr in [.01,.03,.1]} for config in MATRIX}
    core={str(lr):float(np.mean([means[c['id']][str(lr)] for c in MATRIX if c['rule'] in ('sgd','agem')])) for lr in [.01,.03,.1]}
    common=min([.01,.03,.1],key=lambda lr:(core[str(lr)],lr))
    selected={c['id']:common if c['rule'] in ('sgd','agem') else min([.01,.03,.1],key=lambda lr:(means[c['id']][str(lr)],lr)) for c in MATRIX}
    result=dict(trajectories=204,configuration_means=means,common_core_means=core,selected_rates=selected,
                score='.5 mean of four current-episode held-out macro errors + .5 bucket-1 held-out macro error immediately before its return',
                test_features_or_outcomes_used=False,reporting_features_used=False)
    (ROOT/'results/development_selection.json').write_text(json.dumps(result,indent=2)+'\n')
    lock('learning_rate_freeze',result);print(json.dumps(result),flush=True)


def preflight():
    prerequisites();rates=json.loads((ROOT/'results/development_selection.json').read_text())['selected_rates']
    data=Data('preflight');records=[]
    for config in MATRIX:
        r=run(config,data,801001,809001,rates[config['id']],ROOT/'results/preflight');records.append(r)
        print(json.dumps(dict(completed=len(records),total=17,config=config['id'],cpu=r['process_cpu_seconds'],scratch=r['scratch_peak_bytes'])),flush=True)
    # The launcher charges this command after exit. Gate is computed by a separate metered command.
    result=dict(complete=True,configurations=17,trajectories=[dict(config=r['config'],cpu_seconds=r['process_cpu_seconds'],scratch_peak_bytes=r['scratch_peak_bytes'],steps=r['steps'],examples=r['examples'],work=r['work'],evaluator_work=r['evaluator_work']) for r in records],slowest_cpu=max(r['process_cpu_seconds'] for r in records),resource_gate_pending_launcher_charge=True,accuracy_is_not_validation=True)
    (ROOT/'verification/preflight_measurements.json').write_text(json.dumps(result,indent=2)+'\n')


def gate():
    assert json.loads((ROOT/'verification/development.json').read_text())['passed']
    assert json.loads((ROOT/'verification/preflight_trajectories.json').read_text())['passed']
    from data import CACHE,OLD
    for name,digest in json.loads((OLD/'intake/manifest_lock.json').read_text()).items():
        assert hashlib.sha256((OLD/name).read_bytes()).hexdigest()==digest
    for name in ['train','test']:
        metadata=json.loads((ROOT/f'intake/{name}_feature_manifest.json').read_text())
        with (CACHE/metadata['external_artifact']).open('rb') as file:
            assert hashlib.file_digest(file,'sha256').hexdigest()==metadata['external_artifact_sha256']
    measured=json.loads((ROOT/'verification/preflight_measurements.json').read_text());assert measured['complete'] and measured['configurations']==17
    rows=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    used=sum(r['charged_cpu_seconds'] for r in rows);slow=measured['slowest_cpu']
    # Reserve 10 CPU seconds for this gate/freeze command and fixed launcher bookkeeping.
    projected=used+10+2*408*slow+3600
    passed=projected<=28800
    out=dict(passed=passed,charged_before_gate=used,gate_and_freeze_allowance=10,slowest_complete_preflight_cpu=slow,factor=2,reporting_trajectories=408,analysis_reserve=3600,projected_total_cpu=projected,ceiling=28800)
    (ROOT/'verification/reporting_resource_gate.json').write_text(json.dumps(out,indent=2)+'\n')
    if passed:lock('reporting_source_lock',out)
    print(json.dumps(out),flush=True)
    if not passed:raise SystemExit(2)


def reporting():
    prerequisites();gate=json.loads((ROOT/'verification/reporting_resource_gate.json').read_text());assert gate['passed']
    locked=json.loads((ROOT/'verification/reporting_source_lock.json').read_text())
    for name,digest in locked['source_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    for name,digest in locked['files_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest
    rates=json.loads((ROOT/'results/development_selection.json').read_text())['selected_rates'];n=0
    # Two independent one-thread workers, within the approved at-most-two-worker contract.
    import concurrent.futures,multiprocessing
    jobs=[(config,order,initialization,rates[config['id']]) for order in range(811001,811013) for initialization in [819001,819002] for config in MATRIX]
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
        for result in pool.map(report_job,jobs,chunksize=1):
            n+=1;print(json.dumps(dict(completed=n,total=408,**result)),flush=True)


_WORKER_DATA=None

def report_job(job):
    global _WORKER_DATA
    if _WORKER_DATA is None:_WORKER_DATA=Data('reporting')
    config,order,initialization,lr=job
    r=run(config,_WORKER_DATA,order,initialization,lr,ROOT/'results/reporting')
    return dict(config=config['id'],order=order,initialization=initialization,cpu=r['process_cpu_seconds'])


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['development','preflight','gate','reporting']);a=p.parse_args()
    globals()[a.mode]()
if __name__=='__main__':main()
