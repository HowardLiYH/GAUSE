"""Source-locked 24-rollout diagnostic reusing 96 compatible historical controls."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[key]='1'
import argparse
import concurrent.futures
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import resource
import shutil
import subprocess
import sys
import time
import numpy as np
from .core import c,n,CFG,BATCH,VERSION,ARM,simulate
from research.interference_allocation import study as old
ROOT=old.ROOT;HERE=ROOT/'research/privileged_rollout';BASE=HERE/'results';PREVIOUS='a3cb548c7b1196d795464cb9ebbe93af76fd276d'
read=old.read;save=c.save;sha=c.sha
PLAN=dict(version=VERSION,previous_commit=PREVIOUS,config=asdict(CFG),assessment_size=BATCH,damage_coefficient=1,initializations=[4601,4602],conditions=['unchanged','changed'],environments=[16001,16002,16003,16004,16005,16009],new_trajectories=24,reused_baselines=96,source_prefix_updates=100,new_updates_per_trajectory=800,workers=2,numerical_threads=1,cpu_ceiling=7200,prior_charge=509.972296,reserve_per_run=180,protected_metrics=old.PLAN['protected_metrics'],primary='mse_primary',benefit_margin=.10,minimum_environments_benefiting=4,noninferiority_margin=.05,equivalence_margin=.05)
SOURCES=tuple(dict.fromkeys(('research/privileged_rollout/core.py','research/privileged_rollout/study.py','research/privileged_rollout/PROTOCOL.md','research/privileged_rollout/tests/test_privileged.py','research/privileged_rollout/results/baseline_compatibility.json',*old.SOURCES)))

def baseline_rows():return [json.loads(x) for x in (old.BASE/'reporting/runs.jsonl').read_text().splitlines()]

def compatibility(create=False):
    previous_lock=old.lock_design();rows=baseline_rows();assert len(rows)==96 and len({r['run_id'] for r in rows})==96
    delivery=read(old.HERE/'DELIVERY_MANIFEST.json')
    for name,h in delivery['files'].items():assert sha(ROOT/name)==h,name
    keys={};prefixes={};streams={};records=[]
    for row in rows:
        ident=row['identity'];key=tuple(ident[k] for k in ('condition','environment_seed','initialization_seed','arm'));assert key not in keys;keys[key]=row
        assert ident['config']==json.loads(json.dumps(asdict(CFG))) and ident['source_hash']==previous_lock['source_hash']
        folder=old.BASE/'reporting/runs'/row['run_id'];assert read(folder/'summary.json')==row;old.validate(row,folder)
        sk=(ident['condition'],ident['environment_seed'])
        if sk not in streams:streams[sk]=n.Stream(ident['environment_seed'],ident['condition']=='changed',CFG)
        assert streams[sk].hash==ident['stream_hash'];state,tr,events,_=c.load_checkpoint(folder/'branch_start.npz')
        assert state['t']==100 and state['counts'][0,0]==100 and state['counts'].sum()==100 and len(events)==6 and state['mem_n'].tolist()==[32,0,0,0]
        prefixes.setdefault(key[:3],set()).add(sha(folder/'branch_start.npz'))
        assert row['resources']['committed_updates']==900 and row['resources']['parameters']==448
        records.append(dict(run_id=row['run_id'],identity=ident,summary_sha256=sha(folder/'summary.json'),file_hashes=row['file_hashes']))
    assert len(prefixes)==24 and all(len(x)==1 for x in prefixes.values())
    assert {k[:3] for k in keys}==set(__import__('itertools').product(PLAN['conditions'],PLAN['environments'],PLAN['initializations']))
    result=dict(compatible=True,previous_commit=PREVIOUS,baseline_source_hash=previous_lock['source_hash'],baseline_records=records,baseline_runs=96,shared_prefix_groups=24,baseline_runs_sha256=sha(old.BASE/'reporting/runs.jsonl'),prior_delivery_sha256=sha(old.HERE/'DELIVERY_MANIFEST.json'),final_evaluation_unchanged=True,controls_rerun=0)
    path=BASE/'baseline_compatibility.json'
    if path.exists():assert read(path)==result
    elif create:save(path,result)
    else:raise RuntimeError('Create compatibility manifest before lock')
    return result

def lock_design(create=False):
    compatibility(create);files={p:sha(ROOT/p) for p in SOURCES};result=json.loads(json.dumps(dict(plan=PLAN,source_files=files,source_hash=n.digest(files)),sort_keys=True));path=BASE/'design_lock.json'
    if path.exists():assert read(path)==result,'Source changed after lock'
    elif create:
        assert 'passed' in (BASE/'tests_new.txt').read_text() and 'failed' not in (BASE/'tests_new.txt').read_text()
        save(path,result);save(BASE/'lock_timestamp.json',dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),new_reporting_started=False))
        for name in files:
            dest=BASE/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    else:raise RuntimeError('Lock first')
    return result

def identity_for(parent,source):
    return dict(parent['identity'],arm=ARM,version=VERSION,source_hash=source,assessment_size=BATCH,parent_run_id=parent['run_id'])

def work(job):
    parent,source=job;identity=identity_for(parent,source);run_id=n.digest(identity)[:20];folder=BASE/'reporting/runs'/run_id;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'summary.json').exists():
        result=read(folder/'summary.json');assert result['identity']==identity;old.validate(result,folder);return result
    cpu=time.process_time();wall=time.perf_counter();soft,hard=resource.getrlimit(resource.RLIMIT_CPU);resource.setrlimit(resource.RLIMIT_CPU,(math.ceil(cpu+PLAN['reserve_per_run']),hard))
    parent_folder=old.BASE/'reporting/runs'/parent['run_id'];old.validate(parent,parent_folder);prefix=parent_folder/'branch_start.npz';start=folder/'branch_start.npz'
    if start.exists():assert sha(start)==sha(prefix)
    else:shutil.copyfile(prefix,start)
    fork=read(parent_folder/'fork.json');tape_path=old.BASE/fork['tape_path'];assert sha(tape_path)==fork['tape_sha256']
    save(folder/'fork.json',dict(parent_run_id=parent['run_id'],prefix_path=str(prefix.relative_to(ROOT)),prefix_sha256=sha(prefix),tape_path=str(tape_path.relative_to(ROOT)),tape_sha256=sha(tape_path),next_random_index=100,source_hash=source))
    stream=n.Stream(identity['environment_seed'],identity['condition']=='changed',CFG);assert stream.hash==identity['stream_hash'];ps,pt,pe,_=c.load_checkpoint(start)
    state,tr,ev=simulate(stream,identity['initialization_seed'],(ps,pt,pe),checkpoint=folder/'checkpoint.npz',identity=identity)
    assert state['t']==900 and state['counts'].sum()==900 and len(ev)==54 and all(np.isfinite(x).all() for x in tr.values()) and tr['candidate_commit_error'].max()==0
    np.savez_compressed(folder/'trace.npz',**tr);save(folder/'events.json',ev)
    native=tr['native_costs'].sum(axis=0);observer=tr['observer_costs'].sum(axis=0);extra=int(tr['privileged_examples'].sum())
    assert extra==742400 and native[2]==1700 and native[1]==3012800
    resources=dict(parameters=448,parameter_bytes=3584,persistent_numeric_bytes=sum(x.nbytes for x in state.values() if isinstance(x,np.ndarray)),memory_data_bytes=13312,memory_metadata_bytes=1056,memory_example_allowance=128,ordinary_gradient_observations=14400,ordinary_assessment_observations=14400,additional_privileged_observations=extra,total_observed_examples=28800+extra,additional_observation_bytes=extra*13*8,maximum_privileged_batch_bytes=4*BATCH*13*8,conceptual_committed_updates=900,new_committed_updates=800,reused_prefix_updates=100,replay_gradient_updates=0,native_cpu_seconds=float(tr['native_cpu'].sum()),sampler_cpu_seconds=float(tr['sampler_cpu'].sum()),native_plus_sampler_cpu_seconds=float(tr['native_cpu'].sum()+tr['sampler_cpu'].sum()),executed_native_plus_sampler_cpu_seconds=float(tr['native_cpu'][100:].sum()+tr['sampler_cpu'].sum()),observer_round_cpu_seconds=float(tr['observer_cpu'].sum()),conceptual_evaluation_forward_examples=54*5*256*2,executed_evaluation_forward_examples=48*5*256*2,conceptual_evaluation_gradients=54*4*2,executed_evaluation_gradients=48*4*2,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),**{'native_'+k:int(x) for k,x in zip(c.COSTS,native)},**{'observer_'+k:int(x) for k,x in zip(c.COSTS,observer)})
    result=dict(run_id=run_id,identity=identity,family=stream.family.tolist(),metrics=c.summarize(stream,tr,ev),resources=resources,worker_cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-wall,file_hashes={name:sha(folder/name) for name in ('trace.npz','events.json','checkpoint.npz','branch_start.npz','fork.json')})
    save(folder/'summary.json',result);return result

def execute(lock):
    out=BASE/'reporting';out.mkdir(exist_ok=True);jobs=[(r,lock['source_hash']) for r in baseline_rows() if r['identity']['arm']=='utility'];assert len(jobs)==24
    if (out/'manifest.json').exists():
        result=read(out/'manifest.json');assert result['job_digest']==n.digest(jobs)
        for job in jobs:work(job)
        return result
    if not (out/'start_lock.json').exists():save(out/'start_lock.json',dict(design_sha256=sha(BASE/'design_lock.json'),compatibility_sha256=sha(BASE/'baseline_compatibility.json'),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),new_reporting_results_seen=False))
    ledgerpath=out/'budget_ledger.json';ledger=read(ledgerpath) if ledgerpath.exists() else dict(attempts=[])
    def charge():return PLAN['prior_charge']+sum(a.get('measured_cpu_seconds',a['reserved_cpu_seconds']) for a in ledger['attempts'])
    def complete(job):return (out/'runs'/n.digest(identity_for(*job))[:20]/'summary.json').exists()
    assert charge()+PLAN['reserve_per_run']*sum(not complete(j) for j in jobs)<PLAN['cpu_ceiling']
    rows=[];wall=time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for k in range(0,24,2):
            pair=jobs[k:k+2];cached=[complete(j) for j in pair];reservation=PLAN['reserve_per_run']*sum(not f for f in cached);assert charge()+reservation<7200
            attempt=dict(job_digest=n.digest(pair),reserved_cpu_seconds=reservation,status='dispatched');ledger['attempts'].append(attempt);save(ledgerpath,ledger)
            batch=list(pool.map(work,pair));rows.extend(batch);attempt.update(status='complete',measured_cpu_seconds=sum(r['worker_cpu_seconds'] for r,f in zip(batch,cached) if not f));save(ledgerpath,ledger)
            print(f'Privileged: {len(rows)}/24 new trajectories; charged cumulative CPU {charge():.3f}s',flush=True)
    (out/'runs.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows))
    result=dict(job_digest=n.digest(jobs),new_trajectories=24,reused_baselines=96,controls_rerun=0,new_committed_updates=19200,conceptual_updates=21600,worker_cpu_seconds=sum(a.get('measured_cpu_seconds',0) for a in ledger['attempts']),prior_charge=PLAN['prior_charge'],cumulative_charge=charge(),unresolved_reservations=sum(a['reserved_cpu_seconds'] for a in ledger['attempts'] if a['status']!='complete'),wall_seconds=time.perf_counter()-wall,workers=2,numerical_threads=1,python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),source_hash=lock['source_hash'])
    save(out/'manifest.json',result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['lock','report']);arg=parser.parse_args();lock=lock_design(arg.stage=='lock')
    print(json.dumps(dict(source_hash=lock['source_hash']) if arg.stage=='lock' else execute(lock),indent=2))

if __name__=='__main__':main()
