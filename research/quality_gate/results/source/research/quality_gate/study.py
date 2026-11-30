"""Locked CPU runner: shared-A prefix, four branches, 96 reporting trajectories."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import argparse
import concurrent.futures
from dataclasses import asdict
import json
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
import numpy as np
from .core import (n,ARMS,CFG,DELTA,VERSION,save,sha,load_checkpoint,family_metadata,tapes,
                   select_environments,NoiseProbes,simulate,summarize)

ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'research/quality_gate';BASE=HERE/'results'
PREVIOUS='51f759a5b5db2d8ec6be2298b0ec9a08e83f0bfb'
SOURCES=('research/quality_gate/core.py','research/quality_gate/study.py','research/quality_gate/math_check.py',
         'research/quality_gate/PROTOCOL.md','research/quality_gate/MATHEMATICS.md',
         'research/assignment_followup/core.py','research/neural_pilot/core.py','research/linear_pilot/core.py',
         'mechlab/engine.py','mechlab/envs.py','mechlab/learner.py','mechlab/__init__.py')
PLAN={'version':VERSION,'prior_commit':PREVIOUS,'config':asdict(CFG),'delta':DELTA,'arms':list(ARMS),
      'initializations':[4401,4402],'conditions':['unchanged','changed'],'prefix_updates':100,'forced_A_identity':0,
      'initial_matching_map':[0,1,0,1],'reporting_trajectories':96,'reporting_cells':24,
      'profile_environment':15001,'profile_initialization':4501,'workers':2,'cpu_budget_seconds':7200,
      'primary':'mse_primary','benefit_margin':.10,'noninferiority_margin':.05,'equivalence_margin':.05,
      'minimum_environments_benefiting':4,'protection_relative_tolerance':.10,'protection_absolute_tolerance':.01,
      'protected_metrics':['A_after_B','A_after_B_best','zero_shot_unchanged','zero_shot_unchanged_best',
                           'dormant_after_A','dormant_after_A_best'],
      'noise_replicas':2,'noise_batch_size':16,'shadow_diagnostic':'original-score winner alternative on actual gated overrides'}


def read(path):return json.loads(Path(path).read_text())
def canonical(value):return json.loads(json.dumps(value,sort_keys=True))


def lock_design(create=False):
    assert read(BASE/'mathematics/verification.json')['passed']
    files={p:sha(ROOT/p) for p in SOURCES}
    lock=canonical(dict(plan=PLAN,environments=select_environments(),source_files=files,source_hash=n.digest(files),
                        mathematical_verification_sha256=sha(BASE/'mathematics/verification.json'),
                        offline_decomposition_sha256=sha(BASE/'mathematics/saved_first_B_decomposition.csv')))
    target=BASE/'design_lock.json'
    if target.exists():assert read(target)==lock,'Scientific source/protocol changed after lock'
    elif create:
        old=read(ROOT/'research/neural_pilot/results/development/selections.json')['selected']['homogeneous']
        assert old['v4_derived']['lam']==CFG.lam and old['matching']['switch_cost']==CFG.switch_cost
        assert old['v4_derived']['lr']==CFG.lr
        save(target,lock);save(BASE/'lock_timestamp.json',dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),reporting_started=False))
        save(BASE/'environment_selection.json',lock['environments'])
        for name in files:
            destination=BASE/'source'/name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,destination)
    else:raise RuntimeError('Lock the protocol before executing the study')
    return lock


def validate(record,folder):
    for name,expected in record['file_hashes'].items():assert sha(folder/name)==expected,(folder,name)


def cell_identity(job):
    phase,env,init,condition,source=job
    return dict(phase=phase,environment_seed=env['seed'],initialization_seed=init,condition=condition,
                group=env['group'],source_hash=source)


def work(job):
    phase,env,init,condition,source=job;cell_id=cell_identity(job)
    cell=BASE/phase/'cells'/n.digest(cell_id)[:20];cell.mkdir(parents=True,exist_ok=True)
    if (cell/'summary.json').exists():
        saved=read(cell/'summary.json');assert saved['identity']==cell_id;validate(saved,cell)
        for row in saved['runs']:
            folder=BASE/phase/'runs'/row['run_id'];assert read(folder/'summary.json')==row;validate(row,folder)
        return saved
    begin=time.perf_counter();cpu_begin=time.process_time()
    stream=n.Stream(env['seed'],condition=='changed',CFG);noise=NoiseProbes(stream);tape=tapes(init,stream.T)
    tape_path=cell/'random_tapes.npz'
    if not tape_path.exists():np.savez_compressed(tape_path,**tape)
    else:
        with np.load(tape_path,allow_pickle=False) as z:
            for key in tape:np.testing.assert_array_equal(tape[key],z[key])
    prefix_path=cell/'shared_A.npz';prefix_meta=cell/'prefix.json'
    prefix_identity=canonical(dict(cell_id,role='shared_A',forced_learner=0,stream_hash=stream.hash,
                                   noise_probe_hash=noise.hash,tape_hash=sha(tape_path),config=asdict(CFG)))
    if prefix_meta.exists():
        prefix_record=read(prefix_meta);assert prefix_record['identity']==prefix_identity
        assert sha(prefix_path)==prefix_record['checkpoint_sha256']
        ps,pt,pe,pi=load_checkpoint(prefix_path);assert pi==prefix_identity
    else:
        wall=time.perf_counter();cpu=time.process_time()
        ps,pt,pe=simulate(stream,'original',init,CFG,noise=noise,checkpoint=prefix_path,identity=prefix_identity,stop_at=100)
        prefix_record=dict(identity=prefix_identity,checkpoint_sha256=sha(prefix_path),
                           cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-wall)
        save(prefix_meta,prefix_record)
    assert ps['t']==100 and np.all(pt['winner_id'][:100]==0)
    assert ps['counts'][0,0]==100 and ps['counts'][1].sum()==0
    rows=[]
    for arm in ARMS:
        identity=canonical(dict(cell_id,arm=arm,config=asdict(CFG),delta=DELTA,stream_hash=stream.hash,noise_probe_hash=noise.hash))
        run_id=n.digest(identity)[:20];folder=BASE/phase/'runs'/run_id;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').exists():
            record=read(folder/'summary.json');assert record['identity']==identity;validate(record,folder);rows.append(record);continue
        start_path=folder/'branch_start.npz'
        if start_path.exists():assert sha(start_path)==sha(prefix_path)
        else:shutil.copyfile(prefix_path,start_path)
        bs,bt,be,_=load_checkpoint(start_path)
        save(folder/'fork.json',dict(prefix_path=str(prefix_path.relative_to(BASE)),prefix_sha256=sha(prefix_path),
                                    tape_path=str(tape_path.relative_to(BASE)),tape_sha256=sha(tape_path),
                                    noise_probe_hash=noise.hash,next_random_index=100,initial_matching_map=[0,1,0,1]))
        wall=time.perf_counter();cpu=time.process_time()
        state,trace,events=simulate(stream,arm,init,CFG,start=(bs,bt,be),noise=noise,
                                    checkpoint=folder/'checkpoint.npz',identity=identity)
        tail_cpu=time.process_time()-cpu;tail_wall=time.perf_counter()-wall
        assert state['t']==900 and state['counts'].sum()==900 and state['theta'].size==448 and len(events)==54
        assert all(np.isfinite(v).all() for v in trace.values())
        if arm=='gated':assert trace['quality_shortfall'][100:].max()<=DELTA+1e-12
        np.savez_compressed(folder/'trace.npz',**trace);save(folder/'events.json',events)
        shadows=int(trace['shadow_applicable'].sum())
        costs=dict(parameters=448,parameter_bytes=state['theta'].nbytes,
                   persistent_numeric_bytes=sum(v.nbytes for v in state.values() if isinstance(v,np.ndarray)),
                   persistent_numeric_allowance=4000,trajectory_updates=900,tail_updates=800,gradient_examples=14400,
                   learning_pre_prediction_examples=28800,learning_quality_prediction_examples=14400,
                   learning_forward_multiplications=8985600,learning_backward_multiplications_proxy=3225600,
                   evaluation_learner_examples=54*5*256*2,diagnostic_gradient_examples=54*4*32*2,
                   diagnostic_before_after_examples=900*2*5*32*2,noise_diagnostic_examples=900*2*16*2,
                   shadow_gradient_updates=shadows,shadow_gradient_examples=shadows*16,
                   shadow_gradient_forward_examples=shadows*16,shadow_probe_forward_examples=shadows*5*32*2,
                   shared_prefix_cpu_seconds=prefix_record['cpu_seconds'],shared_prefix_wall_seconds=prefix_record['wall_seconds'],
                   tail_cpu_seconds=tail_cpu,tail_wall_seconds=tail_wall,
                   amortized_compute_cpu_seconds=tail_cpu+prefix_record['cpu_seconds']/4,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024))
        assert costs['persistent_numeric_bytes']<=4000
        record=dict(run_id=run_id,identity=identity,family=stream.family.tolist(),metrics=summarize(stream,trace,events),
                    resources=costs,file_hashes={p:sha(folder/p) for p in ('trace.npz','events.json','checkpoint.npz','branch_start.npz','fork.json')})
        save(folder/'summary.json',record);rows.append(record)
    result=dict(identity=cell_id,runs=rows,worker_cpu_seconds=time.process_time()-cpu_begin,
                wall_seconds=time.perf_counter()-begin,unique_gradient_updates=3300,
                file_hashes={p.name:sha(p) for p in cell.iterdir() if p.is_file() and p.name!='summary.json'})
    save(cell/'summary.json',result);return result


def execute(jobs,phase,spent,upper):
    directory=BASE/phase;directory.mkdir(parents=True,exist_ok=True);manifest_path=directory/'manifest.json'
    if manifest_path.exists():
        result=read(manifest_path);assert result['job_digest']==n.digest(jobs)
        for job in jobs:work(job)
        return result
    ledger_path=directory/'budget_ledger.json';ledger=read(ledger_path) if ledger_path.exists() else {'attempts':[]}
    def charge():return sum(a.get('measured_cpu_seconds',a['reserved_cpu_seconds']) for a in ledger['attempts'])
    def complete(job):return (directory/'cells'/n.digest(cell_identity(job))[:20]/'summary.json').exists()
    assert spent+charge()+sum(not complete(job) for job in jobs)*upper<7200,'CPU reservation exceeds ceiling'
    start=time.perf_counter();cells=[];used=spent+charge()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for offset in range(0,len(jobs),2):
            pair=jobs[offset:offset+2];cached=[complete(job) for job in pair]
            reservation=sum(not flag for flag in cached)*upper
            assert used+reservation<7200,'CPU budget stop'
            attempt=dict(job_digest=n.digest(pair),reserved_cpu_seconds=reservation,status='dispatched')
            ledger['attempts'].append(attempt);save(ledger_path,ledger)
            batch=list(pool.map(work,pair));cells.extend(batch)
            attempt.update(status='complete',measured_cpu_seconds=sum(c['worker_cpu_seconds'] for c,flag in zip(batch,cached) if not flag))
            save(ledger_path,ledger);used=spent+charge()
            print(f'{phase}: {len(cells)}/{len(jobs)} cells, {4*len(cells)} trajectories, CPU charged {used:.2f}s',flush=True)
    rows=[row for cell in cells for row in cell['runs']]
    (directory/'runs.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows))
    result=dict(phase=phase,job_digest=n.digest(jobs),cells=len(cells),trajectories=len(rows),
                actual_phase_worker_cpu_seconds=sum(a.get('measured_cpu_seconds',0) for a in ledger['attempts']),
                unresolved_reservation_seconds=sum(a['reserved_cpu_seconds'] for a in ledger['attempts'] if a['status']!='complete'),
                cumulative_experiment_cpu_seconds=used,wall_seconds=time.perf_counter()-start,workers=2,numerical_threads=1,
                unique_gradient_updates=sum(c['unique_gradient_updates'] for c in cells),conceptual_trajectory_updates=len(rows)*900,
                shadow_assessment_updates=sum(r['resources']['shadow_gradient_updates'] for r in rows),
                worst_cell_cpu_seconds=max(c['worker_cpu_seconds'] for c in cells),python=platform.python_version(),
                numpy=np.__version__,platform=platform.platform(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    save(manifest_path,result);return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['lock','profile','report']);args=parser.parse_args()
    lock=lock_design(args.stage=='lock')
    if args.stage=='lock':
        print(json.dumps(dict(source_hash=lock['source_hash'],environments=lock['environments']['environments']),indent=2));return
    if args.stage=='profile':
        family,group=family_metadata(15001);env=dict(seed=15001,family=family,group=group)
        jobs=[('profile',env,4501,c,lock['source_hash']) for c in PLAN['conditions']]
        result=execute(jobs,'profile',0,180)
        projection=result['cumulative_experiment_cpu_seconds']+4*result['worst_cell_cpu_seconds']*24
        save(BASE/'profile/projection.json',dict(projected_cpu_seconds=projection,ceiling=7200,passed=projection<7200))
        print(json.dumps(dict(projected_cpu_seconds=projection,passed=projection<7200)));return
    profile=read(BASE/'profile/manifest.json');assert read(BASE/'profile/projection.json')['passed']
    jobs=[('reporting',env,init,condition,lock['source_hash']) for env in lock['environments']['environments']
          for init in PLAN['initializations'] for condition in PLAN['conditions']]
    if not (BASE/'reporting/start_lock.json').exists():
        save(BASE/'reporting/start_lock.json',dict(design_sha256=sha(BASE/'design_lock.json'),
                                                  time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),reporting_results_seen=False))
    print(json.dumps(execute(jobs,'reporting',profile['cumulative_experiment_cpu_seconds'],4*profile['worst_cell_cpu_seconds']),indent=2))


if __name__=='__main__':main()
