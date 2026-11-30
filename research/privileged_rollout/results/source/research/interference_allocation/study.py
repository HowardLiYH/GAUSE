"""Locked preflight and 96-trajectory study, with explicit native/observer costs."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[name]='1'
import argparse
import concurrent.futures
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
import numpy as np
from .core import n,ARMS,CFG,CAPACITY,VERSION,COSTS,save,sha,load_checkpoint,family_metadata,tapes,select_environments,simulate,summarize

ROOT=Path(__file__).resolve().parents[2];HERE=ROOT/'research/interference_allocation';BASE=HERE/'results'
PREVIOUS='a8f4a1d2c38745b6b438d381f21f837fd8c3e2ae'
SOURCES=('research/interference_allocation/core.py','research/interference_allocation/study.py',
         'research/interference_allocation/PROTOCOL.md','research/interference_allocation/MATHEMATICS.md',
         'research/interference_allocation/LITERATURE.md','research/interference_allocation/tests/test_allocation.py',
         'research/assignment_followup/core.py','research/neural_pilot/core.py','research/linear_pilot/core.py',
         'mechlab/engine.py','mechlab/envs.py','mechlab/learner.py','mechlab/__init__.py')
PLAN=dict(version=VERSION,prior_commit=PREVIOUS,config=asdict(CFG),arms=list(ARMS),damage_coefficient=1,
          memory_capacity_per_task=32,memory_source='assessment batches only; append after commit',
          initializations=[4601,4602],conditions=['unchanged','changed'],prefix_updates=100,forced_A_identity=0,
          initial_matching_map=[0,1,0,1],reporting_trajectories=96,reporting_cells=24,
          preflight_environment=17001,preflight_initialization=4701,workers=2,cpu_budget_seconds=7200,
          primary='mse_primary',benefit_margin=.10,noninferiority_margin=.05,equivalence_margin=.05,
          minimum_environments_benefiting=4,protection_relative_tolerance=.10,protection_absolute_tolerance=.01,
          protected_metrics=['A_after_B','A_after_B_best','zero_shot_unchanged','zero_shot_unchanged_best','dormant_after_A','dormant_after_A_best'],
          harmful_threshold=1e-8,preflight_minimum_candidate_decisions=100,aborted_preflight_cpu_reserve=370.189827)


def read(path):return json.loads(Path(path).read_text())
def canonical(value):return json.loads(json.dumps(value,sort_keys=True))


def lock_design(create=False):
    files={p:sha(ROOT/p) for p in SOURCES}
    lock=canonical(dict(plan=PLAN,environments=select_environments(),source_files=files,source_hash=n.digest(files)))
    target=BASE/'design_lock.json'
    if target.exists():assert read(target)==lock,'Scientific source/protocol changed after lock'
    elif create:
        assert 'passed' in (BASE/'tests_new.txt').read_text() and 'failed' not in (BASE/'tests_new.txt').read_text()
        save(target,lock);save(BASE/'lock_timestamp.json',dict(time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),reporting_started=False))
        save(BASE/'environment_selection.json',lock['environments'])
        for name in files:
            dest=BASE/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    else:raise RuntimeError('Lock design first')
    return lock


def validate(record,folder):
    for name,expected in record['file_hashes'].items():assert sha(folder/name)==expected,(folder,name)


def cell_identity(job):
    phase,env,init,condition,source=job
    return dict(phase=phase,environment_seed=env['seed'],initialization_seed=init,condition=condition,group=env['group'],source_hash=source)


def work(job):
    phase,env,init,condition,source=job;cid=cell_identity(job);cell=BASE/phase/'cells'/n.digest(cid)[:20];cell.mkdir(parents=True,exist_ok=True)
    if (cell/'summary.json').exists():
        result=read(cell/'summary.json');assert result['identity']==cid;validate(result,cell)
        for row in result['runs']:validate(row,BASE/phase/'runs'/row['run_id'])
        return result
    begin=time.perf_counter();cpu_begin=time.process_time()
    upper=180 if phase=='preflight' else 4*read(BASE/'preflight/manifest.json')['worst_cell_cpu_seconds']
    # Preserve hard limit; raise the soft absolute CPU limit for each reused pool worker.
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU);resource.setrlimit(resource.RLIMIT_CPU,(math.ceil(cpu_begin+upper),hard))
    stream=n.Stream(env['seed'],condition=='changed',CFG);tape=tapes(init,stream.T);tape_path=cell/'random_tapes.npz'
    if not tape_path.exists():np.savez_compressed(tape_path,**tape)
    else:
        with np.load(tape_path,allow_pickle=False) as z:
            for k in tape:np.testing.assert_array_equal(tape[k],z[k])
    prefix_path=cell/'shared_A.npz';meta_path=cell/'prefix.json'
    pid=canonical(dict(cid,role='shared_A',forced_learner=0,stream_hash=stream.hash,tape_hash=sha(tape_path),config=asdict(CFG)))
    if meta_path.exists():
        prefix_record=read(meta_path);assert prefix_record['identity']==pid and sha(prefix_path)==prefix_record['checkpoint_sha256']
        ps,pt,pe,pi=load_checkpoint(prefix_path);assert pi==pid
    else:
        wall=time.perf_counter();cpu=time.process_time()
        ps,pt,pe=simulate(stream,'matching',init,CFG,checkpoint=prefix_path,identity=pid,stop_at=100)
        prefix_record=dict(identity=pid,checkpoint_sha256=sha(prefix_path),cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-wall)
        save(meta_path,prefix_record)
    assert ps['t']==100 and np.all(pt['winner_id'][:100]==0) and ps['mem_n'].tolist()==[32,0,0,0]
    rows=[]
    for arm in ARMS:
        identity=canonical(dict(cid,arm=arm,config=asdict(CFG),stream_hash=stream.hash,damage_coefficient=1,memory_capacity=32))
        run_id=n.digest(identity)[:20];folder=BASE/phase/'runs'/run_id;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'summary.json').exists():
            row=read(folder/'summary.json');assert row['identity']==identity;validate(row,folder);rows.append(row);continue
        start=folder/'branch_start.npz'
        if start.exists():assert sha(start)==sha(prefix_path)
        else:shutil.copyfile(prefix_path,start)
        bs,bt,be,_=load_checkpoint(start)
        save(folder/'fork.json',dict(prefix_path=str(prefix_path.relative_to(BASE)),prefix_sha256=sha(prefix_path),
              tape_path=str(tape_path.relative_to(BASE)),tape_sha256=sha(tape_path),next_random_index=100,initial_matching_map=[0,1,0,1]))
        wall=time.perf_counter();cpu=time.process_time()
        state,tr,events=simulate(stream,arm,init,CFG,start=(bs,bt,be),checkpoint=folder/'checkpoint.npz',identity=identity)
        tail_cpu=time.process_time()-cpu;tail_wall=time.perf_counter()-wall
        assert state['t']==900 and state['counts'].sum()==900 and state['theta'].size==448 and len(events)==54
        assert all(np.isfinite(v).all() for v in tr.values()) and tr['candidate_commit_error'].max()<=1e-12
        np.savez_compressed(folder/'trace.npz',**tr);save(folder/'events.json',events)
        native=tr['native_costs'].sum(axis=0);observer=tr['observer_costs'].sum(axis=0)
        expected=100+800*(2 if arm in ('gain','utility') else 1);assert native[2]==expected and native[2]+observer[2]==1800
        costs=dict(parameters=448,parameter_bytes=state['theta'].nbytes,
                   persistent_numeric_bytes=sum(v.nbytes for v in state.values() if isinstance(v,np.ndarray)),
                   memory_data_bytes=state['mem_z'].nbytes+state['mem_y'].nbytes,
                   memory_metadata_bytes=state['mem_n'].nbytes+state['mem_t'].nbytes,memory_example_allowance=128,
                   gradient_observations=14400,assessment_observations=14400,total_observed_examples=28800,
                   committed_updates=900,committed_gradient_examples=14400,replay_gradient_updates=0,
                   native_cpu_seconds=float(tr['native_cpu'].sum()),observer_round_cpu_seconds=float(tr['observer_cpu'].sum()),
                   evaluation_forward_examples=54*5*CFG.eval_size*2,evaluation_gradient_examples=54*4*CFG.diag_size*2,
                   evaluation_gradients=54*4*2,native_forward_multiplications_proxy=int(native[1]*208),
                   native_backward_multiplications_proxy=int(native[3]*224),
                   shared_prefix_cpu_seconds=prefix_record['cpu_seconds'],tail_cpu_seconds=tail_cpu,tail_wall_seconds=tail_wall,
                   amortized_compute_cpu_seconds=tail_cpu+prefix_record['cpu_seconds']/4,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
                   **{'native_'+k:int(v) for k,v in zip(COSTS,native)},**{'observer_'+k:int(v) for k,v in zip(COSTS,observer)})
        row=dict(run_id=run_id,identity=identity,family=stream.family.tolist(),metrics=summarize(stream,tr,events),resources=costs,
                 file_hashes={f:sha(folder/f) for f in ('trace.npz','events.json','checkpoint.npz','branch_start.npz','fork.json')})
        save(folder/'summary.json',row);rows.append(row)
    result=dict(identity=cid,runs=rows,worker_cpu_seconds=time.process_time()-cpu_begin,wall_seconds=time.perf_counter()-begin,
                unique_gradient_updates=3300,file_hashes={p.name:sha(p) for p in cell.iterdir() if p.is_file() and p.name!='summary.json'})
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
                observer_candidate_gradients=sum(r['resources']['observer_gradients'] for r in rows),
                worst_cell_cpu_seconds=max(c['worker_cpu_seconds'] for c in cells),python=platform.python_version(),
                numpy=np.__version__,platform=platform.platform(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    save(manifest_path,result);return result


def assess_preflight(manifest):
    rows=[json.loads(x) for x in (BASE/'preflight/runs.jsonl').read_text().splitlines()];est=[];ref=[];gain=[];rgain=[];error=[]
    for row in rows:
        with np.load(BASE/'preflight/runs'/row['run_id']/'trace.npz',allow_pickle=False) as tr:
            error.append(float(tr['candidate_commit_error'].max()))
            if row['identity']['arm'] in ('gain','utility'):
                est.extend(tr['estimated_damage'][100:].ravel());ref.extend(tr['reference_damage'][100:].ravel())
                gain.extend(tr['estimated_gain'][100:].ravel());rgain.extend(tr['reference_gain'][100:].ravel())
    e=np.array(est);r=np.array(ref);g=np.array(gain);q=np.array(rgain)
    projection=manifest['cumulative_experiment_cpu_seconds']+4*manifest['worst_cell_cpu_seconds']*24
    checks=dict(eight_complete_trajectories=len(rows)==8,candidate_commit_exact=max(error)<=1e-12,
                sufficient_comparisons=len(e)>=100,finite=all(np.isfinite(x).all() for x in (e,r,g,q)),
                nonconstant_estimated_damage=e.std()>1e-12,nonconstant_reference_damage=r.std()>1e-12,
                nonconstant_estimated_gain=g.std()>1e-12,nonconstant_reference_gain=q.std()>1e-12,
                harmful_and_nonharmful_reference=bool((r>1e-8).any() and (r<=1e-8).any()),budget_projection=projection<7200)
    checks={k:bool(v) for k,v in checks.items()}
    result=dict(passed=all(checks.values()),checks=checks,candidate_observations=len(e),
                damage_pearson=float(np.corrcoef(e,r)[0,1]),damage_mae=float(np.abs(e-r).mean()),
                gain_mae=float(np.abs(g-q).mean()),maximum_commit_error=max(error),projected_cpu_seconds=projection,
                note='Technical comparability preflight. Correlation magnitude/sign and estimation accuracy do not select settings or tune the method.')
    save(BASE/'preflight/assessment.json',result);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['lock','preflight','report']);args=p.parse_args();lock=lock_design(args.stage=='lock')
    if args.stage=='lock':print(json.dumps(dict(source_hash=lock['source_hash'],environments=lock['environments']['environments']),indent=2));return
    if args.stage=='preflight':
        family,group=family_metadata(17001);env=dict(seed=17001,family=family,group=group)
        jobs=[('preflight',env,4701,c,lock['source_hash']) for c in PLAN['conditions']]
        result=execute(jobs,'preflight',PLAN['aborted_preflight_cpu_reserve'],180);print(json.dumps(assess_preflight(result),indent=2));return
    pre=read(BASE/'preflight/manifest.json');assert read(BASE/'preflight/assessment.json')['passed'],'Preflight gate not passed'
    jobs=[('reporting',e,i,c,lock['source_hash']) for e in lock['environments']['environments'] for i in PLAN['initializations'] for c in PLAN['conditions']]
    if not (BASE/'reporting/start_lock.json').exists():save(BASE/'reporting/start_lock.json',dict(design_sha256=sha(BASE/'design_lock.json'),
        preflight_sha256=sha(BASE/'preflight/assessment.json'),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),reporting_results_seen=False))
    print(json.dumps(execute(jobs,'reporting',pre['cumulative_experiment_cpu_seconds'],4*pre['worst_cell_cpu_seconds']),indent=2))


if __name__=='__main__':main()
