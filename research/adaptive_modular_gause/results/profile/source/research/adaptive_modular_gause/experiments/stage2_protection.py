"""Profile, preflight, lock and report; all dispatches are charged to one ledger."""
import os
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
import argparse
import concurrent.futures
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import resource
import shutil
import signal
import subprocess
import sys
import time
import numpy as np
from research.assignment_followup.core import save, sha, family_metadata, load_checkpoint
from research.adaptive_modular_gause.core import engine as e, diagnostics, resources

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT/'research/adaptive_modular_gause'
BASE = HERE/'results'
CEILING = 7200.
PLAN = dict(version=e.VERSION, prior_commit='414b6dd330ba88cf34ea287bce260d07f66ba69c',
            config=asdict(e.CFG), systems=list(e.SYSTEMS), rules=list(e.RULES),
            reporting_initializations=[6401, 6402], development_initialization=4401,
            development_seeds=[14001, 14002, 14004], conditions=['unchanged', 'changed'],
            reporting_seed_range=[26001, 26100], reporting_trajectories=288,
            prefix_updates=100, forced_identity=0, initial_owner=list(e.n.FIRST_FIT),
            protection_window=50, memory_per_task=32, history_batch=16, replay_current_weight=.5,
            delta=e.DELTA, workers=2, numerical_threads=1, cpu_ceiling_seconds=CEILING,
            observer_schedule='t%10==0 or within-visit update in {1,5,20,50,100}',
            primary='mse_primary', benefit_margin=.10, minimum_benefiting_environments=4,
            retention_absolute_tolerance=.01, retention_relative_tolerance=.10,
            protected_metrics=['A_after_B','A_after_B_best','zero_shot_unchanged','zero_shot_unchanged_best',
                               'dormant_after_A','dormant_after_A_best'],
            primary_contrast_family_size=54, interaction_family_size=8,
            inference='paired environment Student t intervals; two-sided Holm within locked families',
            retention_led_success_enabled=False)


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True))


def select_environments():
    groups = {g: [] for g in ('0011', '0101', '0110')}
    inspected = []
    audit = read(HERE/'configs/seed_audit.json')
    used = set(audit['previous_seed_values'])
    assert not used.intersection(range(26001, 26101))
    for seed in range(26001, 26101):
        family, group = family_metadata(seed)
        selected = len(groups[group]) < 2
        row = dict(seed=seed, family=family, group=group, selected=selected)
        inspected.append(row)
        if selected:
            groups[group].append(row)
        if all(len(v) == 2 for v in groups.values()):
            break
    assert all(len(v) == 2 for v in groups.values())
    return dict(procedure='Ascending 26001..26100, first two per metadata-only unlabeled pairing; no fitted outcomes',
                inspected=inspected, environments=sorted(sum(groups.values(), []), key=lambda x: x['seed']))


def source_files():
    files = list((HERE/'core').glob('*.py')) + list((HERE/'experiments').glob('*.py')) + list((HERE/'tests').glob('*.py'))
    files += [HERE/name for name in ('PROTOCOL.md','MATHEMATICS.md','DESIGN_REVIEW.md','USER_RESEARCH_PLAN.md')]
    files += [HERE/'configs'/name for name in ('development.json','reporting.json','seed_audit.json')]
    files += [ROOT/name for name in ('research/neural_pilot/core.py','research/quality_gate/core.py',
              'research/assignment_followup/core.py','research/linear_pilot/core.py','mechlab/engine.py',
              'mechlab/envs.py','mechlab/learner.py','mechlab/__init__.py')]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(files))}


def snapshot(phase):
    files = source_files()
    value = canonical(dict(plan=PLAN, files=files, source_hash=e.n.digest(files)))
    folder = BASE/phase/'source'
    if (BASE/phase/'source_lock.json').exists():
        assert read(BASE/phase/'source_lock.json') == value, 'Source changed: archive this attempt before retrying'
    else:
        save(BASE/phase/'source_lock.json', value)
        for name in files:
            target = folder/name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, target)
    return value


def charged():
    return sum(a.get('measured_cpu_seconds', a['reserved_cpu_seconds']) for a in read(BASE/'budget_ledger.json')['attempts'])


def add_attempt(record):
    ledger = read(BASE/'budget_ledger.json')
    ledger['attempts'].append(record)
    save(BASE/'budget_ledger.json', ledger)
    return len(ledger['attempts'])-1


def finish_attempt(index, **values):
    ledger = read(BASE/'budget_ledger.json')
    ledger['attempts'][index].update(values)
    save(BASE/'budget_ledger.json', ledger)


def validate_artifacts(row, folder):
    for name, expected in row['file_hashes'].items():
        assert sha(folder/name) == expected, (folder, name)


def work(job):
    # The reserved bound is also a per-process CPU timer. Unknown interrupted
    # consumption keeps its reservation; it is never treated as free work.
    started = time.process_time(); wall = time.perf_counter()
    def exhausted(signum, frame):
        raise TimeoutError('Per-cell CPU reservation exhausted')
    signal.signal(signal.SIGPROF, exhausted)
    signal.setitimer(signal.ITIMER_PROF, max(1., job['reservation']-1.))
    identity = {k:v for k,v in job.items() if k != 'reservation'}
    cell = BASE/job['phase']/'cells'/e.n.digest(identity)[:20]
    cell.mkdir(parents=True, exist_ok=True)
    if (cell/'summary.json').exists():
        raise RuntimeError('Cell already exists: verify it instead of silently charging a rerun')
    stream = e.n.Stream(job['environment']['seed'], job['condition']=='changed', e.CFG)
    tape = e.tapes(job['initialization'], stream.T)
    np.savez_compressed(cell/'random_tapes.npz', **tape)
    prefixes = {}
    prefix_costs = {}
    for group, system in [('population','original'), ('monolith','monolith')]:
        begin = time.process_time()
        prefixes[group] = e.simulate(stream, system, 'sgd', job['initialization'], tape=tape, stop_at=100)
        prefix_costs[group] = time.process_time()-begin
        e.n.checkpoint_save(cell/f'{group}_prefix.npz', *prefixes[group], dict(identity, role=group))
    rows = []
    for system in e.SYSTEMS:
        group = 'monolith' if system == 'monolith' else 'population'
        prefix = prefixes[group]
        for rule in e.RULES:
            run_identity = canonical(dict(identity, system=system, rule=rule, stream_hash=stream.hash))
            run_id = e.n.digest(run_identity)[:20]
            folder = BASE/job['phase']/'runs'/run_id
            folder.mkdir(parents=True, exist_ok=True)
            if (folder/'checkpoint.npz').exists():
                raise RuntimeError('Partial prior cell found: preserve it and charge/review before retrying')
            begin = time.process_time(); begin_wall = time.perf_counter()
            state, trace, events = e.simulate(stream, system, rule, job['initialization'], start=prefix, tape=tape,
                    checkpoint=folder/'checkpoint.npz', identity=run_identity)
            tail_cpu = time.process_time()-begin
            assert state['t'] == 900 and state['counts'].sum() == 900 and state['theta'].size == 448
            assert len(events) == 54
            assert all(np.isfinite(v).all() for v in trace.values())
            for key in trace:
                np.testing.assert_array_equal(trace[key][:100], prefix[1][key][:100])
            costs = resources.summary(state)
            costs.update(tail_cpu_seconds=tail_cpu, tail_wall_seconds=time.perf_counter()-begin_wall,
                         prefix_cpu_seconds=prefix_costs[group],
                         amortized_simulation_cpu_seconds=tail_cpu+prefix_costs[group]/(3 if group=='monolith' else 9),
                         peak_worker_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024),
                         exogenous_tape_numeric_bytes=sum(v.nbytes for v in tape.values()),
                         observer_trace_numeric_bytes=sum(v.nbytes for v in trace.values()))
            row = dict(run_id=run_id, identity=run_identity, metrics=diagnostics.summarize(stream, trace, events),
                       resources=costs, prefix_path=str((cell/f'{group}_prefix.npz').relative_to(BASE)),
                       prefix_sha256=sha(cell/f'{group}_prefix.npz'),
                       file_hashes={'checkpoint.npz':sha(folder/'checkpoint.npz')})
            save(folder/'summary.json', row)
            rows.append(row)
    result = dict(identity=identity, runs=rows, worker_cpu_seconds=time.process_time()-started,
                  wall_seconds=time.perf_counter()-wall, unique_commits=9800,
                  file_hashes={p.name:sha(p) for p in cell.iterdir() if p.is_file()})
    save(cell/'summary.json', result)
    signal.setitimer(signal.ITIMER_PROF, 0)
    return result


def execute(jobs, phase):
    if (BASE/phase/'manifest.json').exists():
        raise RuntimeError('Completed phase exists; use verify, do not repeat the experiment')
    reserve = sum(j['reservation'] for j in jobs)
    assert charged()+reserve < CEILING, 'Conservative dispatch budget exceeds ceiling'
    main_start = time.process_time(); cells=[]
    main_index = add_attempt(dict(phase=phase+'_coordinator', reserved_cpu_seconds=10., status='dispatched'))
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for offset in range(0,len(jobs),2):
            futures=[]
            for job in jobs[offset:offset+2]:
                assert charged()+job['reservation'] < CEILING
                index=add_attempt(dict(phase=phase, identity=job, reserved_cpu_seconds=job['reservation'],status='dispatched'))
                futures.append((index,pool.submit(work,job)))
            errors=[]
            for index, future in futures:
                try:
                    result=future.result();cells.append(result)
                    finish_attempt(index,status='complete',measured_cpu_seconds=result['worker_cpu_seconds'])
                except Exception as error:
                    finish_attempt(index,status='failed_reserved',error=repr(error));errors.append(error)
            print(f'{phase}: {len(cells)}/{len(jobs)} cells, {12*len(cells)} trajectories; CPU charged {charged():.2f}s',flush=True)
            if errors:
                finish_attempt(main_index,status='complete',measured_cpu_seconds=time.process_time()-main_start)
                raise RuntimeError('Experiment stopped; failed computation remains reserved') from errors[0]
    finish_attempt(main_index,status='complete',measured_cpu_seconds=time.process_time()-main_start)
    rows=[row for cell in cells for row in cell['runs']]
    (BASE/phase/'runs.jsonl').write_text(''.join(json.dumps(row,sort_keys=True,allow_nan=False)+'\n' for row in rows))
    result=dict(phase=phase,cells=len(cells),trajectories=len(rows),worst_cell_cpu_seconds=max(c['worker_cpu_seconds'] for c in cells),
                phase_worker_cpu_seconds=sum(c['worker_cpu_seconds'] for c in cells),total_charged_cpu_seconds=charged(),
                unique_commits=9800*len(cells),conceptual_commits=900*len(rows),workers=2,numerical_threads=1,
                source_hash=jobs[0]['source_hash'],python=platform.python_version(),numpy=np.__version__,
                platform=platform.platform(),finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    save(BASE/phase/'manifest.json',result)
    return result


def check_preflight(phase):
    rows=[json.loads(line) for line in (BASE/phase/'runs.jsonl').read_text().splitlines()]
    for row in rows:
        c=row['resources']
        assert c['commits']==900 and c['current_gradient_examples']==14400 and c['model_parameters']==448
        assert c['history_gradient_examples']==16*c['history_gradient_calls']
        assert c['replay_stored_examples']==128 and c['persistent_numeric_bytes']<65536
        if row['identity']['rule']=='sgd': assert c['history_gradient_calls']==0
        if row['identity']['system']=='monolith' and row['identity']['rule']!='sgd':
            assert c['history_gradient_calls']==800
    manifest=read(BASE/phase/'manifest.json')
    upper=math.ceil(max(10.,4*manifest['worst_cell_cpu_seconds']))
    projected=charged()+24*upper+120 # verification and coordinator headroom
    conflicts={system:sum(r['metrics']['protection_activation_rate'] for r in rows if
                         r['identity']['system']==system and r['identity']['rule']=='agem') for system in e.SYSTEMS}
    result=dict(passed=projected<CEILING,resource_checks_passed=True,reporting_cell_reservation=upper,
                projected_total_cpu_seconds=projected,ceiling_seconds=CEILING,
                summed_agem_activation_rates=conflicts,parameter_tuning=False)
    save(BASE/phase/'preflight_checks.json',result)
    return result


def lock_design():
    check=read(BASE/'preflight/preflight_checks.json')
    assert check['passed']
    source=source_files()
    assert read(BASE/'preflight/source_lock.json')['files']==source, 'Scientific source changed after preflight'
    assert read(HERE/'configs/reporting.json')['selection']==select_environments()
    assert read(BASE/'verification/test_status.json')['passed']
    lock=canonical(dict(plan=PLAN,files=source,source_hash=e.n.digest(source),
                        selection=select_environments(),preflight_sha256=sha(BASE/'preflight/preflight_checks.json'),
                        test_status_sha256=sha(BASE/'verification/test_status.json')))
    path=HERE/'configs/protocol_lock.json'
    assert not path.exists(), 'Protocol already locked'
    assert not (BASE/'reporting').exists(), 'Reporting must not precede lock'
    save(path,lock);save(HERE/'configs/source_lock.json',dict(files=source,source_hash=lock['source_hash']))
    save(HERE/'configs/lock_timestamp.json',dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                                               reporting_started=False,reporting_outcomes_seen=False))
    return lock


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['profile','preflight','lock','report'])
    args=parser.parse_args()
    if args.stage=='lock':
        print(json.dumps(lock_design(),indent=2)[:1000]);return
    if args.stage in ('profile','preflight'):
        source=snapshot(args.stage)
        seeds=[14001] if args.stage=='profile' else PLAN['development_seeds']
        conditions=['unchanged'] if args.stage=='profile' else PLAN['conditions']
        reservation=180 if args.stage=='profile' else math.ceil(max(20,4*read(BASE/'profile/manifest.json')['worst_cell_cpu_seconds']))
        jobs=[]
        for seed in seeds:
            family,group=family_metadata(seed)
            for condition in conditions:
                jobs.append(dict(phase=args.stage,environment=dict(seed=seed,family=family,group=group),
                                 initialization=4401,condition=condition,source_hash=source['source_hash'],reservation=reservation))
        execute(jobs,args.stage)
        print(json.dumps(check_preflight(args.stage),indent=2));return
    lock=read(HERE/'configs/protocol_lock.json')
    assert lock['files']==source_files(), 'Scientific source/protocol drift after lock'
    check=read(BASE/'preflight/preflight_checks.json');assert check['passed']
    save(BASE/'reporting/start_lock.json',dict(protocol_sha256=sha(HERE/'configs/protocol_lock.json'),
          source_hash=lock['source_hash'],utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),reporting_outcomes_seen=False))
    jobs=[dict(phase='reporting',environment=env,initialization=init,condition=cond,source_hash=lock['source_hash'],
               reservation=check['reporting_cell_reservation']) for env in lock['selection']['environments']
          for init in PLAN['reporting_initializations'] for cond in PLAN['conditions']]
    print(json.dumps(execute(jobs,'reporting'),indent=2))


if __name__=='__main__':
    main()
