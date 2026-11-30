"""Locked, resumable 120-trajectory study with physically shared discovery prefixes."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name] = '1'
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
from .core import (neural, ARMS, PARENTS, CFG, VERSION, sha, save, select_environments, family_metadata,
                   tapes, extract_map, continue_run, load_checkpoint, metrics)

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / 'research/assignment_followup'
BASE = HERE / 'results'
PREVIOUS = '9d35cae052317b9a30045bc3e24a3b2b5632c516'
SOURCES = ('research/assignment_followup/core.py', 'research/assignment_followup/study.py',
           'research/assignment_followup/PROTOCOL.md', 'research/neural_pilot/core.py',
           'research/linear_pilot/core.py', 'mechlab/engine.py', 'mechlab/envs.py',
           'mechlab/learner.py', 'mechlab/__init__.py')
PLAN = {'version': VERSION, 'prior_commit': PREVIOUS, 'configuration': asdict(CFG),
        'architecture': 'homogeneous', 'arms': list(ARMS), 'initializations': [4201, 4202],
        'conditions': ['unchanged', 'changed'], 'branch_round': 400, 'gause_map_window': 50,
        'profile_environment': 13001, 'profile_initialization': 4301,
        'reporting_trajectories': 120, 'reporting_cells': 24, 'workers': 2,
        'cpu_budget_seconds': 7200, 'minimum_relative_benefit': .10,
        'noninferiority_margin': .05, 'equivalence_margin': .05,
        'protection_relative_tolerance': .10, 'protection_absolute_tolerance': .01,
        'minimum_environments_benefiting': 4,
        'protected_metrics': ['zero_shot_unchanged','zero_shot_unchanged_best','dormant_after_A','dormant_after_A_best'],
        'uncertainty': 'paired environment t intervals df=5; 64 stratified bootstrap resamples; exploratory',
        'primary_endpoint': 'mse_post'}


def read(path):
    return json.loads(Path(path).read_text())


def canonical(value):
    return json.loads(json.dumps(value, sort_keys=True))


def lock_design(create=False):
    selection = select_environments()
    files = {name: sha(ROOT/name) for name in SOURCES}
    lock = canonical({'plan': PLAN, 'selection': selection, 'source_files': files,
                      'source_hash': neural.digest(files), 'protocol_sha256': files['research/assignment_followup/PROTOCOL.md']})
    target = BASE/'design_lock.json'
    if target.exists():
        assert read(target) == lock, 'Source/protocol changed after lock'
    elif create:
        # Verify inherited settings against the prior independent development choices.
        old = read(ROOT/'research/neural_pilot/results/development/selections.json')['selected']['homogeneous']
        assert old['v4_derived']['lam'] == CFG.lam and old['matching']['switch_cost'] == CFG.switch_cost
        assert old['selected_fixed']['fixed_map'] == list(CFG.fixed_map)
        assert old['v4_derived']['lr'] == CFG.lr
        save(target, lock)
        save(BASE/'lock_timestamp.json', {'time': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'reporting_started': False})
        for name in files:
            copy = BASE/'source'/name; copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT/name, copy)
        save(BASE/'environment_selection.json', selection)
    else:
        raise RuntimeError('Lock the reviewed protocol before profiling or reporting')
    return lock


def validate_saved(record, directory):
    for name, expected in record['file_hashes'].items():
        assert sha(directory/name) == expected, (directory, name)


def work(job):
    phase, environment, initialization, condition, source_hash = job
    cell_identity = dict(phase=phase, environment_seed=environment['seed'], initialization_seed=initialization,
                         condition=condition, group=environment['group'], source_hash=source_hash)
    cell_id = neural.digest(cell_identity)[:20]
    cell = BASE/phase/'cells'/cell_id; cell.mkdir(parents=True, exist_ok=True)
    if (cell/'summary.json').exists():
        result = read(cell/'summary.json'); assert result['identity'] == cell_identity
        for name, expected in result['file_hashes'].items(): assert sha(cell/name) == expected
        for record in result['runs']:
            directory = BASE/phase/'runs'/record['run_id']
            assert read(directory/'summary.json') == record
            validate_saved(record, directory)
        return result
    begin = time.perf_counter(); cpu_begin = time.process_time()
    stream = neural.Stream(environment['seed'], condition == 'changed', CFG)
    tape = tapes(initialization, stream.T)
    tape_path = cell/'random_tapes.npz'
    if not tape_path.exists(): np.savez_compressed(tape_path, **tape)
    else:
        with np.load(tape_path, allow_pickle=False) as existing:
            for key in tape: np.testing.assert_array_equal(tape[key], existing[key])
    results = []
    for parent in ('selected_fixed', 'gause', 'matching'):
        prefix_cpu = 0.; prefix_wall = 0.; prefix = None; mapping = None; prefix_path = None
        if parent != 'selected_fixed':
            prefix_path = cell/(parent+'_prefix.npz'); prefix_meta = cell/(parent+'_prefix.json')
            prefix_identity = canonical(dict(cell_identity, role='prefix', parent=parent, stream_hash=stream.hash,
                                            tape_hash=sha(tape_path), configuration=asdict(CFG)))
            if prefix_meta.exists():
                record = read(prefix_meta); assert record['identity'] == prefix_identity
                assert sha(prefix_path) == record['checkpoint_sha256']
                state, trace, events, identity = load_checkpoint(prefix_path)
                assert identity == prefix_identity
                prefix = (state, trace, events)
                prefix_cpu = record['cpu_seconds']; prefix_wall = record['wall_seconds']
            else:
                start = time.perf_counter(); cpu = time.process_time()
                prefix = neural.simulate(stream, 'homogeneous', PARENTS[parent], initialization, CFG,
                                         checkpoint=prefix_path, identity=prefix_identity, stop_at=400)
                prefix_cpu = time.process_time()-cpu; prefix_wall = time.perf_counter()-start
                save(prefix_meta, {'identity': prefix_identity, 'checkpoint_sha256': sha(prefix_path),
                                   'cpu_seconds': prefix_cpu, 'wall_seconds': prefix_wall})
            assert prefix[0]['t'] == 400
            mapping = extract_map(parent, prefix[0], prefix[1])
        arms = [parent] if parent == 'selected_fixed' else [parent, parent+'_frozen']
        for arm in arms:
            identity = canonical(dict(cell_identity, arm=arm, configuration=asdict(CFG), stream_hash=stream.hash,
                                      frozen_map=mapping.tolist() if arm.endswith('_frozen') else None))
            run_id = neural.digest(identity)[:20]
            directory = BASE/phase/'runs'/run_id; directory.mkdir(parents=True, exist_ok=True)
            if (directory/'summary.json').exists():
                record = read(directory/'summary.json'); assert record['identity'] == identity
                validate_saved(record, directory); results.append(record); continue
            if prefix_path:
                start_path = directory/'branch_start.npz'
                if start_path.exists(): assert sha(start_path) == sha(prefix_path)
                else: shutil.copyfile(prefix_path, start_path)
                # Read the actual copied bytes, rather than rebuilding the parent state.
                s, tr, ev, _ = load_checkpoint(start_path); branch = (s, tr, ev)
                save(directory/'fork.json', {'parent': parent, 'prefix_path': str(prefix_path.relative_to(BASE)),
                                            'prefix_sha256': sha(prefix_path), 'tape_path': str(tape_path.relative_to(BASE)),
                                            'tape_sha256': sha(tape_path), 'next_random_index': 400,
                                            'extracted_map': mapping.tolist(), 'owner_at_branch': s['owner'].tolist(),
                                            'map_rule': 'last-50 dominant, ties most recent' if parent=='gause' else 'declared balanced map'})
            start = time.perf_counter(); cpu = time.process_time()
            if parent == 'selected_fixed':
                state, trace, events = neural.simulate(stream, 'homogeneous', 'selected_fixed', initialization, CFG,
                                                       checkpoint=directory/'checkpoint.npz', identity=identity)
            else:
                state, trace, events = continue_run(stream, arm, initialization, branch, tape, CFG, mapping,
                                                    directory/'checkpoint.npz', identity)
            tail_cpu = time.process_time()-cpu; tail_wall = time.perf_counter()-start
            assert state['t'] == 900 and state['counts'].sum() == 900 and state['theta'].size == 448
            assert len(events) == 54 and np.isfinite(trace['loss']).all()
            if arm.endswith('_frozen'):
                np.testing.assert_array_equal(trace['winner_id'][400:], mapping[stream.regimes[400:]])
            np.savez_compressed(directory/'trace.npz', **trace)
            save(directory/'events.json', events)
            raw = ['trace.npz','events.json','checkpoint.npz'] + (['branch_start.npz','fork.json'] if prefix_path else [])
            resources = {'parameters': 448, 'parameter_bytes': state['theta'].nbytes,
                         'numeric_state_bytes': sum(v.nbytes for v in state.values() if isinstance(v, np.ndarray)),
                         'frozen_map_bytes': 32 if arm.endswith('_frozen') else 0,
                         'state_allowance_bytes': 4000, 'trajectory_updates': 900, 'tail_updates': 500 if prefix_path else 900,
                         'gradient_examples': 14400, 'pre_prediction_learner_examples': 28800,
                         'quality_prediction_examples': 14400, 'evaluation_learner_examples': 54*5*256*2,
                         'diagnostic_forward_learner_examples': 900*2*5*32*2,
                         'diagnostic_gradient_learner_examples': 54*4*32*2,
                         'learning_forward_multiplications': 8985600, 'learning_backward_multiplications_proxy': 3225600,
                         'tail_cpu_seconds': tail_cpu, 'tail_wall_seconds': tail_wall,
                         'shared_prefix_cpu_seconds': prefix_cpu, 'shared_prefix_wall_seconds': prefix_wall,
                         'amortized_compute_cpu_seconds': tail_cpu + prefix_cpu/2,
                         'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)}
            assert resources['numeric_state_bytes'] + resources['frozen_map_bytes'] <= 4000
            record = {'run_id': run_id, 'identity': identity, 'family': stream.family.tolist(),
                      'metrics': metrics(stream, trace, events), 'resources': resources,
                      'file_hashes': {name: sha(directory/name) for name in raw}}
            save(directory/'summary.json', record); results.append(record)
    # Actual cell CPU includes unique prefixes once, stream creation and serialization.
    result = {'cell_id': cell_id, 'identity': cell_identity, 'runs': results,
              'worker_cpu_seconds': time.process_time()-cpu_begin, 'wall_seconds': time.perf_counter()-begin,
              'unique_gradient_updates': 3700,
              'file_hashes': {p.name: sha(p) for p in cell.iterdir() if p.is_file() and p.name!='summary.json'}}
    save(cell/'summary.json', result)
    return result


def execute(jobs, phase, spent, upper_cell_cpu):
    directory = BASE/phase; directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory/'manifest.json'
    if manifest_path.exists():
        saved = read(manifest_path)
        assert saved['job_digest'] == neural.digest(jobs)
        for job in jobs: work(job)  # Verifies complete records without rewriting invocation times.
        return saved
    ledger_path = directory/'budget_ledger.json'
    ledger = read(ledger_path) if ledger_path.exists() else {'attempts': []}
    def charged():
        return sum(a.get('measured_cpu_seconds', a['reserved_cpu_seconds']) for a in ledger['attempts'])
    def cell_complete(job):
        ph, env, init, condition, source = job
        identity = dict(phase=ph, environment_seed=env['seed'], initialization_seed=init,
                        condition=condition, group=env['group'], source_hash=source)
        return (directory/'cells'/neural.digest(identity)[:20]/'summary.json').exists()
    pending = sum(not cell_complete(job) for job in jobs)
    assert spent + charged() + pending*upper_cell_cpu < 7200, 'Conservative CPU reservation exceeds budget'
    start = time.perf_counter(); cells = []; used = spent + charged()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for i in range(0, len(jobs), 2):
            pair = jobs[i:i+2]; cached = [cell_complete(job) for job in pair]
            reservation = sum(not flag for flag in cached)*upper_cell_cpu
            assert used + reservation < 7200, 'CPU budget stop'
            attempt = {'job_digest':neural.digest(pair), 'reserved_cpu_seconds':reservation, 'status':'dispatched'}
            ledger['attempts'].append(attempt); save(ledger_path, ledger)
            batch = list(pool.map(work, pair)); cells.extend(batch)
            attempt.update(status='complete', measured_cpu_seconds=sum(c['worker_cpu_seconds'] for c, flag in zip(batch, cached) if not flag))
            save(ledger_path, ledger); used = spent + charged()
            print(f'{phase}: {len(cells)}/{len(jobs)} cells, {5*len(cells)} trajectories, cumulative CPU {used:.2f}s', flush=True)
    runs = [r for cell in cells for r in cell['runs']]
    (directory/'runs.jsonl').write_text(''.join(json.dumps(r, sort_keys=True, allow_nan=False)+'\n' for r in runs))
    manifest = {'phase': phase, 'job_digest': neural.digest(jobs), 'cells': len(cells), 'trajectories': len(runs),
                'actual_phase_worker_cpu_seconds': sum(a.get('measured_cpu_seconds',0) for a in ledger['attempts']),
                'unresolved_reservation_seconds': sum(a['reserved_cpu_seconds'] for a in ledger['attempts'] if a['status']!='complete'),
                'cumulative_experiment_cpu_seconds': used,
                'wall_seconds': time.perf_counter()-start, 'workers': 2, 'numerical_threads': 1,
                'unique_gradient_updates': sum(c['unique_gradient_updates'] for c in cells),
                'conceptual_trajectory_updates': len(runs)*900,
                'worst_cell_cpu_seconds': max(c['worker_cpu_seconds'] for c in cells),
                'python': platform.python_version(), 'numpy': np.__version__, 'platform': platform.platform(),
                'time': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    save(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('stage', choices=['lock','profile','report'])
    args = parser.parse_args(); lock = lock_design(args.stage=='lock')
    if args.stage == 'lock':
        print(json.dumps({'source_hash': lock['source_hash'], 'environments': lock['selection']['environments']}, indent=2)); return
    if args.stage == 'profile':
        family, group = family_metadata(13001)
        environment = {'seed':13001, 'family':family, 'group':group}
        jobs = [('profile', environment, 4301, condition, lock['source_hash']) for condition in PLAN['conditions']]
        result = execute(jobs, 'profile', 0, 120)
        projection = result['cumulative_experiment_cpu_seconds'] + 4*result['worst_cell_cpu_seconds']*24
        save(BASE/'profile/projection.json', {'projected_cpu_seconds': projection, 'ceiling':7200, 'passed':projection<7200})
        print(json.dumps({'projected_cpu_seconds': projection, 'passed': projection<7200})); return
    profile = read(BASE/'profile/manifest.json')
    assert read(BASE/'profile/projection.json')['passed']
    jobs = [('reporting', environment, initialization, condition, lock['source_hash'])
            for environment in lock['selection']['environments'] for initialization in PLAN['initializations']
            for condition in PLAN['conditions']]
    if not (BASE/'reporting/start_lock.json').exists():
        save(BASE/'reporting/start_lock.json', {'design_sha256':sha(BASE/'design_lock.json'),
                                               'time':time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'reporting_results_seen':False})
    result = execute(jobs, 'reporting', profile['cumulative_experiment_cpu_seconds'], 4*profile['worst_cell_cpu_seconds'])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
