"""Read-only scientific verification; writes a separate verification record."""
import json
import time
import numpy as np
from research.assignment_followup.core import save, sha, load_checkpoint
from .study import ROOT, HERE, BASE, PLAN, read, source_files, charged, e, validate_artifacts


def verify():
    lock=read(HERE/'configs/protocol_lock.json')
    assert source_files()==lock['files']
    assert sha(BASE/'preflight/preflight_checks.json')==lock['preflight_sha256']
    assert sha(BASE/'verification/test_status.json')==lock['test_status_sha256']
    assert read(BASE/'reporting/start_lock.json')['protocol_sha256']==sha(HERE/'configs/protocol_lock.json')
    historical=read(HERE/'configs/historical_files.json')
    for name,expected in historical['files'].items():
        actual=HERE/'archive/README-at-e646323.md' if name=='README.md' else ROOT/name
        assert sha(actual)==expected, ('Historical file changed',name)
    rows=[json.loads(line) for line in (BASE/'reporting/runs.jsonl').read_text().splitlines()]
    assert len(rows)==480 and len({r['run_id'] for r in rows})==480
    environments=lock['selection']['environments']
    expected={(env['seed'],init,cond,system,rule) for env in environments for init in PLAN['reporting_initializations']
              for cond in PLAN['conditions'] for system in e.SYSTEMS for rule in e.RULES}
    actual={(r['identity']['environment']['seed'],r['identity']['initialization'],r['identity']['condition'],
             r['identity']['system'],r['identity']['rule']) for r in rows}
    assert actual==expected
    streams={};prefixes={};counts=dict(trajectories=0,conceptual_commits=0,model_parameters_per_run=448,
                                    preserved_prior_files=len(historical['files']),finite_trace_arrays=0)
    for row in rows:
        folder=BASE/'reporting/runs'/row['run_id']
        assert read(folder/'summary.json')==row
        validate_artifacts(row,folder)
        state,trace,records,identity=load_checkpoint(folder/'checkpoint.npz')
        assert identity==row['identity'] and identity['source_hash']==lock['source_hash']
        assert state['t']==900 and state['counts'].sum()==900 and state['theta'].size==448
        assert np.isfinite(state['theta']).all() and len(records['evaluations'])==54 and len(records['intervals'])==90
        assert state['memory_size'].tolist()==[32]*4
        for value in trace.values():
            assert np.isfinite(value).all();counts['finite_trace_arrays']+=1
        prefix_path=BASE/row['prefix_path']
        assert sha(prefix_path)==row['prefix_sha256']
        if str(prefix_path) not in prefixes:
            prefixes[str(prefix_path)]=load_checkpoint(prefix_path)
        prefix=prefixes[str(prefix_path)]
        for name in trace:
            np.testing.assert_array_equal(trace[name][:100],prefix[1][name][:100])
        assert np.all(trace['winner_id'][:100]==0)
        assert np.all(trace['protected_count'][:100]==0)
        c=row['resources'];rule=identity['rule'];system=identity['system'];learners=2
        assert c['commits']==900 and c['current_gradient_calls']==900 and c['current_gradient_examples']==14400
        assert c['history_gradient_calls']==int(trace['history_used'].sum())
        assert c['history_gradient_examples']==16*c['history_gradient_calls']
        assert c['learning_backward_examples']==14400+c['history_gradient_examples']
        assert c['learning_forward_learner_examples']==14400*(learners+1)+c['history_gradient_examples']
        if rule=='sgd':assert c['history_gradient_calls']==0
        assert c['native_assignment_calls']==(80 if system.endswith('persistent') else 800)
        assert c['diagnostic_assignment_calls']+c['native_assignment_calls']==900
        assert c['persistent_numeric_bytes']<65536
        assert np.all(np.diff(trace['counts'],axis=0)>=0)
        assert np.all(trace['memory_sizes']<=32)
        valid=trace['sample_ids']>=0
        limits=np.arange(900)[:,None]*16
        assert np.all(trace['sample_ids'][valid]<np.broadcast_to(limits,valid.shape)[valid])
        tasks=np.repeat(e.n.SCHEDULE,100)
        assert np.all(trace['sample_tasks'][valid]!=np.broadcast_to(tasks[:,None],valid.shape)[valid])
        if rule=='agem':
            assert trace['constraint'].min()>=-1e-10*max(1.,trace['grad_norm'].max())
            assert trace['energy'][trace['energy_valid'].astype(bool)].max()<=1+1e-10
        if system.startswith('gated'):
            selected=trace['reassess'].astype(bool)
            assert trace['quality_shortfall'][selected].max()<=e.DELTA+1e-12
        if system.endswith('persistent'):
            held=(np.arange(900)>=100)&(trace['reassess']==0)
            assert np.array_equal(trace['winner_id'][held],np.roll(trace['winner_id'],1)[held])
        env=identity['environment']['seed'];condition=identity['condition']
        if (env,condition) not in streams:
            streams[env,condition]=e.n.Stream(env,condition=='changed',e.CFG)
        stream=streams[env,condition]
        assert stream.hash==identity['stream_hash']
        for task in range(4):
            last=np.flatnonzero(stream.regimes==task)[-2:]
            np.testing.assert_array_equal(state['memory_z'][task],stream.z[last].reshape(32,12))
            np.testing.assert_array_equal(state['memory_y'][task],stream.y[last].reshape(32))
        recomputed=e.summarize(stream,trace,records)
        assert recomputed==row['metrics']
        counts['trajectories']+=1;counts['conceptual_commits']+=900
    for cell in (BASE/'reporting/cells').iterdir():
        saved=read(cell/'summary.json');validate_artifacts(saved,cell)
        assert len(saved['runs'])==10
        npz=np.load(cell/'random_tapes.npz',allow_pickle=False)
        tape=e.tapes(saved['identity']['initialization'],900)
        for key in tape:np.testing.assert_array_equal(npz[key],tape[key])
        npz.close()
    # Cross-condition acquisition states must agree, even though checkpoint
    # metadata and future stream hashes necessarily differ.
    paired={}
    for prefix in prefixes.values():
        meta=prefix[3];key=(meta['environment']['seed'],meta['initialization'],meta['role'])
        paired.setdefault(key,[]).append(prefix)
    for entries in paired.values():
        assert len(entries)==2
        for key in entries[0][0]:np.testing.assert_array_equal(entries[0][0][key],entries[1][0][key])
    assert charged()<7200
    counts.update(passed=True,cpu_charged_at_verification=charged(),source_hash=lock['source_hash'],
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                  qualified_exception='Root README intentionally updated; exact original bytes archived and verified')
    save(BASE/'verification/reporting_verification.json',counts)
    print(json.dumps(counts,indent=2))
    return counts


if __name__=='__main__':verify()
