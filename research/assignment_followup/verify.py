"""Read-only preservation, exact-fork, raw-data and resource verification."""
import argparse
import json
from pathlib import Path
import subprocess
import hashlib

import numpy as np
from .core import sha, neural, load_checkpoint, metrics, extract_map
from .study import ROOT, BASE, HERE, PREVIOUS, PLAN, read, lock_design


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--delivery',action='store_true');args=parser.parse_args()
    lock=lock_design()
    for path,expected in lock['source_files'].items(): assert sha(BASE/'source'/path)==expected
    assert read(BASE/'reporting/start_lock.json')['design_sha256']==sha(BASE/'design_lock.json')
    records=[json.loads(line) for line in (BASE/'reporting/runs.jsonl').read_text().splitlines()]
    assert len(records)==120 and len({r['run_id'] for r in records})==120
    lookup={};streams={};event_count=0;prefix_pairs=0;condition_prefix_pairs=0;identical_matching=0
    for row in records:
        identity=row['identity'];key=tuple(identity[k] for k in ('condition','environment_seed','initialization_seed','arm'))
        assert key not in lookup;lookup[key]=row
        folder=BASE/'reporting/runs'/row['run_id']
        assert read(folder/'summary.json')==row
        assert identity['source_hash']==lock['source_hash']
        for name,expected in row['file_hashes'].items(): assert sha(folder/name)==expected
        cfg=neural.Config(**identity['configuration']);stream_key=key[:2]
        if stream_key not in streams: streams[stream_key]=neural.Stream(key[1],key[0]=='changed',cfg)
        stream=streams[stream_key];assert stream.hash==identity['stream_hash']
        with np.load(folder/'trace.npz',allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
        assert all(np.isfinite(v).all() for v in trace.values())
        np.testing.assert_array_equal(trace['loss'],trace['all_loss'][np.arange(900),trace['server_id']])
        np.testing.assert_allclose(np.exp(trace['loga']).sum(axis=2),1,atol=1e-13)
        events=read(folder/'events.json');assert len(events)==54;event_count+=len(events)
        assert metrics(stream,trace,events)==row['metrics']
        state,_,_,checkpoint_identity=load_checkpoint(folder/'checkpoint.npz')
        assert checkpoint_identity==identity and state['t']==900 and state['counts'].sum()==900
        assert state['theta'].size==448
        resource=row['resources'];assert resource['trajectory_updates']==900 and resource['gradient_examples']==14400
        assert resource['numeric_state_bytes']+resource['frozen_map_bytes']<=4000
        if key[3]!='selected_fixed':
            fork=read(folder/'fork.json')
            assert sha(BASE/fork['prefix_path'])==fork['prefix_sha256']==sha(folder/'branch_start.npz')
            assert sha(BASE/fork['tape_path'])==fork['tape_sha256'] and fork['next_random_index']==400
            prefix_state,prefix_trace,prefix_events,_=load_checkpoint(folder/'branch_start.npz')
            mapping=extract_map(fork['parent'],prefix_state,prefix_trace)
            assert mapping.tolist()==fork['extracted_map']
            for name in trace:np.testing.assert_array_equal(trace[name][:400],prefix_trace[name][:400])
            assert events[:24]==prefix_events
            if key[3].endswith('_frozen'):
                np.testing.assert_array_equal(trace['winner_id'][400:],mapping[stream.regimes[400:]])
    seeds=[e['seed'] for e in lock['selection']['environments']]
    for condition in PLAN['conditions']:
        for seed in seeds:
            for init in PLAN['initializations']:
                keys=[(condition,seed,init,arm) for arm in PLAN['arms']]
                assert len({lookup[k]['identity']['stream_hash'] for k in keys})==1
                for parent in ('gause','matching'):
                    a=BASE/'reporting/runs'/lookup[condition,seed,init,parent]['run_id']
                    b=BASE/'reporting/runs'/lookup[condition,seed,init,parent+'_frozen']['run_id']
                    assert (a/'branch_start.npz').read_bytes()==(b/'branch_start.npz').read_bytes()
                    prefix_pairs+=1
                    if parent=='matching':
                        with np.load(a/'trace.npz',allow_pickle=False) as x,np.load(b/'trace.npz',allow_pickle=False) as y:
                            for name in x.files:np.testing.assert_array_equal(x[name],y[name])
                        assert read(a/'events.json')==read(b/'events.json')
                        identical_matching+=1
    for seed in seeds:
        for init in PLAN['initializations']:
            for parent in ('gause','matching'):
                paths=[BASE/'reporting/runs'/lookup[c,seed,init,parent]['run_id']/'branch_start.npz' for c in PLAN['conditions']]
                a,ta,ea,_=load_checkpoint(paths[0]);b,tb,eb,_=load_checkpoint(paths[1])
                for name in a:np.testing.assert_array_equal(a[name],b[name])
                for name in ta:np.testing.assert_array_equal(ta[name],tb[name])
                assert ea==eb;condition_prefix_pairs+=1
    preserved=0
    entries=subprocess.check_output(['git','ls-tree','-rz',PREVIOUS],cwd=ROOT).split(b'\0')
    for entry in entries:
        if not entry:continue
        metadata,name=entry.split(b'\t',1);mode,kind,oid=metadata.split()
        assert kind==b'blob' and mode in (b'100644',b'100755')
        data=(ROOT/name.decode()).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==oid.decode(),name
        preserved+=1
    manifest=read(BASE/'reporting/manifest.json')
    assert manifest['cumulative_experiment_cpu_seconds']<7200
    assert manifest['unique_gradient_updates']==88800 and manifest['conceptual_trajectory_updates']==108000
    assert manifest['unresolved_reservation_seconds']==0
    result={'passed':True,'runs':len(records),'events':event_count,'source_hash':lock['source_hash'],
            'byte_identical_fork_pairs':prefix_pairs,'identical_prechange_condition_prefix_pairs':condition_prefix_pairs,
            'matching_full_trajectory_identical_pairs':identical_matching,
            'all_previous_commit_files_unchanged':preserved,'all_run_metrics_recomputed':True,
            'all_frozen_recipients_verified':True,'all_raw_hashes_verified':True,
            'cumulative_experiment_cpu_seconds':manifest['cumulative_experiment_cpu_seconds']}
    if args.delivery:
        delivery=read(HERE/'DELIVERY_MANIFEST.json')
        assert len(delivery['files'])==delivery['file_count']
        for name,expected in delivery['files'].items(): assert sha(ROOT/name)==expected,name
        result['delivery_files_verified']=delivery['file_count']
    print(json.dumps(result,indent=2,sort_keys=True))


if __name__=='__main__':main()
