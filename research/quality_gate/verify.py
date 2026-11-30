"""Read-only reconstruction and integrity checks; no learning trajectories run."""
import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime
import numpy as np
from .core import n,ARMS,CFG,DELTA,NoiseProbes,choices,incumbent,phase,summarize,sha,save,load_checkpoint,tapes
from .study import ROOT,HERE,BASE,PREVIOUS,PLAN,read,lock_design


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--delivery',action='store_true');args=parser.parse_args()
    lock=lock_design();out=BASE/'reporting';rows=[json.loads(s) for s in (out/'runs.jsonl').read_text().splitlines()]
    assert len(rows)==96 and len({r['run_id'] for r in rows})==96
    assert read(out/'start_lock.json')['design_sha256']==sha(BASE/'design_lock.json')
    assert datetime.fromisoformat(read(BASE/'lock_timestamp.json')['time'])<datetime.fromisoformat(read(out/'start_lock.json')['time'])
    for name,h in lock['source_files'].items():assert sha(BASE/'source'/name)==h
    saved={};starts={};streams={};noise_hash={};shadow_count=0;max_shortfall=0;event_count=0
    for row in rows:
        ident=row['identity'];arm=ident['arm'];env=ident['environment_seed'];init=ident['initialization_seed'];condition=ident['condition'];key=(condition,env,init,arm)
        folder=out/'runs'/row['run_id'];assert read(folder/'summary.json')==row
        for file,h in row['file_hashes'].items():assert sha(folder/file)==h
        state,tr,ev,meta=load_checkpoint(folder/'checkpoint.npz');assert meta==ident and read(folder/'events.json')==ev
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            assert set(z.files)==set(tr)
            for k in tr:np.testing.assert_array_equal(z[k],tr[k]);assert np.isfinite(tr[k]).all()
        assert state['t']==900 and state['theta'].size==448 and state['counts'].sum()==900 and len(ev)==54
        fork=read(folder/'fork.json');prefix=BASE/fork['prefix_path'];tape_path=BASE/fork['tape_path']
        assert sha(prefix)==sha(folder/'branch_start.npz')==fork['prefix_sha256']
        assert sha(tape_path)==fork['tape_sha256'] and fork['next_random_index']==100 and fork['initial_matching_map']==[0,1,0,1]
        ps,pt,pe,pi=load_checkpoint(prefix);assert ps['t']==100 and ps['counts'][0,0]==100 and ps['counts'][1].sum()==0
        for k in tr:np.testing.assert_array_equal(tr[k][:100],pt[k][:100])
        assert ev[:6]==pe
        stream_key=(condition,env)
        if stream_key not in streams:
            streams[stream_key]=n.Stream(env,condition=='changed',CFG);noise_hash[stream_key]=NoiseProbes(streams[stream_key]).hash
        stream=streams[stream_key];assert stream.hash==ident['stream_hash'] and noise_hash[stream_key]==ident['noise_probe_hash']==fork['noise_probe_hash']
        assert summarize(stream,tr,ev)==row['metrics'];tape=tapes(init,900)
        with np.load(tape_path,allow_pickle=False) as z:
            for k in tape:np.testing.assert_array_equal(z[k],tape[k])
        initial=n.new_state(init,'homogeneous','v4_derived',CFG);loga=initial['loga'].copy();ema=initial['ema'].copy();owner=initial['owner'].copy();counts=initial['counts'].copy()
        for t in range(900):
            r=int(stream.regimes[t]);block=t//100;u=tape['allocation'][t];q=1/(1+tr['all_loss'][t]/CFG.loss_scale)
            np.testing.assert_array_equal(q,tr['quality'][t]);dec=choices(q,loga,r,initial['ids'],u,CFG.lam)
            np.testing.assert_array_equal(dec['scores'],tr['scores'][t]);np.testing.assert_array_equal(dec['eligible'],tr['eligibility'][t])
            for name in ('original','competence','gated'):assert dec[name]==tr[name+'_id'][t]
            server=n.choose_server(dict(ema=ema,ids=initial['ids']),r,tape['serving'][t]);assert server==tr['server_id'][t]
            assert tr['loss'][t]==tr['all_loss'][t,server]
            servers=[n.choose_server(dict(ema=ema,ids=initial['ids']),s,tape['serving'][t]) for s in range(4)];targets=n.current_targets(block,condition=='changed')
            expected=[tr['diagnostic_after'][t,servers[s],targets[s]]-tr['diagnostic_before'][t,servers[s],targets[s]] for s in range(4)]
            np.testing.assert_array_equal(expected,tr['dormant_delta'][t])
            assert tr['actual_current_best_delta'][t]==tr['diagnostic_after'][t,:,targets[r]].min()-tr['diagnostic_before'][t,:,targets[r]].min()
            ema[:,r]=(1-CFG.ema_rate)*ema[:,r]+CFG.ema_rate*tr['all_loss'][t]
            if t<100:win=0
            elif arm=='matching':owner,_=n.matching_assignment(ema,owner,initial['ids'],CFG.switch_cost);win=owner[r]
            else:win=dec[arm]
            assert win==tr['winner_id'][t];counts[win,r]+=1
            if t<100 or arm in ('original','gated'):
                loga[win,r]+=CFG.eta*tr['q_post'][t];loga[win]-=n._logsumexp(loga[win])
            np.testing.assert_array_equal(loga,tr['loga'][t]);np.testing.assert_array_equal(ema,tr['ema'][t]);np.testing.assert_array_equal(owner,tr['declared_map'][t])
            assert tr['phase'][t]==phase(block,condition=='changed');inc=incumbent(tr,block,100);assert inc==tr['incumbent'][t]
            assert tr['incumbent_excluded'][t]==int(inc>=0 and not dec['eligible'][inc])
            short=q.max()-q[win];assert short==tr['quality_shortfall'][t]
            if arm=='gated' and t>=100:max_shortfall=max(max_shortfall,short);assert short<=DELTA+1e-12
            for rep in range(2):
                # Stored diagnostic qualities are separate observations; reconstruct every counterfactual selection.
                before_loga=initial['loga'] if t==0 else tr['loga'][t-1]
                d=choices(tr['noise_quality'][t,rep],before_loga,r,initial['ids'],u,CFG.lam)
                np.testing.assert_array_equal(d['eligible'],tr['noise_eligibility'][t,rep]);assert d['gated']==tr['noise_gated_id'][t,rep]
            applies=arm=='gated' and t>=100 and win!=dec['original'];assert bool(tr['shadow_applicable'][t])==applies
            if applies:
                shadow_count+=1
                expected=[tr['shadow_after'][t,servers[s],targets[s]]-tr['diagnostic_before'][t,servers[s],targets[s]] for s in range(4)]
                np.testing.assert_array_equal(expected,tr['shadow_delta'][t])
                assert tr['shadow_current_best_delta'][t]==tr['shadow_after'][t,:,targets[r]].min()-tr['diagnostic_before'][t,:,targets[r]].min()
        np.testing.assert_array_equal(counts,state['counts']);np.testing.assert_array_equal(loga,state['loga']);np.testing.assert_array_equal(ema,state['ema'])
        for e in ev:
            event_count+=1;theta=np.array(e['theta']);es=dict(theta=theta,ids=np.array(e['identities']))
            mat=n.competence_matrix(es,stream.ez,stream.ey,'homogeneous','v4_derived');np.testing.assert_allclose(mat,e['matrix'],rtol=0,atol=1e-14)
            np.testing.assert_array_equal([mat[e['servers'][s],e['targets'][s]] for s in range(4)],e['served'])
        saved[key]=(state,tr,ev);starts[key]=(ps,pt,pe,sha(prefix))
    for c in PLAN['conditions']:
        for env in lock['environments']['environments']:
            for init in PLAN['initializations']:
                keys=[(c,env['seed'],init,a) for a in ARMS];assert len({starts[k][3] for k in keys})==1
    for env in lock['environments']['environments']:
        for init in PLAN['initializations']:
            for a in ARMS:
                x=saved['unchanged',env['seed'],init,a];y=saved['changed',env['seed'],init,a]
                for k in x[1]:np.testing.assert_array_equal(x[1][k][:400],y[1][k][:400])
                assert x[2][:24]==y[2][:24]
    manifest=read(out/'manifest.json');assert manifest['cumulative_experiment_cpu_seconds']<7200 and manifest['unresolved_reservation_seconds']==0
    assert manifest['unique_gradient_updates']==79200 and manifest['conceptual_trajectory_updates']==86400
    assert shadow_count==manifest['shadow_assessment_updates']
    for p in ('profile','reporting'):
        for f in (BASE/p/'cells').glob('*/summary.json'):
            cell=read(f)
            for name,h in cell['file_hashes'].items():assert sha(f.parent/name)==h
    previous_files=0
    for entry in subprocess.check_output(['git','ls-tree','-rz',PREVIOUS],cwd=ROOT).split(b'\0'):
        if not entry:continue
        header,path=entry.split(b'\t',1);mode,kind,oid=header.split();assert kind==b'blob'
        contents=(ROOT/path.decode()).read_bytes();actual=hashlib.sha1(b'blob '+str(len(contents)).encode()+b'\0'+contents).hexdigest()
        assert actual==oid.decode(),path.decode();previous_files+=1
    with (out/'event_metrics.csv').open() as f:assert sum(1 for _ in csv.DictReader(f))==5184
    result=dict(passed=True,reporting_runs=96,events_verified_from_checkpoint_weights=event_count,
        branch_groups_with_four_byte_identical_starts=24,condition_pairs_with_identical_400_update_histories=48,
        rounds_with_reconstructed_decisions_serving_EG_and_diagnostics=86400,noise_counterfactual_decisions_reconstructed=172800,
        gate_bound_checked_rounds=19200,maximum_measured_gate_quality_shortfall=max_shortfall,shadow_assessment_updates=shadow_count,
        all_raw_hashes_verified=True,all_source_archives_match_lock=True,lock_predates_reporting=True,matched_resource_counts_verified=True,
        source_hash=lock['source_hash'],previous_commit=PREVIOUS,previous_files_byte_preserved=previous_files,
        experiment_cpu_seconds=manifest['cumulative_experiment_cpu_seconds'],unresolved_budget_reservation_seconds=0)
    if args.delivery:
        delivery=read(HERE/'DELIVERY_MANIFEST.json')
        for name,h in delivery['files'].items():assert sha(ROOT/name)==h,name
        assert read(BASE/'verification_final.json')==result
        print(json.dumps(dict(result,delivery_files_verified=len(delivery['files'])),indent=2))
    else:save(BASE/'verification_final.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':main()
