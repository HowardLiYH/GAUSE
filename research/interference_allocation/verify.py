"""Read-only artifact reconstruction; no training or parameter updates."""
import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime
import numpy as np
from .core import n,ARMS,CFG,COSTS,objective,append_memory,new_state,phase,summarize,sha,save,load_checkpoint,tapes
from .study import ROOT,HERE,BASE,PREVIOUS,PLAN,read,lock_design

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--delivery',action='store_true');args=parser.parse_args()
    lock=lock_design();out=BASE/'reporting';rows=[json.loads(x) for x in (out/'runs.jsonl').read_text().splitlines()]
    assert len(rows)==96 and len({r['run_id'] for r in rows})==96
    start=read(out/'start_lock.json');assert start['design_sha256']==sha(BASE/'design_lock.json') and start['preflight_sha256']==sha(BASE/'preflight/assessment.json')
    assert datetime.fromisoformat(read(BASE/'lock_timestamp.json')['time'])<datetime.fromisoformat(start['time'])
    assert read(BASE/'preflight/assessment.json')['passed']
    for name,h in lock['source_files'].items():assert sha(BASE/'source'/name)==h
    saved={};starts={};streams={};event_count=0;preview_rounds=0
    for row in rows:
        ident=row['identity'];arm=ident['arm'];env=ident['environment_seed'];init=ident['initialization_seed'];condition=ident['condition'];key=(condition,env,init,arm)
        folder=out/'runs'/row['run_id'];assert read(folder/'summary.json')==row
        for name,h in row['file_hashes'].items():assert sha(folder/name)==h
        state,tr,ev,meta=load_checkpoint(folder/'checkpoint.npz');assert meta==ident and ev==read(folder/'events.json')
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            assert set(z.files)==set(tr)
            for k in tr:np.testing.assert_array_equal(z[k],tr[k]);assert np.isfinite(tr[k]).all()
        assert state['t']==900 and state['theta'].size==448 and state['counts'].sum()==900 and len(ev)==54
        fork=read(folder/'fork.json');prefix=BASE/fork['prefix_path'];tape_path=BASE/fork['tape_path']
        assert sha(prefix)==sha(folder/'branch_start.npz')==fork['prefix_sha256'];assert sha(tape_path)==fork['tape_sha256'] and fork['next_random_index']==100
        ps,pt,pe,_=load_checkpoint(prefix);assert ps['t']==100 and ps['counts'][0,0]==100 and ps['counts'][1].sum()==0
        for k in tr:np.testing.assert_array_equal(tr[k][:100],pt[k][:100])
        assert ev[:6]==pe;starts[key]=sha(prefix)
        sk=(condition,env)
        if sk not in streams:streams[sk]=n.Stream(env,condition=='changed',CFG)
        stream=streams[sk];assert stream.hash==ident['stream_hash'];assert summarize(stream,tr,ev)==row['metrics'];tape=tapes(init,900)
        with np.load(tape_path,allow_pickle=False) as z:
            for k in tape:np.testing.assert_array_equal(z[k],tape[k])
        initial=new_state(init);loga=initial['loga'].copy();ema=initial['ema'].copy();owner=initial['owner'].copy();counts=initial['counts'].copy();seen=np.zeros(4,dtype=bool);last=np.full(4,-1,dtype=int)
        for t in range(900):
            r=int(stream.regimes[t]);block=t//100;u=tape['allocation'][t];server=n.choose_server(dict(ema=ema,ids=initial['ids']),r,tape['serving'][t])
            assert server==tr['server_id'][t] and tr['loss'][t]==tr['all_loss'][t,server]
            servers=[n.choose_server(dict(ema=ema,ids=initial['ids']),s,tape['serving'][t]) for s in range(4)];targets=n.current_targets(block,condition=='changed')
            ema[:,r]=(1-CFG.ema_rate)*ema[:,r]+CFG.ema_rate*tr['all_loss'][t]
            match,_=n.matching_assignment(ema,owner,initial['ids'],CFG.switch_cost);assert match[r]==tr['counterfactual_matching_id'][t]
            g,d,utility,delta,transfer=objective(tr['diagnostic_before'][t][:,targets],tr['reference_after'][t][:,:,targets],r,seen)
            for name,value in [('gain',g),('damage',d),('utility',utility),('delta',delta),('transfer',transfer)]:np.testing.assert_array_equal(value,tr['reference_'+name][t])
            assert n.choose(utility,initial['ids'],u,True)==tr['reference_utility_id'][t]
            assert n.choose(g,initial['ids'],u,True)==tr['reference_gain_id'][t]
            if t<100:win=0
            elif arm=='matching':owner=match;win=int(owner[r])
            elif arm=='memory_matching':
                before=tr['assessment_before'][t];owner,_=n.matching_assignment(before,owner,initial['ids'],CFG.switch_cost);win=int(owner[r])
                assert win==tr['counterfactual_memory_matching_id'][t]
            else:
                preview_rounds+=1;before=tr['assessment_before'][t];after=tr['assessment_after'][t]
                g,d,utility,delta,transfer=objective(before,after,r,seen)
                for name,value in [('gain',g),('damage',d),('utility',utility),('delta',delta),('transfer',transfer)]:np.testing.assert_array_equal(value,tr['estimated_'+name][t])
                for j in range(2):np.testing.assert_array_equal(after[j,1-j],before[1-j])
                gid=n.choose(g,initial['ids'],u,True);uid=n.choose(utility,initial['ids'],u,True)
                assert gid==tr['gain_id'][t] and uid==tr['utility_id'][t];win=gid if arm=='gain' else uid
                assert tr['all_negative'][t]==int(utility.max()<0) and tr['exact_utility_tie'][t]==int(utility[0]==utility[1]) and tr['near_utility_tie'][t]==int(abs(utility[0]-utility[1])<=1e-8)
                np.testing.assert_array_equal(before[:,r]-after[np.arange(2),np.arange(2),r],tr['individual_gain'][t])
                mm,_=n.matching_assignment(before,owner,initial['ids'],CFG.switch_cost);assert mm[r]==tr['counterfactual_memory_matching_id'][t]
                assert tr['q_post'][t]==1/(1+after[win,win,r]/CFG.loss_scale)
            assert win==tr['winner_id'][t];assert tr['preview_valid'][t]==int(t>=100 and arm in ('gain','utility'))
            np.testing.assert_array_equal(tr['reference_after'][t,win],tr['diagnostic_after'][t])
            expected=[tr['diagnostic_after'][t,servers[s],targets[s]]-tr['diagnostic_before'][t,servers[s],targets[s]] for s in range(4)];np.testing.assert_array_equal(expected,tr['dormant_delta'][t])
            counts[win,r]+=1;last[r]=win;seen[r]=True
            if t<100:loga[win,r]+=CFG.eta*tr['q_post'][t];loga[win]-=n._logsumexp(loga[win])
            for a,b in [(loga,tr['loga'][t]),(ema,tr['ema'][t]),(owner,tr['declared_map'][t]),(last,tr['assignment'][t])]:np.testing.assert_array_equal(a,b)
            assert tr['phase'][t]==phase(block,condition=='changed')
            append_memory(initial,r,stream.qz[t],stream.qy[t],t);np.testing.assert_array_equal(initial['mem_n'],tr['memory_counts'][t])
            cost=tr['native_costs'][t];assert cost[2]==(2 if t>=100 and arm in ('gain','utility') else 1) and cost[3]==16*cost[2] and cost[4]==cost[2] and cost[5]==cost[2]*224*8
            assert cost[2]+tr['observer_costs'][t,2]==2 and tr['candidate_commit_error'][t]==0
        for k,v in [('counts',counts),('loga',loga),('ema',ema),('last',last),('owner',owner)]:np.testing.assert_array_equal(v,state[k])
        for k in ('mem_z','mem_y','mem_t','mem_n'):np.testing.assert_array_equal(initial[k],state[k])
        for e in ev:
            event_count+=1;es=dict(theta=np.array(e['theta']),ids=np.array(e['identities']));mat=n.competence_matrix(es,stream.ez,stream.ey,'homogeneous','v4_derived')
            np.testing.assert_allclose(mat,e['matrix'],rtol=0,atol=1e-14);np.testing.assert_array_equal([mat[e['servers'][s],e['targets'][s]] for s in range(4)],e['served'])
        res=row['resources'];assert res['parameters']==448 and res['committed_updates']==900 and res['total_observed_examples']==28800 and res['assessment_observations']==14400 and res['replay_gradient_updates']==0 and res['memory_example_allowance']==128
        assert res['memory_data_bytes']==13312 and res['memory_metadata_bytes']==1056
        for j,k in enumerate(COSTS):assert res['native_'+k]==int(tr['native_costs'][:,j].sum()) and res['observer_'+k]==int(tr['observer_costs'][:,j].sum())
        saved[key]=(state,tr,ev)
    for c in PLAN['conditions']:
        for env in lock['environments']['environments']:
            for init in PLAN['initializations']:assert len({starts[c,env['seed'],init,a] for a in ARMS})==1
    for env in lock['environments']['environments']:
        for init in PLAN['initializations']:
            for a in ARMS:
                x=saved['unchanged',env['seed'],init,a];y=saved['changed',env['seed'],init,a]
                for k in x[1]:
                    if not k.endswith('_cpu'):np.testing.assert_array_equal(x[1][k][:400],y[1][k][:400])
                assert x[2][:24]==y[2][:24]
    manifest=read(out/'manifest.json');assert manifest['cumulative_experiment_cpu_seconds']<7200 and manifest['unresolved_reservation_seconds']==0
    assert manifest['unique_gradient_updates']==79200 and manifest['conceptual_trajectory_updates']==86400
    pre=read(BASE/'preflight/manifest.json');assert abs(manifest['cumulative_experiment_cpu_seconds']-manifest['actual_phase_worker_cpu_seconds']-pre['actual_phase_worker_cpu_seconds']-PLAN['aborted_preflight_cpu_reserve'])<1e-8
    for p in ('preflight','reporting'):
        for f in (BASE/p/'cells').glob('*/summary.json'):
            cell=read(f)
            for name,h in cell['file_hashes'].items():assert sha(f.parent/name)==h
    old=0
    for entry in subprocess.check_output(['git','ls-tree','-rz',PREVIOUS],cwd=ROOT).split(b'\0'):
        if not entry:continue
        header,path=entry.split(b'\t',1);mode,kind,oid=header.split();assert kind==b'blob';contents=(ROOT/path.decode()).read_bytes()
        assert hashlib.sha1(b'blob '+str(len(contents)).encode()+b'\0'+contents).hexdigest()==oid.decode(),path.decode();old+=1
    for name,count in [('event_metrics',5184),('candidate_diagnostics',76800),('choice_diagnostics',38400)]:
        with (out/(name+'.csv')).open() as f:assert sum(1 for _ in csv.DictReader(f))==count
    result=dict(passed=True,reporting_runs=96,events_verified_from_weights=event_count,branch_groups_byte_identical=24,condition_pairs_identical_before_drift=48,rounds_reconstructed=86400,preview_rounds_reconstructed=preview_rounds,all_raw_hashes_verified=True,source_archives_match_lock=True,FIFO_reconstructed_from_observed_assessments=True,matched_costs_verified=True,previous_commit=PREVIOUS,previous_files_byte_preserved=old,source_hash=lock['source_hash'],charged_experiment_cpu_seconds=manifest['cumulative_experiment_cpu_seconds'],completed_experiment_cpu_seconds=manifest['actual_phase_worker_cpu_seconds']+pre['actual_phase_worker_cpu_seconds'],archived_prior_attempts_cpu_charge=PLAN['aborted_preflight_cpu_reserve'],archived_unmeasured_attempt_reserve=360)
    if args.delivery:
        delivery=read(HERE/'DELIVERY_MANIFEST.json')
        for name,h in delivery['files'].items():assert sha(ROOT/name)==h,name
        assert read(BASE/'verification_final.json')==result;print(json.dumps(dict(result,delivery_files_verified=len(delivery['files'])),indent=2))
    else:save(BASE/'verification_final.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
