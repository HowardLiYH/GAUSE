"""Offline reconstruction of the 24 new trajectories and reused-record contract."""
import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime
import numpy as np
from .core import c,n,CFG,BATCH,FreshAssessments,data_digest
from .study import ROOT,HERE,BASE,PREVIOUS,PLAN,read,save,sha,lock_design,baseline_rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--delivery',action='store_true');args=parser.parse_args();lock=lock_design();out=BASE/'reporting'
    if args.delivery:
        delivery=read(HERE/'DELIVERY_MANIFEST.json')
        for name,h in delivery['files'].items():assert sha(ROOT/name)==h,name
        result=read(BASE/'verification_final.json');assert result['passed'] and result['source_hash']==lock['source_hash'];print(json.dumps(dict(result,delivery_files_verified=len(delivery['files'])),indent=2));return
    rows=[json.loads(x) for x in (out/'runs.jsonl').read_text().splitlines()];assert len(rows)==24 and len({r['run_id'] for r in rows})==24
    start=read(out/'start_lock.json');assert start['design_sha256']==sha(BASE/'design_lock.json') and start['compatibility_sha256']==sha(BASE/'baseline_compatibility.json')
    assert datetime.fromisoformat(read(BASE/'lock_timestamp.json')['time'])<=datetime.fromisoformat(start['time'])
    for name,h in lock['source_files'].items():assert sha(BASE/'source'/name)==h
    saved={};events_checked=0;assessment_checks=0;streams={};previous_baselines={r['run_id']:r for r in baseline_rows()}
    for row in rows:
        ident=row['identity'];env=ident['environment_seed'];seed=ident['initialization_seed'];condition=ident['condition'];key=(condition,env,seed);folder=out/'runs'/row['run_id'];assert read(folder/'summary.json')==row
        for name,h in row['file_hashes'].items():assert sha(folder/name)==h
        state,tr,ev,meta=c.load_checkpoint(folder/'checkpoint.npz');assert meta==ident and ev==read(folder/'events.json')
        with np.load(folder/'trace.npz',allow_pickle=False) as z:
            assert set(z.files)==set(tr)
            for k in tr:np.testing.assert_array_equal(z[k],tr[k]);assert np.isfinite(tr[k]).all()
        fork=read(folder/'fork.json');parent=previous_baselines[ident['parent_run_id']];assert parent['identity']['arm']=='utility' and fork['parent_run_id']==parent['run_id']
        prefix=ROOT/fork['prefix_path'];assert sha(prefix)==sha(folder/'branch_start.npz')==fork['prefix_sha256'];ps,pt,pe,_=c.load_checkpoint(prefix)
        assert ps['t']==100 and state['t']==900 and state['counts'].sum()==900 and len(ev)==54 and ev[:6]==pe
        for k in pt:np.testing.assert_array_equal(tr[k][:100],pt[k][:100])
        if (condition,env) not in streams:streams[condition,env]=n.Stream(env,condition=='changed',CFG)
        stream=streams[condition,env];assert stream.hash==ident['stream_hash'] and c.summarize(stream,tr,ev)==row['metrics'];sampler=FreshAssessments(stream);tape=c.tapes(seed,900)
        assert sha(ROOT/fork['tape_path'])==fork['tape_sha256'] and fork['next_random_index']==100
        with np.load(ROOT/fork['tape_path'],allow_pickle=False) as z:
            for k in tape:np.testing.assert_array_equal(z[k],tape[k])
        initial=c.new_state(seed);ema=initial['ema'].copy();loga=initial['loga'].copy();counts=np.zeros((2,4),dtype=int);seen=np.zeros(4,dtype=bool);last=np.full(4,-1,dtype=int);weights={}
        for e in ev:
            events_checked+=1;es=dict(theta=np.array(e['theta']),ids=np.array(e['identities']));mat=n.competence_matrix(es,stream.ez,stream.ey,'homogeneous','v4_derived');np.testing.assert_allclose(mat,e['matrix'],rtol=0,atol=1e-14)
            np.testing.assert_array_equal([mat[e['servers'][s],e['targets'][s]] for s in range(4)],e['served']);t=e['block']*100+e['updates']
            if 100<=t<900:weights[t]=es['theta']
        for t in range(900):
            r=int(stream.regimes[t]);block=t//100;server=n.choose_server(dict(ema=ema,ids=state['ids']),r,tape['serving'][t]);assert server==tr['server_id'][t] and tr['loss'][t]==tr['all_loss'][t,server]
            servers=[n.choose_server(dict(ema=ema,ids=state['ids']),s,tape['serving'][t]) for s in range(4)];targets=n.current_targets(block,condition=='changed');ema[:,r]=(1-CFG.ema_rate)*ema[:,r]+CFG.ema_rate*tr['all_loss'][t]
            g,d,u,delta,transfer=c.objective(tr['diagnostic_before'][t][:,targets],tr['reference_after'][t][:,:,targets],r,seen)
            for name,v in [('gain',g),('damage',d),('utility',u),('delta',delta),('transfer',transfer)]:np.testing.assert_array_equal(v,tr['reference_'+name][t])
            assert n.choose(u,state['ids'],tape['allocation'][t],True)==tr['reference_utility_id'][t]
            if t<100:win=0;loga[win,r]+=CFG.eta*tr['q_post'][t];loga[win]-=n._logsumexp(loga[win])
            else:
                data=sampler.at(t,r,seen);np.testing.assert_array_equal(data_digest(data),tr['assessment_digest'][t]);sizes=np.array([len(data[s][1]) if s in data else 0 for s in range(4)]);np.testing.assert_array_equal(sizes,tr['assessment_sizes'][t]);assert sizes.sum()==tr['privileged_examples'][t]
                before=tr['assessment_before'][t];after=tr['assessment_after'][t];g,d,u,delta,transfer=c.objective(before,after,r,seen)
                for name,v in [('gain',g),('damage',d),('utility',u),('delta',delta),('transfer',transfer)]:np.testing.assert_array_equal(v,tr['estimated_'+name][t])
                win=n.choose(u,state['ids'],tape['allocation'][t],True);assert win==tr['utility_id'][t] and n.choose(g,state['ids'],tape['allocation'][t],True)==tr['gain_id'][t]
                assert tr['all_negative'][t]==int(u.max()<0);np.testing.assert_array_equal(before[:,r]-after[np.arange(2),np.arange(2),r],tr['individual_gain'][t])
                inactive=seen.copy();inactive[r]=False;pd=tr['practical_delta'][t];np.testing.assert_array_equal(tr['practical_gain'][t],-pd[:,r]);np.testing.assert_array_equal(tr['practical_damage'][t],np.maximum(pd[:,inactive],0).sum(axis=1));np.testing.assert_array_equal(tr['practical_utility'][t],tr['practical_gain'][t]-tr['practical_damage'][t])
                assert tr['practical_utility_id'][t]==n.choose(tr['practical_utility'][t],state['ids'],tape['allocation'][t],True)
                if t in weights:
                    theta=weights[t];cost=np.zeros(len(c.COSTS),dtype=int);pb=c.assessment(dict(theta=theta,ids=state['ids']),data,cost);np.testing.assert_allclose(pb,before,rtol=0,atol=1e-14)
                    for j in range(2):
                        mask=n.activation_mask('homogeneous',False,j);candidate,_,_=c.candidate(theta[j],stream.z[t],stream.y[t],mask,CFG)
                        for s,(z,y) in data.items():np.testing.assert_allclose(np.mean((n.forward(candidate,z,mask)-y)**2),after[j,j,s],rtol=0,atol=1e-14)
                    assessment_checks+=1
                assert tr['native_costs'][t,2]==2 and tr['native_costs'][t,8]==0 and tr['observer_costs'][t,2]==0
            assert win==tr['winner_id'][t];counts[win,r]+=1;last[r]=win;seen[r]=True
            for a,b in [(ema,tr['ema'][t]),(loga,tr['loga'][t]),(last,tr['assignment'][t]),(ps['owner'],tr['declared_map'][t])]:np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(tr['reference_after'][t,win],tr['diagnostic_after'][t]);np.testing.assert_array_equal([tr['diagnostic_after'][t,servers[s],targets[s]]-tr['diagnostic_before'][t,servers[s],targets[s]] for s in range(4)],tr['dormant_delta'][t])
            c.append_memory(initial,r,stream.qz[t],stream.qy[t],t);np.testing.assert_array_equal(initial['mem_n'],tr['memory_counts'][t]);assert tr['candidate_commit_error'][t]==0
        for k,v in [('counts',counts),('ema',ema),('loga',loga),('last',last)]:np.testing.assert_array_equal(v,state[k])
        for k in ('mem_z','mem_y','mem_t','mem_n'):np.testing.assert_array_equal(initial[k],state[k])
        costs=row['resources'];assert costs['additional_privileged_observations']==742400 and costs['total_observed_examples']==771200 and costs['new_committed_updates']==800 and costs['replay_gradient_updates']==0
        assert costs['native_gradients']==1700 and costs['native_forward_examples']==3012800 and costs['persistent_numeric_bytes']==18320
        for j,k in enumerate(c.COSTS):assert costs['native_'+k]==tr['native_costs'][:,j].sum() and costs['observer_'+k]==tr['observer_costs'][:,j].sum()
        saved[key]=tr
    for env in PLAN['environments']:
        for seed in PLAN['initializations']:
            a=saved['unchanged',env,seed];b=saved['changed',env,seed]
            for k in a:
                if not k.endswith('_cpu'):np.testing.assert_array_equal(a[k][:400],b[k][:400])
    manifest=read(out/'manifest.json');assert manifest['cumulative_charge']<7200 and manifest['unresolved_reservations']==0 and manifest['controls_rerun']==0 and manifest['new_committed_updates']==19200
    previous=0
    for entry in subprocess.check_output(['git','ls-tree','-rz',PREVIOUS],cwd=ROOT).split(b'\0'):
        if not entry:continue
        header,path=entry.split(b'\t',1);_,kind,oid=header.split();assert kind==b'blob';content=(ROOT/path.decode()).read_bytes();assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==oid.decode(),path.decode();previous+=1
    for name,count in [('event_metrics',6480),('candidate_diagnostics',115200),('choice_diagnostics',57600)]:
        with (out/(name+'.csv')).open() as f:assert sum(1 for _ in csv.DictReader(f))==count
    result=dict(passed=True,new_trajectories=24,reused_baselines=96,controls_rerun=0,conceptual_rounds_reconstructed=21600,new_preview_decisions_reconstructed=19200,new_evaluation_matrices_recomputed=events_checked,assessment_states_recomputed_from_saved_weights=assessment_checks,shared_A_copies_verified=24,condition_pairs_identical_before_drift=12,fresh_assessment_batches_reconstructed=True,all_raw_hashes_verified=True,all_source_hashes_verified=True,baseline_compatibility_verified=True,previous_files_byte_preserved=previous,previous_commit=PREVIOUS,source_hash=lock['source_hash'],new_experiment_cpu_seconds=manifest['worker_cpu_seconds'],cumulative_charge=manifest['cumulative_charge'])
    save(BASE/'verification_final.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
