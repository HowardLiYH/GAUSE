"""Analyze archived parameters and traces, with no simulated learning steps."""
from .common import *
from .geometry import inspect_snapshot
import argparse
from collections import defaultdict,Counter


def analyze(stage,limit=None):
    origin,items=runs(stage)
    if limit:items=[r for r in items if r['identity']['system']=='matching' and r['identity']['rule']=='agem'][:limit]
    label=stage if limit is None else stage+'_preflight'
    out=BASE/label
    assert not out.exists(), 'Preserve completed/failed attempts; do not silently overwrite'
    out.mkdir()
    writers={name:Writer(out/(name+'.csv.gz')) for name in ('capabilities','verification','opportunities','episodes')}
    totals=Counter();groups=defaultdict(Counter);streams={};legacy=Counter();errors=[]
    input_hashes={};work=Counter();episode_groups=defaultdict(list)
    for run_index,row in enumerate(items):
        identity=row['identity'];env=identity['environment']['seed'];cond=identity['condition']
        run_id=row['run_id'];path=origin/'runs'/run_id/'checkpoint.npz'
        input_hashes[str(path.relative_to(ROOT))]=sha(path)
        assert sha(path)==row['file_hashes']['checkpoint.npz']
        state,trace,records,_=load_checkpoint(path)
        events=records if isinstance(records,list) else records['evaluations']
        key=(env,cond)
        if key not in streams:streams[key]=old.n.Stream(env,cond=='changed',old.CFG)
        stream=streams[key];assert stream.hash==identity['stream_hash']
        zero=np.mean(stream.ey**2,axis=1)
        common=dict(stage=stage,environment=env,group=identity['environment']['group'],condition=cond,
            system=identity['system'],rule=identity['rule'],initialization=identity['initialization'],run_id=run_id)
        focus=identity['system']=='matching' and identity['rule'] in ('sgd','agem')
        if stage=='stage2':
            for event in events:
                if event['t']<400:continue
                for r,target in enumerate(event['targets']):
                    if r==event['regime'] or event['protection'][r]<0:continue
                    losses=np.array(event['matrix'])[:,target]
                    legacy['records']+=1;legacy['close']+=int(np.ptp(losses)/zero[target]<=.05)
        tape=old.tapes(identity['initialization'],900) if focus else None
        reuse=Counter()
        for event in snapshots(events):
            t=event['t'];theta=np.array(event['theta']);theta.flags.writeable=False;before=theta.tobytes()
            matrix=np.array(event['matrix']);ids=event['identities'];ema=trace['ema'][t-1]
            owners=trace['protection_map'][t] if t<900 else state['protection']
            current=int(stream.regimes[min(t,899)]);active_target=current_target(stream,min(t,899),current)
            geometric={}
            if focus and t<900:
                for cap in (32,16):
                    entries,usage=inspect_snapshot(stream,trace,event,tape,cap);work.update(usage)
                    geometric.update({(g['task'],cap):g for g in entries})
                totals['gradient_snapshots']+=1
            for target in capabilities(stream,t):
                task=target if target<4 else 0;loss=matrix[:,target];owner=int(owners[task]);oi=ids.index(owner) if owner>=0 else -1
                alt=1-oi if oi>=0 else -1;server=reliable_server(ema,task)
                inactive=target!=active_target
                current_version=target==current_target(stream,min(t,899),task)
                old_version=target==0 and stream.changed and t>400
                future_needed=bool(owner>=0 and t<900 and np.any((trace['winner_id'][t:min(t+100,900)]==owner)&(stream.regimes[t:min(t+100,900)]!=task)))
                estimates={}
                if focus:
                    qzero,qcount=baseline(stream,t,task)
                    for size in SIZES:
                        z,y,data_ids=past(stream,t,task,size,True)
                        marker=(task,size,int(data_ids[-1]))
                        reuse[marker]+=1
                        losses=assess(theta,z,y);work['assessment_forward_examples']+=2*len(y)
                        estimates[size]=(losses,qzero,len(y),t-1-int(data_ids[-1]//16),reuse[marker],qcount)
                for fraction in FRACTIONS:
                    adequate=loss<=fraction*zero[target];category=classify(loss,zero[target],fraction)
                    relative=bool(alt>=0 and loss[alt]<=loss[oi]+max(.01,.1*loss[oi]))
                    alternate=bool(alt>=0 and adequate[alt]);own_ok=bool(oi>=0 and adequate[oi])
                    retrieved=bool(server>=0 and adequate[server]);receiver_retrieved=bool(alt>=0 and server==alt)
                    record=dict(common,t=t,phase=phase(stream,t),task=task,target=target,threshold=fraction,
                        inactive=inactive,current_version=current_version,old_A_after_drift=old_version,
                        first_loss=float(loss[0]),second_loss=float(loss[1]),zero_reference=float(zero[target]),category=category,
                        adequate_count=int(adequate.sum()),owner=owner,owner_adequate=own_ok,
                        alternate_adequate=alternate,relative_substitute=relative,joint_substitute=alternate and relative,
                        reliable_server=ids[server] if server>=0 else -1,served_adequate=retrieved,
                        retained_unretrieved=bool(adequate.any() and not retrieved),alternate_retrievable=receiver_retrieved,
                        incumbent_needed_next100=future_needed)
                    writers['capabilities'].add(record)
                    if inactive and current_version:
                        gkey=(stage,env,identity['system'],identity['rule'],cond,fraction)
                        group=groups[gkey];group['records']+=1;group[category]+=1
                        for k in ('owner_adequate','alternate_adequate','relative_substitute','joint_substitute','retained_unretrieved','alternate_retrievable','incumbent_needed_next100'):
                            group[k]+=int(record[k])
                        group['owner_known']+=int(owner>=0)
                        episode_groups[(run_id,target,fraction)].append((t,bool(adequate.all()),phase(stream,t),common))
                    if focus:
                        for size,(estimated,qzero,count,age,uses,qcount) in estimates.items():
                            ca=estimated<=fraction*qzero
                            # Same causal epsilon on independent probes isolates loss-estimation error.
                            truth_same=loss<=fraction*qzero
                            causal_alt=bool(alt>=0 and ca[alt]);truth_alt=alternate
                            ca_relative=bool(alt>=0 and estimated[alt]<=estimated[oi]+max(.01,.1*estimated[oi]))
                            writers['verification'].add(dict(common,t=t,phase=phase(stream,t),task=task,target=target,
                                inactive=inactive,current_version=current_version,old_A_after_drift=old_version,
                                threshold=fraction,assessment_capacity=size,actual_examples=count,data_age=age,repeated_buffer_queries=uses,
                                causal_zero=qzero,zero_reference_examples=qcount,first_estimate=float(estimated[0]),second_estimate=float(estimated[1]),
                                both_estimated=bool(ca.all()),both_independent=bool(adequate.all()),both_independent_same_epsilon=bool(truth_same.all()),
                                alternate_estimated=causal_alt,alternate_independent=truth_alt,
                                false_substitute=causal_alt and not truth_alt,missed_substitute=truth_alt and not causal_alt,
                                joint_estimated=causal_alt and ca_relative,joint_independent=alternate and relative,
                                owner_known=owner>=0,loss_ratio_error=float(np.mean(np.abs(estimated/qzero-loss/zero[target])))))
                        if inactive and current_version and t<900 and (task,32) in geometric:
                            for cap in (32,16):
                                g=geometric[task,cap]
                                assert g['incumbent']==owner
                                est,cz,*_=estimates[16]
                                causal_both=bool(np.all(est<=fraction*cz))
                                causal_joint=bool(causal_both and est[alt]<=est[oi]+max(.01,.1*est[oi]))
                                qualified=bool(own_ok and alternate and relative and g['meaningful_release'])
                                actionable=qualified and receiver_retrieved
                                writers['opportunities'].add(dict(common,t=t,phase=phase(stream,t),target=target,threshold=fraction,
                                    **g,incumbent_adequate=own_ok,alternate_adequate=alternate,
                                    relative_acceptable=relative,receiver_retrievable=receiver_retrieved,
                                    evaluator_qualified=qualified,evaluator_actionable=actionable,
                                    causal_joint_verified=causal_joint,causal_candidate=bool(causal_joint and receiver_retrieved and g['meaningful_release']),
                                    causal_false_candidate=bool(causal_joint and receiver_retrieved and g['meaningful_release'] and not (own_ok and alternate and relative)),
                                    receiver_old_loss=float(loss[alt]),incumbent_old_loss=float(loss[oi])))
            assert theta.tobytes()==before
            totals['snapshots']+=1
        totals['runs']+=1;totals['focus_runs']+=int(focus)
        if (run_index+1)%48==0:print(label,run_index+1,'/',len(items),'runs inspected',flush=True)
    # Sampled episodes; do not fill gaps with invented continuous capability.
    for (run_id,target,fraction),observations in episode_groups.items():
        observations.sort();start=None
        def close(end_index,ended):
            segment=observations[start:end_index]
            if not segment:return
            gaps=np.diff([x[0] for x in segment])
            writers['episodes'].add(dict(segment[0][3],target=target,threshold=fraction,
                start=segment[0][0],end=segment[-1][0],observed_span=segment[-1][0]-segment[0][0],
                sampled_positive_points=len(segment),maximum_sampling_gap=int(gaps.max()) if len(gaps) else 0,
                left_censored=start==0,right_censored=not ended,start_phase=segment[0][2]))
        for j,value in enumerate(observations):
            if value[1] and start is None:start=j
            if not value[1] and start is not None:close(j,True);start=None
        if start is not None:close(len(observations),False)
    env_writer=Writer(out/'environment_capabilities.csv')
    categories=('similar_adequate','unequal_adequate','unique','similar_inadequate','unequal_inadequate')
    for key,count in sorted(groups.items()):
        assert sum(count[c] for c in categories)==count['records']
        fields=categories+('owner_known','owner_adequate','alternate_adequate','relative_substitute','joint_substitute','retained_unretrieved','alternate_retrievable','incumbent_needed_next100')
        env_writer.add(dict(zip(('stage','environment','system','rule','condition','threshold'),key),records=count['records'],**{k:count[k] for k in fields}))
    env_writer.close()
    for writer in writers.values():writer.close()
    if stage=='stage2' and limit is None:assert dict(legacy)==dict(records=19872,close=143),legacy
    save(out/'summary.json',dict(totals=totals,work=work,legacy=legacy,rows={k:w.n for k,w in writers.items()},
        parameter_updates=0,new_trajectories=0,gradient_matching_checked=True,
        limitation='Counterfactuals at saved snapshots only; memory splits do not reconstruct alternative trained trajectories.'))
    save(out/'input_hashes.json',input_hashes)
    print(label,dict(totals),{k:w.n for k,w in writers.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=list(STAGES));parser.add_argument('--limit',type=int);args=parser.parse_args()
    with budget('scan_'+args.stage+('_preflight' if args.limit else ''),1800):analyze(args.stage,args.limit)
