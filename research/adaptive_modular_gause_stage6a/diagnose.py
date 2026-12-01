"""Read existing snapshots, reconstruct one recorded direction, never advance a learner."""
import argparse,csv,gzip,json,time
from collections import Counter
import numpy as np
from research.neural_pilot import core as n
from research.adaptive_modular_gause_stage5a.learner import Learner,MASK
from research.adaptive_modular_gause_stage5a.environment import Environment,SCHEDULE,PARENTS
from research.adaptive_modular_gause.core.update_rules import direction,clip
from .common import ROOT,PRIOR,sha,save,readlines
from .projection_diagnostic import project,normalized,norm,TOL

def phase(t):
    v=t//100
    return 'common_acquisition' if v==0 else 'initial_BCD' if v<4 else 'A1_acquisition' if v==4 else 'A1_dormant' if v<9 else 'A1_return' if v==9 else 'late_A0_B'
def writecsv(path,rows):
    with gzip.open(path,'wt',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n');writer.writeheader();writer.writerows(rows)
def mse(theta,z,y):return float(np.mean((n.forward(theta,z,MASK)-y)**2))

def one_run(path,output):
    if output.exists():raise ValueError('Refusing overwrite '+str(output))
    output.mkdir(parents=True);start=time.process_time();summary=json.loads((path/'summary.json').read_text());identity=summary['identity']
    env=Environment(identity['environment']);probes=env.probes(2048);trace=readlines(path/'trace.jsonl.gz');source_hash=sha(path/'checkpoints.npz')
    boundaries=json.loads((path/'boundaries.json').read_text());first_a1=next(b for b in boundaries if b['visit']==4 and b['when']=='after')
    history=[r['winner'] for r in trace[450:500]];ct=Counter(history);recipient=next(i for i in history[::-1] if ct[i]==max(ct.values()))
    acquisition=dict(a1_last50_recipient=recipient,a1_acquisition_winners=dict(Counter(r['winner'] for r in trace[400:500])),
        a1_best_expert_end_acquisition=int(np.argmin(np.array(first_a1['losses'])[:,4])),a1_end_acquisition_best=first_a1['best'][4])
    rows=[];states=[];full=[];arrays=[];counts=Counter()
    # All-step history counts use existing traces, without gradients at missing states.
    for visit in range(12):
        rr=trace[visit*100:(visit+1)*100]
        for cap in range(5):
            inactive=[r for r in rr if r['capability']!=cap and r['protection'][cap]>=0]
            if not inactive:continue
            eligible=[r for r in inactive if r['protection'][cap]==r['winner']]
            full.append(dict(**identity,visit=visit,phase=phase(visit*100),capability=cap,inactive_steps=len(inactive),
                eligible_steps=len(eligible),actual_sampled_steps=sum(cap in r['sample_capabilities'] for r in eligible),
                actual_sampled_examples=sum(r['sample_capabilities'].count(cap) for r in eligible),
                historical_recipient_updates=sum(r['winner']==r['protection'][cap] for r in inactive)))
    with np.load(path/'checkpoints.npz') as cp:
        assert len(cp['theta'])==120
        for j in range(119):
            t=(j+1)*10;rec=trace[t];cap=rec['capability'];winner=rec['winner']
            saved={k:np.array(cp[k][j],copy=True) for k in cp.files};obj=Learner.restore(identity['initialization'],identity['rule'],saved)
            frozen=obj.theta.copy();obj.observe(cap);obj.e.validate()
            assert obj.e.g['pointers'].tolist()==rec['pointers'] and obj.e.cap['protection'].tolist()==rec['protection']
            assert obj.server(cap)==rec['server']
            z,y,qz,qy=env.packet(t);counts['historical_current_examples_reconstructed']+=16
            losses=[mse(th,z,y) for th in obj.theta];assert np.allclose(losses,rec['training_losses'],rtol=0,atol=1e-12)
            g=n.gradient(obj.theta[winner],z,y,MASK);counts['current_gradient_calculations']+=1;counts['current_gradient_examples']+=16
            samples,which=obj.sample(winner,cap,t)
            if identity['rule']=='agem':
                assert samples['id'].tolist()==rec['sample_ids'] and which.tolist()==rec['sample_capabilities']
            selected=sorted(set(which.tolist()));H=[];weights=[];sample_map={}
            for s in selected:
                subset=samples[which==s];H.append(n.gradient(obj.theta[winner],subset['z'],subset['y'],MASK));weights.append(len(subset)/len(samples));sample_map[s]=subset
                counts['separate_history_gradient_calculations']+=1;counts['separate_history_gradient_examples']+=len(subset)
            H=np.array(H).reshape(-1,224);weights=np.array(weights);aggregate=None
            if len(samples):
                aggregate=n.gradient(obj.theta[winner],samples['z'],samples['y'],MASK)
                counts['aggregate_history_gradient_calculations']+=1;counts['aggregate_history_gradient_examples']+=len(samples)
                assert np.allclose(aggregate,weights@H,rtol=1e-11,atol=1e-12)
            av,ainfo=direction(g,aggregate,'agem');actual=g if identity['rule']=='sgd' else av
            assert np.isclose(norm(g),rec['gradient_norm'],rtol=1e-11,atol=1e-12)
            assert np.isclose(norm(actual),rec['direction_norm'],rtol=1e-11,atol=1e-12)
            update,_,clipped=clip(actual,10.);assert clipped==rec['clipped']
            gem,info=project(g,H);counts['qp_active_subsets_tested']+=info['candidates_tested'];counts['qp_calls']+=1
            A,length,keep=normalized(H);adots=A@av;gdots=A@gem
            gnorm=norm(g);anorm=norm(av);vnorm=norm(gem);tol=TOL*max(1.,anorm)
            munit=None if aggregate is None or norm(aggregate)==0 else aggregate/norm(aggregate)
            aggregate_dot=0. if munit is None else float(munit@av)
            assert aggregate_dot>=-tol
            if len(A):assert gdots.min()>=-TOL*max(1.,vnorm)
            state=dict(**identity,t=t,phase=phase(t),active_capability=cap,winner=winner,eligible_capabilities=len(selected),sample_size=len(samples),
                g_norm=gnorm,agem_norm=anorm,gem_norm=vnorm,actual_clipped=clipped,aggregate_normalized_dot=aggregate_dot,
                cancellation_any=bool(len(A) and np.any(adots<-tol)),agem_energy=float(av@av/(g@g)) if gnorm else None,
                gem_energy=float(gem@gem/(g@g)) if gnorm else None,agem_descent=float(g@av/(g@g)) if gnorm else None,
                gem_descent=float(g@gem/(g@g)) if gnorm else None,gem_near_zero=bool(vnorm<=TOL*max(1.,gnorm)),
                **{k:v for k,v in info.items() if k!='normalized_dual'})
            states.append(state)
            padded=np.zeros((4,224));padded[:len(H)]=H;ids=np.full(4,-1);ids[:len(selected)]=selected;ww=np.zeros(4);ww[:len(weights)]=weights
            arrays.append(dict(g=g,H=padded,capabilities=ids,weights=ww,agem=av,gem=gem,actual=update,dual=np.pad(info['normalized_dual'],(0,4-len(H)))))
            # Temporary expression for the already-recorded update; never committed or reused.
            shadow=obj.theta[winner]-.03*update
            assert np.isclose(mse(shadow,qz[:8],qy[:8]),rec['score_post'],rtol=1e-11,atol=1e-12)
            counts['recorded_postscore_examples']+=8
            seen=[s for s in range(5) if obj.e.cap[s]['zero_count']>0 and s!=cap]
            for s in seen:
                protector=int(obj.e.cap[s]['protection']);eligible=protector==winner;subset=sample_map.get(s);h=H[selected.index(s)] if s in selected else None
                ez,ey=probes[s];evaluated=np.array([mse(th,ez,ey) for th in obj.theta]);q=n.gradient(obj.theta[winner],ez,ey,MASK)
                after=mse(shadow,ez,ey);after_population=evaluated.copy();after_population[winner]=after
                counts['probe_gradient_calculations']+=1;counts['probe_gradient_examples']+=len(ey);counts['probe_forward_examples']+=3*len(ey)
                qn=norm(q);hn=0. if h is None else norm(h);row=dict(**identity,t=t,phase=phase(t),active_capability=cap,capability=s,winner=winner,
                    protector=protector,eligible=eligible,sampled=h is not None,actual_replay_used=identity['rule']=='agem' and h is not None,
                    sample_count=0 if subset is None else len(subset),sample_fraction=0 if subset is None else len(subset)/len(samples),
                    stored_count=int(obj.e.cap[s]['count'][0]),stored_distinct_batches=len(set((obj.e.replay[s,:obj.e.cap[s]['count'][0]]['id']//64).tolist())),
                    sample_distinct_batches=0 if subset is None else len(set((subset['id']//64).tolist())),
                    sample_max_age=None if subset is None else int(t-np.min(subset['id']//64)),
                    protection_matches_best=bool(protector==int(evaluated.argmin())),best_expert=int(evaluated.argmin()),
                    history_norm=None if h is None else hn,probe_norm=qn,
                    h_dot_g=None if h is None else float(h@g),h_dot_agem=None if h is None else float(h@av),h_dot_actual=None if h is None else float(h@update),h_dot_gem=None if h is None else float(h@gem),
                    q_dot_actual=float(q@update),q_dot_agem=float(q@av),q_dot_gem=float(q@gem),
                    sampled_conflict_before=None if h is None else bool(hn>0 and h@g/hn<-TOL*max(1.,gnorm)),
                    sampled_conflict_agem=None if h is None else bool(hn>0 and h@av/hn<-tol),
                    sampled_conflict_actual=None if h is None else bool(hn>0 and h@update/hn<-TOL*max(1.,norm(update))),
                    probe_conflict_actual=bool(qn>0 and q@update/qn<-TOL*max(1.,norm(update))),
                    probe_conflict_agem=bool(qn>0 and q@av/qn<-tol),probe_conflict_gem=bool(qn>0 and q@gem/qn<-TOL*max(1.,vnorm)),
                    probe_before=float(evaluated[winner]),probe_delta=after-float(evaluated[winner]),population_before=float(evaluated.min()),population_delta=float(after_population.min()-evaluated.min()),
                    finite_probe_damage=bool(after-evaluated[winner]>TOL*max(1.,evaluated[winner])),
                    finite_probe_transfer=bool(after-evaluated[winner]<-TOL*max(1.,evaluated[winner])),
                    sampled_finite_delta=None,sampled_finite_damage=None)
                if subset is not None:
                    before=mse(obj.theta[winner],subset['z'],subset['y']);delta=mse(shadow,subset['z'],subset['y'])-before
                    row['sampled_finite_delta']=delta;row['sampled_finite_damage']=bool(delta>TOL*max(1.,before));counts['sampled_loss_forward_examples']+=2*len(subset)
                rows.append(row)
            assert np.array_equal(obj.theta,frozen),'Diagnostic must not change weights'
    np.savez_compressed(output/'geometry.npz',**{k:np.stack([a[k] for a in arrays]) for k in arrays[0]})
    for name,data in (('capabilities',rows),('states',states),('full_trace_counts',full)):writecsv(output/(name+'.csv.gz'),data)
    assert sha(path/'checkpoints.npz')==source_hash
    save(output/'summary.json',dict(identity=identity,source_checkpoint_sha256=source_hash,states=len(states),capability_rows=len(rows),
        acquisition=acquisition,observer_counts=dict(counts),committed_updates=0,new_training_examples=0,cpu_seconds=time.process_time()-start,
        files={p.name:sha(p) for p in output.iterdir()}))
    print(json.dumps(dict(run=path.name,states=len(states),cpu_seconds=time.process_time()-start)),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['profile','offline']);a=parser.parse_args()
    phase_name='preflight' if a.mode=='profile' else 'reporting'
    if a.mode=='offline':
        lock=json.loads((ROOT/'configs/source_lock.json').read_text())
        for p,h in lock['files'].items():assert sha(ROOT.parents[1]/p)==h,p
        assert json.loads((ROOT/'verification/profile.json').read_text())['fits_budget']
        save(ROOT/'results/offline_start.json',dict(started_unix=time.time(),source_lock_sha256=sha(ROOT/'configs/source_lock.json')))
    paths=[]
    for path in sorted((PRIOR/'results'/phase_name).iterdir()):
        if not path.name.startswith('calibration_'):continue
        i=json.loads((path/'summary.json').read_text())['identity']
        if i['policy'] in ('balanced','nonempty'):paths.append(path)
    assert len(paths)==(4 if a.mode=='profile' else 96)
    for path in paths:one_run(path,ROOT/'results'/a.mode/path.name)
if __name__=='__main__':main()
