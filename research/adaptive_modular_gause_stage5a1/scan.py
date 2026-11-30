"""Read-only saved-state analysis. No learner construction, update or audit access."""
import gzip,hashlib,json,time,resource
from pathlib import Path
import numpy as np
from research.adaptive_modular_gause_stage5a.state import OBS,CAP,GLOBAL
from research.adaptive_modular_gause_stage5a.environment import Environment
from .core import NAMES,MAPS,estimates,select,costs,best_map,squared_losses,paired_statistics,gap_bin
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];OLD=ROOT.parent/'adaptive_modular_gause_stage5a'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def check_lock():
    lock=json.loads((ROOT/'configs/analysis_lock.json').read_text())
    for name,h in lock['files'].items():assert sha(REPO/name)==h,name
    return lock

def views(raw):
    raw.flags.writeable=False
    return (np.ndarray((5,8),dtype=OBS,buffer=raw,offset=3920),
            np.ndarray((5,),dtype=CAP,buffer=raw,offset=12880),
            np.ndarray((),dtype=GLOBAL,buffer=raw,offset=14160))

def main():
    lock=check_lock();out=ROOT/'results/raw'
    if out.exists():raise ValueError('Refuse to overwrite offline raw analysis')
    out.mkdir();save(ROOT/'results/analysis_start.json',dict(started_unix=time.time(),lock_sha256=sha(ROOT/'configs/analysis_lock.json')))
    counters=dict(states=0,capability_states=0,known_capability_states=0,matching_primary_states=0,
      discovery_forward_examples=0,evaluator_forward_examples=0,historical_map_checks=0,
      reference_losses_checked=0,paired_variance_checks=0,new_updates=0,new_samples=0,audit_reads=0)
    resource_rows=[]
    with gzip.open(out/'competence.jsonl.gz','wt') as cf,gzip.open(out/'matching.jsonl.gz','wt') as mf:
        for path in sorted((OLD/'results/development').iterdir()):
            summary=json.loads((path/'summary.json').read_text());env=summary['environment'];init=summary['initialization'];rule=summary['rule']
            for file,h in summary['files'].items():assert sha(path/file)==h
            trace=[json.loads(x) for x in gzip.open(path/'trace.jsonl.gz','rt')]
            ar=[json.loads(x) for x in gzip.open(path/'assessments.jsonl.gz','rt')]
            with np.load(path/'checkpoints.npz',allow_pickle=False) as f:cp={k:f[k] for k in f.files}
            original_theta_hash=hashlib.sha256(cp['theta'].tobytes()).hexdigest()
            original_evidence_hash=hashlib.sha256(cp['evidence'].tobytes()).hexdigest()
            cp['theta'].flags.writeable=False
            probes=Environment(env).probes(2048) # Exact same original seed/domain/size, never new samples.
            counts=np.zeros(5,dtype=int);previous=-1;cursor=0;b_cost=0;hybrid_cost=0;primary_n=0
            identity=dict(environment=env,initialization=init,rule=rule)
            for j in range(120):
                t=(j+1)*10;theta=cp['theta'][j];disc,cap,g=views(cp['evidence'][j])
                while cursor<t:
                    s=int(trace[cursor]['capability'])
                    if s!=previous:counts[s]+=1;previous=s
                    cursor+=1
                active=int(g['previous']);pointers=g['pointers'].astype(int);incumbent=cp['owner'][j].astype(int)
                assert active==previous and int(g['t'])==t
                known=cap['ema_count']>0;available=cap['count'][:,1]==8
                dm=np.full((5,2),np.nan);reference=np.empty((5,2));pair=[];rpair=[]
                for s in range(5):
                    z,y=probes[s];rs=paired_statistics(np.column_stack([squared_losses(th,z,y) for th in theta]));rpair.append(rs);reference[s]=rs['means']
                    counters['evaluator_forward_examples']+=4096
                    for i in range(2):
                        archived=ar[j*10+s*2+i]
                        assert archived['capability']==s and archived['expert']==i and archived['t']==t
                        assert abs(reference[s,i]-archived['reference_loss'])<1e-12
                        counters['reference_losses_checked']+=1
                    if available[s]:
                        rows=disc[s];ids=rows['id'];assert len(np.unique(ids))==8
                        assert np.all(ids//64<t) and np.all((ids%64>=24)&(ids%64<28))
                        ps=paired_statistics(np.column_stack([squared_losses(th,rows['z'],rows['y']) for th in theta]));dm[s]=ps['means']
                        assert np.allclose(dm[s],cap[s]['mean'],rtol=0,atol=1e-12)
                        assert abs(ps['variance_identity_residual'])<1e-10
                        counters['paired_variance_checks']+=1;counters['discovery_forward_examples']+=16;b_cost+=16
                        if s!=active:hybrid_cost+=16
                        pair.append(ps)
                    else:pair.append(None)
                candidate=estimates(cap['ema'],dm,available,active)
                for s in range(5):
                    observed=bool(known[s]);eligible=bool(known[s] and available[s]);delta=float(reference[s,0]-reference[s,1]);reference_best=int(np.argmin(reference[s]))
                    u=np.random.default_rng(np.random.SeedSequence([init,8400,t*5+s])).random()
                    ages=(t-(disc[s]['id']//64+1).astype('int64')) if available[s] else None
                    ema_age=t-int(cap[s]['ema_time']) if observed else None
                    model_age=(g['revisions'].astype('int64')-cap[s]['ema_revision'].astype('int64')).tolist() if observed else [None,None]
                    result=[]
                    for k,name in enumerate(NAMES):
                        x=candidate[k,s];choice=select(x,u);dh=float(x[0]-x[1]);regret=float(reference[s,choice]-reference[s].min())
                        wrong=bool(abs(delta)>1e-12 and choice!=reference_best)
                        fallback=bool(k>0 and not available[s] and (k==1 or s!=active))
                        result.append(dict(estimator=name,losses=x.tolist(),delta=dh,gap_abs_error=abs(dh-delta),
                            gap_bias=dh-delta,gap_magnitude_error=abs(abs(dh)-abs(delta)),selected=choice,wrong=wrong,
                            selection_regret=regret,wrong_reference_gap=abs(delta) if wrong else None,
                            absolute_errors=np.abs(x-reference[s]).tolist(),signed_errors=(x-reference[s]).tolist(),
                            unavailable_fallback=fallback,active_ema_by_design=bool(k>=2 and s==active)))
                    cf.write(json.dumps(dict(**identity,t=t,capability=s,active=s==active,observed=observed,eligible=eligible,
                       phase='first' if counts[s]==1 else 'recurrence' if counts[s]>1 else 'unobserved',
                       current_phase='first' if counts[active]==1 else 'recurrence',visit_count=int(counts[s]),
                       observation_age=int(ages.max()) if ages is not None else None,ema_elapsed_age=ema_age,
                       model_update_ages=model_age,max_model_age=max(model_age) if observed else None,
                       reference_losses=reference[s].tolist(),reference_delta=delta,reference_gap_bin=gap_bin(abs(delta)),
                       reference_pair_se=rpair[s]['paired_se'],reference_near_tie=bool(abs(delta)<=2*rpair[s]['paired_se']),
                       discovery_pair=pair[s],candidates=result),allow_nan=False)+'\n')
                    counters['capability_states']+=1;counters['known_capability_states']+=int(eligible)
                # Historical reconstruction: use incoming ownership and stored pre-update EMA only.
                incoming=np.array(trace[t-2]['owner']) if t>=2 else np.array([0,1,0,1])
                historical_cost=costs(cap['ema'],pointers,incoming)
                if t<=100:assert trace[t-1]['winner']==0
                else:
                    reconstructed=MAPS[best_map(historical_cost,incoming)]
                    assert np.array_equal(reconstructed,incumbent)
                    assert int(reconstructed[int(cap[active]['parent'])])==trace[t-1]['winner']
                counters['historical_map_checks']+=1
                refcost=costs(reference,pointers,incumbent);refbest=best_map(refcost,incumbent)
                incumbent_index=int(np.flatnonzero(np.all(MAPS==incumbent,axis=1))[0])
                selected=[];candidates=[];parent=int(cap[active]['parent'])
                for k,name in enumerate(NAMES):
                    ec=costs(candidate[k],pointers,incumbent);idx=best_map(ec,incumbent);selected.append(idx)
                    est_gain=float(ec[incumbent_index]-ec[idx]);true_gain=float(refcost[incumbent_index]-refcost[idx])
                    candidates.append(dict(estimator=name,estimated_costs=ec.tolist(),selected_map_index=idx,selected_map=MAPS[idx].tolist(),
                      agrees_last_actual=bool(np.array_equal(MAPS[idx],incumbent)),agrees_reference=bool(refcost[idx]<=refcost.min()+1e-12),
                      current_recipient=int(MAPS[idx,parent]),changes_last_recipient=bool(MAPS[idx,parent]!=trace[t-1]['winner']),
                      cost_mae=float(np.mean(np.abs(ec-refcost))),estimated_gain_over_incumbent=est_gain,
                      reference_gain_over_incumbent=true_gain,gain_error=abs(est_gain-true_gain),
                      assignment_regret=float(refcost[idx]-refcost.min()),reference_selected_cost=float(refcost[idx])))
                for k,x in enumerate(candidates):
                    x['agrees_EMA']=selected[k]==selected[0];x['changes_EMA_recipient']=x['current_recipient']!=candidates[0]['current_recipient']
                primary=bool(t>100 and t%100!=0 and np.all(known[pointers]&available[pointers]))
                mf.write(json.dumps(dict(**identity,t=t,active_capability=active,current_parent=parent,pointers=pointers.tolist(),
                  incumbent=incumbent.tolist(),primary=primary,reference_costs=refcost.tolist(),reference_map_index=refbest,
                  historical_ema_reconstruction_passed=True,candidates=candidates),allow_nan=False)+'\n')
                primary_n+=int(primary);counters['matching_primary_states']+=int(primary);counters['states']+=1
            assert hashlib.sha256(cp['theta'].tobytes()).hexdigest()==original_theta_hash
            assert hashlib.sha256(cp['evidence'].tobytes()).hexdigest()==original_evidence_hash
            common=sum(summary['counts'][k] for k in ('prediction_examples','score_pre_examples','current_forward_examples','memory_forward_examples','score_post_examples'))
            resource_rows.append(dict(**identity,packed_bytes=14336,extra_persistent_bytes=0,baseline_forward_examples=common,
                B_extra_forwards=b_cost,C_extra_forwards=hybrid_cost,D_extra_forwards=hybrid_cost,
                B_ratio=b_cost/common,C_ratio=hybrid_cost/common,D_ratio=hybrid_cost/common,primary_matching_states=primary_n))
            print(json.dumps(dict(**identity,checkpoints=120,primary_matching=primary_n)),flush=True)
    save(ROOT/'results/scan_checks.json',dict(passed=True,counters=counters,resources=resource_rows,
          no_parameter_or_packed_state_mutation=True,source_lock_unchanged=True,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    check_lock()
if __name__=='__main__':main()
