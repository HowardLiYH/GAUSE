"""Read-only Stage 7A routing opportunity: never calls step/learn/commit or fits a model."""
import csv,gzip,hashlib,itertools,json,resource,time
from pathlib import Path
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment,SCHEDULE
from research.adaptive_modular_gause_stage7a_execution import model
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
OLD=REPO/'research/adaptive_modular_gause_stage7a_execution'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def gzread(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def csvwrite(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows(rows)
def points():
    out={(v,u,s) for v,s in enumerate(SCHEDULE) for u in (0,100)}
    out.update((v,u,s) for v,u,ss in [(1,100,[0]),(4,100,[0,1,2,3]),(6,0,[0]),(10,0,[0]),(9,0,[4]),(5,0,[1]),(7,0,[2]),(8,0,[3]),(11,0,[1]),(11,100,range(5))] for s in ss)
    return sorted(out)
def opportunities(pred,target):
    error=(pred-target[:,None])**2
    means=error.mean(axis=0);best=int(np.argmin(means));winners=np.argmin(error,axis=1)
    shares=np.bincount(winners,minlength=pred.shape[1])/len(target)
    pairs=[(float(np.minimum(error[:,i],error[:,j]).mean()),i,j) for i,j in itertools.combinations(range(pred.shape[1]),2)]
    pair=min(pairs)
    return dict(fixed=float(means[best]),oracle=float(error.min(axis=1).mean()),two_route_oracle=pair[0],best_route=best,
        best_pair=list(pair[1:]),route_means=means.tolist(),winner_shares=shares.tolist(),
        winner_entropy=float(-sum(p*np.log(p) for p in shares if p)),dominant_share=float(shares.max())),winners

def main():
    start=time.process_time();resource.setrlimit(resource.RLIMIT_CPU,(298,300))
    lock=json.loads((ROOT/'configs/diagnosis_lock.json').read_text())
    for n,h in lock['files'].items():assert sha(REPO/n)==h,n
    marker=ROOT/'results/diagnosis_start.json'
    assert not marker.exists(),'One planned diagnosis only; preserve any interrupted run'
    save(marker,dict(started_unix=time.time(),lock_sha256=sha(ROOT/'configs/diagnosis_lock.json')))
    inputrows=[];retrieval=[];bins=[];work=0;maximum_error=0
    first={s:SCHEDULE.index(s) for s in range(5)}
    for run in sorted((OLD/'results/reporting').iterdir()):
        ident=json.loads((run/'summary.json').read_text())['identity'];a=ident['architecture']
        curves={(r['visit'],r['updates']):r for r in gzread(run/'curves.json.gz')}
        for v,s in enumerate(SCHEDULE):
            for u in (0,1,5,20,50,100):
                r=curves[v,u];served=r['served'][s];best=r['best'][s]
                retrieval.append(dict(**ident,visit=v,updates=u,capability=s,recurrence=v!=first[s],served=served,best=best,gap=served-best,relative_gap=(served-best)/served))
        if a not in ('C','D'):continue
        env=Environment(ident['environment']);probes=env.probes(2048)
        means=[env.means(z[:,:7])[:,s] for s,(z,y) in enumerate(probes)]
        with np.load(run/'checkpoints.npz') as cp,np.load(run/'visit_before.npz') as bp:
            for v,u,s in points():
                if time.process_time()-start>280:raise RuntimeError('Bounded diagnosis CPU reserve reached')
                index=None if u==0 else int(np.flatnonzero(cp['times']==100*v+u)[0])
                theta=bp['theta'][v].copy() if u==0 else cp['theta'][index].copy()
                before=theta.tobytes();z,y=probes[s];mu=means[s]
                pred=np.concatenate([model.all_paths(theta,a,z[b:b+128]) for b in range(0,len(z),128)])
                work+=len(z)*sum(model.WIDTHS[a])
                noisy,wy=opportunities(pred,y);clean,wm=opportunities(pred,mu)
                saved=curves[v,u];server=saved['servers'][s]
                discrepancy=float(np.max(np.abs(np.array(noisy['route_means'])-np.array(saved['losses'])[:,s])))
                maximum_error=max(maximum_error,discrepancy);assert discrepancy<2e-12
                assert theta.tobytes()==before
                clean_selected_noisy=float(np.mean((pred[np.arange(len(y)),wy]-mu)**2))
                row=dict(**ident,visit=v,updates=u,capability=s,recurrence=v>first[s],observed=v>=first[s],server=server,
                    noisy=noisy,conditional_mean=clean,served_noisy=noisy['route_means'][server],served_mean=clean['route_means'][server],
                    noisy_oracle_mean_risk=clean_selected_noisy,noise_selection_excess=clean_selected_noisy-clean['oracle'])
                inputrows.append(row)
                for j in range(7):
                    for positive in (False,True):
                        mask=(z[:,j]>=0)==positive
                        shares=np.bincount(wm[mask],minlength=pred.shape[1])/mask.sum()
                        bins.append(dict(**ident,visit=v,updates=u,capability=s,feature=j,nonnegative=positive,n=int(mask.sum()),shares=shares.tolist()))
        print(json.dumps(dict(diagnosed=run.name,cpu_seconds=time.process_time()-start)),flush=True)
    assert len(retrieval)==288*72 and len(inputrows)==96*len(points())
    envrows=json.loads((OLD/'analysis/environments.json').read_text());lookup={(r['architecture'],r['rule'],r['environment']):r for r in envrows}
    guards=list(csv.DictReader((OLD/'analysis/guards.csv').open()));decomposition=[]
    for r in guards:
        parts=r['comparison'].split('_');candidate,reference,rule=parts[0],parts[2],parts[3]
        if candidate!='C' or reference not in ('E','F') or r['endpoint'].endswith('_best'):continue
        k=r['endpoint'];e=int(r['environment']);c=lookup['C',rule,e];b=lookup[reference,rule,e]
        delta=c[k]-b[k];parameter=c[k+'_best']-b[k+'_best'];retrieval_delta=(c[k]-c[k+'_best'])-(b[k]-b[k+'_best'])
        assert abs(delta-parameter-retrieval_delta)<1e-12
        tolerance=float(r['tolerance'])
        decomposition.append(dict(comparison=r['comparison'],environment=e,endpoint=k,served_difference=delta,
            fixed_path_difference=parameter,retrieval_gap_difference=retrieval_delta,candidate_gap=c[k]-c[k+'_best'],
            reference_gap=b[k]-b[k+'_best'],tolerance=tolerance,served_guard_pass=r['passed']=='True',
            candidate_fixed_oracle_vs_reference_served_pass=c[k+'_best']-b[k]<=tolerance,
            original_best_guard_pass=c[k+'_best']-b[k+'_best']<=max(.01,.1*b[k+'_best'])))
    for name,rows in [('input_opportunity',inputrows),('input_bins',bins)]:
        with gzip.open(ROOT/f'analysis/{name}.json.gz','wt') as f:json.dump(rows,f,allow_nan=False)
    csvwrite(ROOT/'analysis/retrieval.csv',retrieval);csvwrite(ROOT/'analysis/guard_decomposition.csv',decomposition)
    save(ROOT/'analysis/diagnosis_checks.json',dict(status='passed',curves=288,input_trajectories=96,points_per_input_trajectory=len(points()),
         input_state_capability_rows=len(inputrows),retrieval_rows=len(retrieval),decomposition_rows=len(decomposition),
         maximum_archived_loss_error=maximum_error,neural_training_steps=0,forward_hidden_unit_examples=work,
         probe_examples=2048,conditional_means_evaluator_only=True,cpu_seconds=time.process_time()-start,
         peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    for n,h in lock['files'].items():assert sha(REPO/n)==h,n
    print(json.dumps(dict(status='passed',input_rows=len(inputrows),cpu_seconds=time.process_time()-start)),flush=True)
if __name__=='__main__':main()
