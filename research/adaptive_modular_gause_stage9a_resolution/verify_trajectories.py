"""Independent reconstruction from raw update traces and per-example evaluator outputs."""
import argparse,gzip,hashlib,json,pickle,tracemalloc
from pathlib import Path
import numpy as np
from data import ROOT,Data,MATRIX,SCHEDULE
from learner import Learner
from model import PATHS

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','reporting']);args=parser.parse_args()
    folder=ROOT/'results'/args.mode;paths=sorted(folder.glob('*.json'));expected=17 if args.mode=='preflight' else 408
    assert len(paths)==expected
    data=Data(args.mode);totals=dict(trajectories=0,updates=0,evaluation_states=0,raw_prediction_decisions=0)
    tapes={};seen_keys=set();init_peaks={};mapcounts={}
    for path in paths:
        r=json.loads(path.read_text());key=(r['config'],r['order'],r['initialization']);assert key not in seen_keys;seen_keys.add(key)
        assert r['steps']==1993 and r['examples']==31663 and len(r['snapshots'])==20
        assert r['scratch_peak_bytes']<=8388608 and r['persistent_bytes']['manager']<=2097152
        config=next(c for c in MATRIX if c['id']==r['config'])
        if r['config'] not in init_peaks:
            tracemalloc.start();base=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
            initialized=Learner(config,r['initialization'],r['order'],r['lr'])
            init_peaks[r['config']]=tracemalloc.get_traced_memory()[1]-base;tracemalloc.stop();del initialized
            assert init_peaks[r['config']]<=8388608
        trace=path.with_suffix('.jsonl.gz');assert hashlib.sha256(trace.read_bytes()).hexdigest()==r['trace_sha256']
        counts=np.zeros((10,2,11),int);errors=counts.copy();losses=np.zeros_like(counts,dtype=float);tape=[];buffer={};step=0;history={};active_context=-1;route_history=[];historical=[-1]*10
        context_steps={};map_enumerated=0;map_feasible=0;observed=set();episodes=[]
        with gzip.open(trace,'rt') as f:
            for line in f:
                s=json.loads(line);assert s['step']==step
                c=s['context']
                if c!=active_context:
                    if active_context>=0:
                        recent=route_history[-50:];ct={x:recent.count(x) for x in set(recent)};tie={x for x,n in ct.items() if n==max(ct.values())};historical[active_context]=next(x for x in reversed(recent) if x in tie)
                    active_context=c;route_history=[];episodes.append(str(c+1)+('b' if c in observed else 'a'));observed.add(c)
                assert s['historical']==historical
                route_history.append(s['learning']);half=1 if episodes[-1].endswith('b') else 0
                y=np.array(s['labels']);pred=np.array(s['predicted_classes']);ids=s['ids'];assert len(ids)==len(y)<=16
                if step<32:assert s['prefix_excluded'] and (s['learning']==0 if config['rule'] in ('sgd','agem') else True)
                else:
                    assert not s['prefix_excluded']
                    counts[c,half]+=np.bincount(y,minlength=11);errors[c,half]+=np.bincount(y,weights=pred!=y,minlength=11).astype(int);losses[c,half]+=np.bincount(y,weights=s['served_ce'],minlength=11)
                assert not set(ids)&set(history)
                assert len(s['replay_ids'])<=16 and all(i in buffer.values() for i in s['replay_ids'])
                if config['rule']=='agem':
                    for image,route in zip(s['replay_ids'],s['replay_routes']):
                        old=history[image];assert old!=c and route==historical[old] and route>=0
                        assert set(PATHS[config['architecture']][route])&set(s['active'])
                for image in ids:history[image]=c
                for image,slot in s['insertions']:buffer[slot]=image
                assert all(v==0 for j,v in enumerate(s['changes']) if j not in s['active'])
                if config['architecture'] in ('B','E') and step>=32:
                    import math
                    k=len(observed);map_enumerated+=2**k
                    map_feasible+=(math.comb(k,k//2)*(1 if k%2==0 else 2)) if config['architecture']=='B' else (2**k-2 if k>1 else 2)
                tape.extend(s['insertions']);step+=1
        assert episodes==SCHEDULE and step==1993 and len(history)==31663
        assert np.array_equal(counts,r['cell_counts']) and np.array_equal(errors,r['cell_errors'])
        np.testing.assert_allclose(losses,r['cell_ce_sums'],rtol=0,atol=1e-10)
        assert abs(float((errors/counts).mean())-r['primary_error'])<1e-15
        tape_key=r['order'],r['initialization'];digest=hashlib.sha256(json.dumps(tape).encode()).hexdigest()
        if tape_key in tapes:assert tapes[tape_key]==digest
        tapes[tape_key]=digest
        if config['architecture'] in ('B','E'):
            assert r['work']['assignment_maps_enumerated']==map_enumerated and r['work']['assignment_maps_feasible']==map_feasible
            mapcounts[r['config']]=dict(enumerated=map_enumerated,feasible=map_feasible)
        raw=r['raw_predictions'];rawpath=folder/raw['file'];assert hashlib.sha256(rawpath.read_bytes()).hexdigest()==raw['sha256']
        with np.load(rawpath,allow_pickle=False) as arrays:
            assert len(arrays.files)==400
            for index,snapshot in enumerate(r['snapshots']):
                for b in snapshot['buckets']:
                    c=b['context'];ix,y,groups=data.evals[c];name=f's{index:02d}_b{c+1:02d}';pred=arrays[name];ce=arrays['ce_'+name]
                    assert pred.shape==ce.shape==(len(PATHS[config['architecture']]),550)
                    assert np.isfinite(ce).all() and np.all(pred<11)
                    for group,mask in groups.items():
                        n=[int(sum(mask&(y==label))) for label in range(11)]
                        errs=[[int(sum(mask&(y==label)&(p!=y))) for label in range(11)] for p in pred]
                        sums=[[float(np.sum(v[mask&(y==label)],dtype=np.float64)) for label in range(11)] for v in ce]
                        stored=b['groups'][group];assert n==stored['counts'] and errs==stored['errors']
                        np.testing.assert_allclose(sums,stored['ce_sums'],rtol=0,atol=1e-10)
                        if 0 in n:assert stored['macro_error'] is None
                        else:np.testing.assert_allclose(np.mean(np.array(errs)/n,axis=1),stored['macro_error'],rtol=0,atol=1e-15)
                    totals['evaluation_states']+=1;totals['raw_prediction_decisions']+=pred.size
        totals['updates']+=step;totals['trajectories']+=1
        if totals['trajectories']%17==0:print(json.dumps(totals),flush=True)
    expected_keys={(c['id'],o,i) for c in MATRIX for o in (range(811001,811013) if args.mode=='reporting' else [801001]) for i in ([819001,819002] if args.mode=='reporting' else [809001])}
    assert seen_keys==expected_keys
    result=dict(passed=True,mode=args.mode,**totals,initialization_scratch_peaks=init_peaks,matching_work=mapcounts,common_reservoir_tapes_verified=True,raw_snapshot_numerators_reconstructed=True,all_AGEM_replay_contexts_routes_and_overlap_verified=True)
    (ROOT/f'verification/{args.mode}_trajectories.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)

if __name__=='__main__':main()
