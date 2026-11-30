"""Bounded trajectories and evaluator-only recording; observers cannot read probes."""
import argparse, gzip, hashlib, json, resource, time
from pathlib import Path
import numpy as np
from research.neural_pilot import core as n
from .environment import Environment,SCHEDULE
from .learner import Learner,MASK,COUNT_KEYS
from .observers import assess,cached_diagnostics
ROOT=Path(__file__).resolve().parent

def write_json(path,value): path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def digest(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def reference(learner,probes):
    result=[];ses=[]
    for th in learner.theta:
        vals=[(n.forward(th,z,MASK)-y)**2 for z,y in probes]
        result.append([float(x.mean()) for x in vals]);ses.append([float(x.std(ddof=1)/np.sqrt(len(x))) for x in vals])
    learner.count('evaluator_examples',sum(len(y) for z,y in probes)*2)
    return np.array(result),np.array(ses)
def boundary(learner,probes,unknown,visit,when):
    matrix,se=reference(learner,probes)
    servers=[int(learner.server(s)) for s in range(5)]
    pointer=int(learner.e.g['pointers'][0]);unknown_server=int(learner.server(pointer))
    um=np.array([[float(np.mean((n.forward(th,z,MASK)-y)**2)) for z,y in unknown] for th in learner.theta])
    learner.count('unknown_examples',sum(len(y) for z,y in unknown)*2)
    # No insertion, assessment or context certification for these evaluator-only queries.
    return dict(t=int(learner.e.g['t']),visit=visit,when=when,capability=SCHEDULE[visit],
       losses=matrix.tolist(),reference_se=se.tolist(),servers=servers,
       served=[float(matrix[servers[s],s]) for s in range(5)],best=matrix.min(axis=0).tolist(),
       unknown_status='version_unknown',unknown_certified=False,unknown_server=unknown_server,
       unknown_loss=float(um[unknown_server].mean()),unknown_best_fixed_expert_loss=float(um.mean(axis=1).min()),
       unknown_losses=um.tolist())
def simulate(environment,initialization,rule,out,steps=1200,observers=True):
    if out.exists(): raise ValueError('Refusing to overwrite raw trajectory: '+str(out))
    out.mkdir(parents=True)
    cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    env=Environment(environment);learner=Learner(initialization,rule)
    probes=env.probes(cfg['probe_size']);unknown=env.unknown_probes(cfg['probe_size'])
    start=time.process_time();wall=time.time();snapshots=[];boundaries=[]
    identity=dict(environment=environment,initialization=initialization,rule=rule)
    with gzip.open(out/'trace.jsonl.gz','wt') as tf,gzip.open(out/'assessments.jsonl.gz','wt') as af,gzip.open(out/'cached_ledger.jsonl.gz','wt') as cf:
        for t in range(steps):
            if t%100==0:
                # Same observable transition as first prediction, before any current targets.
                learner.observe(SCHEDULE[t//100])
                boundaries.append(boundary(learner,probes,unknown,t//100,'before'))
            rec=learner.step(*env.packet(t));tf.write(json.dumps(rec,allow_nan=False)+'\n')
            if (t+1)%10==5 and observers:
                for row in cached_diagnostics(learner): cf.write(json.dumps(row,allow_nan=False)+'\n')
            if (t+1)%10==0:
                rows=assess(learner) if observers else []
                matrix,se=reference(learner,probes)
                for row in rows:
                    s=row['capability'];i=row['expert'];row['reference_loss']=float(matrix[i,s]);row['reference_se']=float(se[i,s])
                    row['population_best']=float(matrix[:,s].min());row['causal_server']=int(learner.server(s));row['causal_served']=float(matrix[row['causal_server'],s])
                    af.write(json.dumps(row,allow_nan=False)+'\n')
                snapshots.append(learner.snapshot())
            if (t+1)%100==0: boundaries.append(boundary(learner,probes,unknown,t//100,'after'))
    arrays={k:np.stack([s[k] for s in snapshots]) for k in snapshots[0]} if snapshots else {}
    np.savez_compressed(out/'checkpoints.npz',**arrays)
    write_json(out/'boundaries.json',boundaries)
    fixed_bytes={k:v.nbytes for k,v in learner.snapshot().items()}
    summary=dict(**identity,steps=steps,cpu_seconds=time.process_time()-start,wall_seconds=time.time()-wall,
       counts=dict(zip(COUNT_KEYS,map(int,learner.counts))),fixed_state_bytes=fixed_bytes,
       parameters=int(learner.theta.size),packed_evidence_bytes=learner.e.raw.nbytes,
       peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       audit_queries=learner.e.cap['audit_queries'].astype(int).tolist(),
       audit_refresh_wait_total=learner.e.cap['refresh_wait_total'].astype(int).tolist(),
       finite=bool(np.isfinite(learner.theta).all()),files={p.name:digest(p) for p in sorted(out.iterdir())})
    write_json(out/'summary.json',summary)
    print(json.dumps(dict(**identity,steps=steps,cpu_seconds=summary['cpu_seconds'],out=str(out.relative_to(ROOT)))),flush=True)
    return summary

def verify_lock():
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    for p,expected in lock['files'].items():
        if digest(ROOT.parents[1]/p)!=expected: raise ValueError('Locked source changed: '+p)
    return lock

def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['profile','development']);args=parser.parse_args()
    cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    if args.mode=='profile':
        simulate(cfg['profile_environment'],cfg['profile_initialization'],'agem',ROOT/'results/profile',steps=100)
    else:
        lock=verify_lock();started=time.time();write_json(ROOT/'results/development_start.json',dict(started_unix=started,source_lock_sha256=digest(ROOT/'configs/source_lock.json')))
        for env in cfg['environments']:
            for ini in cfg['initializations']:
                for rule in cfg['rules']:
                    simulate(env,ini,rule,ROOT/f'results/development/e{env}_i{ini}_{rule}')
if __name__=='__main__': main()
