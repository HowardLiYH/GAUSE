"""One approved six-architecture/two-rule study; conditional, fixed-order reporting."""
import argparse,gzip,json,resource,time
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment,context
from .common import ROOT,CFG,ARCHS,RULES,save,sha,gzsave,used_cpu,check_lock
from .learner import Learner,assess
from .observer import Observer
from . import model as m
from .state import COUNTERS
from .parity import digest as parity_digest
from .statistics import metrics

def initial_scales(obj,z,y):
    rows=[]
    for r,active in enumerate(obj.routes):
        p=m.path(obj.theta,obj.arch,z,r);jac=[]
        for j in range(len(y)):
            target=np.array([p[j]-.5]);g=m.gradient(obj.theta,obj.arch,z[j:j+1],target,r);jac.append(float(g@g))
        grad=m.gradient(obj.theta,obj.arch,z,y,r)
        rows.append(dict(route=r,output_mean=float(p.mean()),output_variance=float(p.var()),
            mean_jacobian_squared_norm=float(np.mean(jac)),loss_gradient_norm=float(np.linalg.norm(grad)),
            active_parameters=len(grad),expected_H_gain_squared=sum(m.WIDTHS[obj.arch][j] for j in active)*m.gain(obj.arch)**2))
    return rows

def run(environment,initialization,arch,rule,phase):
    name=f'e{environment}_i{initialization}_{arch}_{rule}';out=ROOT/'results'/phase/name
    if out.exists():raise ValueError('Refusing overwrite '+str(out))
    out.mkdir(parents=True);start=time.process_time();wall=time.time()
    env=Environment(environment);obj=Learner(initialization,arch,rule)
    probes=env.probes(2048);observer=Observer(probes,env.unknown_probes(2048))
    initial_matrix=observer.matrix(obj.theta,arch);scale=initial_scales(obj,*env.packet(0)[:2]);setup=time.process_time()-start
    trace=[];curves=[];snapshots=[];snapshot_times=[];boundary_snapshots=[];assessments=[]
    with gzip.open(out/'trace.jsonl.gz','wt') as tf:
        for t in range(1200):
            z,y,qz,qy=env.packet(t);s=context(z);u=t%100+1;visit=t//100
            if t%100==0:
                obj.observe(s) # current packet's observed context, never a future schedule.
                curves.append(observer.measure(obj,visit,0,s,unknown=True))
                boundary_snapshots.append(obj.snapshot())
            decision=obj.predict(z);rec=obj.learn(z,y,qz,qy,decision);geometry=rec.pop('_geometry',None)
            rec['theta_sha256']=__import__('hashlib').sha256(obj.theta.tobytes()).hexdigest()
            if arch in ('B','E'):rec['state_digest']=parity_digest(obj)
            if geometry is not None:observer.update(obj,rec,z,y,geometry)
            if (t+1)%10==0:assessments.extend(assess(obj))
            if arch in ('B','E'):rec['after_assess_digest']=parity_digest(obj)
            if u in (1,5,20,50,100):curves.append(observer.measure(obj,visit,u,s,unknown=u==100,removal=u==100))
            if (t+1)%10==0 or u in (1,5):snapshots.append(obj.snapshot());snapshot_times.append(t+1)
            trace.append(rec);tf.write(json.dumps(rec,allow_nan=False)+'\n')
    assert len(curves)==72 and len(observer.states)==120
    np.savez_compressed(out/'checkpoints.npz',times=np.array(snapshot_times),**{k:np.stack([x[k] for x in snapshots]) for k in snapshots[0]})
    np.savez_compressed(out/'visit_before.npz',**{k:np.stack([x[k] for x in boundary_snapshots]) for k in boundary_snapshots[0]})
    np.savez_compressed(out/'gradient_geometry.npz',**{k:np.stack([x[k] for x in observer.geometry]) for k in observer.geometry[0]})
    for filename,rows in [('curves',curves),('assessments',assessments),('protection_states',observer.states),('protection_capabilities',observer.capabilities),('module_removals',observer.removals)]:gzsave(out/(filename+'.json.gz'),rows)
    arrays=dict(model_bytes=obj.theta.nbytes,evidence_bytes=obj.e.raw.nbytes,optimizer_bytes=0)
    result=dict(identity=dict(environment=environment,initialization=initialization,architecture=arch,rule=rule),
      metrics=metrics(trace,curves),parameter_count=448,commits=1200,memory_payload_bytes=14336,finite=bool(np.isfinite(obj.theta).all()),
      zero_reference=[float(np.mean(y*y)) for z,y in probes],initial_matrix=initial_matrix.tolist(),initial_scales=scale,
      resources=dict(**arrays,learner_counters=dict(zip(COUNTERS,map(int,obj.e.g['work_counters']))),module_opportunities=obj.e.g['module_commits'].tolist(),
        observer_counters=dict(observer.counts),evaluator_input_target_bytes=sum(z.nbytes+y.nbytes for z,y in probes+observer.unknown),
        peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
      setup_cpu_seconds=setup,cpu_seconds=time.process_time()-start,wall_seconds=time.time()-wall,
      files={p.name:sha(p) for p in sorted(out.iterdir())})
    result['artifact_bytes_before_summary']=sum(p.stat().st_size for p in out.iterdir())
    save(out/'summary.json',result)
    print(json.dumps(dict(run=name,phase=phase,cpu_seconds=result['cpu_seconds'])),flush=True)
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','reporting']);args=parser.parse_args()
    if args.phase=='reporting':
        check_lock();check=json.loads((ROOT/'verification/preflight.json').read_text());assert check['reporting_authorized_by_checks']
        assert not (ROOT/'results/reporting_start.json').exists(),'Reporting starts only once'
        save(ROOT/'results/reporting_start.json',dict(started_unix=time.time(),source_lock_sha256=sha(ROOT/'configs/source_lock.json')))
    environments=[51001] if args.phase=='preflight' else CFG['environments']
    initializations=[51008] if args.phase=='preflight' else CFG['initializations']
    start=time.process_time();charged=used_cpu()
    for e in environments:
        for i in initializations:
            for a in ARCHS:
                for rule in RULES:
                    if args.phase=='reporting' and charged+time.process_time()-start+2*check['worst_preflight_cpu_seconds']+1200>7200:
                        raise RuntimeError('Stopping incomplete reporting before exhausting protected analysis reserve')
                    run(e,i,a,rule,args.phase)
if __name__=='__main__':main()
