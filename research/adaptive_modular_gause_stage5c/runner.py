"""Two preserved benchmark runners with isolated feasible-set bindings."""
import argparse,copy,gzip,json,resource,time
from types import FunctionType
import numpy as np
from research.adaptive_modular_gause.core import engine as old,diagnostics,resources
from research.adaptive_modular_gause_stage5a import runner as cal_runner
from research.adaptive_modular_gause_stage5a.environment import Environment,SCHEDULE as CAL_SCHEDULE
from research.adaptive_modular_gause_stage5a.learner import MASK
from .adapters import original_simulator,calibration_class
from .allocator import MAPS,POLICIES
from .common import ROOT,sha,save,gzjson,jsonlines,check_lock


def original_run(env,init,condition,policy,rule,out):
    out.mkdir(parents=True);stream=old.n.Stream(env,condition=='changed',old.CFG);tape=old.tapes(init,900)
    counters={};snapshots=[];sim=original_simulator(policy,counters,snapshots)
    state,trace,events=sim(stream,'matching',rule,init,checkpoint=out/'capture-placeholder.npz',identity=dict(environment=env,initialization=init,condition=condition,policy=policy,rule=rule))
    old.n.checkpoint_save(out/'checkpoint.npz',state,trace,events,dict(environment=env,initialization=init,condition=condition,policy=policy,rule=rule))
    np.savez_compressed(out/'visit_states.npz',**{k:np.stack([s[k] for s in snapshots]) for k in snapshots[0]})
    metrics=diagnostics.summarize(stream,trace,events)
    costs=resources.summary(state);costs.update(counters)
    curves=[]
    for event in events:
        matrix=np.array(event['matrix']);ids=event['identities'];servers=event['servers'];rows={identity:j for j,identity in enumerate(ids)}
        cap=4 if condition=='changed' and event['regime']==0 and event['block']>=4 else event['regime']
        curves.append(dict(visit=event['block'],updates=event['updates'],t=event['t'],capability=cap,
          losses=matrix.tolist(),served=[float(matrix[rows[servers[s if s<4 else 0]],s]) for s in range(5)],best=matrix.min(axis=0).tolist()))
    gzjson(out/'curves.json.gz',curves)
    return dict(metrics=metrics,resources=costs,zero_reference=np.mean(stream.ey**2,axis=1).tolist(),
      stream_sha256=stream.hash,parameter_count=int(state['theta'].size),commits=int(state['t']),
      memory_payload_bytes=int(state['memory_z'].nbytes+state['memory_y'].nbytes+state['memory_id'].nbytes),
      finite=bool(np.isfinite(state['theta']).all()),prefix_digest=sha_arrays({k:v[:100] for k,v in trace.items()}))

def sha_arrays(values):
    import hashlib
    h=hashlib.sha256()
    for k,v in sorted(values.items()):h.update(k.encode());h.update(np.asarray(v).tobytes())
    return h.hexdigest()

def calibration_run(env,init,policy,rule,out):
    external={};extra=[];probes=Environment(env).probes(2048)
    def observe(learner,record):
        t=record['t'];updates=(t-1)%100+1
        if updates not in (1,5):return
        matrix=np.array([[np.mean((old.n.forward(th,z,MASK)-y)**2) for z,y in probes] for th in learner.theta])
        servers=[int(learner.server(s)) for s in range(5)]
        extra.append(dict(visit=(t-1)//100,updates=updates,t=t,capability=record['capability'],losses=matrix.tolist(),
          served=[float(matrix[servers[s],s]) for s in range(5)],best=matrix.min(axis=0).tolist()))
        external['extra_evaluator_examples']=external.get('extra_evaluator_examples',0)+2*5*2048
    learner=calibration_class(policy,external,observe)
    gg=dict(cal_runner.simulate.__globals__);gg['Learner']=learner;gg['ROOT']=ROOT
    sim=FunctionType(cal_runner.simulate.__code__,gg,argdefs=cal_runner.simulate.__defaults__)
    legacy=sim(env,init,rule,out)
    save(out/'legacy_summary.json',legacy)
    records=list(jsonlines(out/'assessments.jsonl.gz'));trace=list(jsonlines(out/'trace.jsonl.gz'))
    boundaries=json.loads((out/'boundaries.json').read_text());curves=extra
    for b in boundaries:
        curves.append(dict(visit=b['visit'],updates=0 if b['when']=='before' else 100,t=b['t'],capability=b['capability'],losses=b['losses'],served=b['served'],best=b['best']))
    for j in range(120):
        t=(j+1)*10;updates=(t-1)%100+1
        if updates not in (20,50):continue
        rows=records[j*10:(j+1)*10];matrix=np.zeros((2,5));served=np.zeros(5)
        for r in rows:matrix[r['expert'],r['capability']]=r['reference_loss'];served[r['capability']]=r['causal_served']
        curves.append(dict(visit=(t-1)//100,updates=updates,t=t,capability=int(CAL_SCHEDULE[(t-1)//100]),losses=matrix.tolist(),served=served.tolist(),best=matrix.min(axis=0).tolist()))
    curves.sort(key=lambda x:(x['visit'],x['updates']));assert len(curves)==72
    gzjson(out/'curves.json.gz',curves)
    with np.load(out/'checkpoints.npz') as cp:
        from research.adaptive_modular_gause_stage5a.state import CAP
        cap=np.ndarray((5,),dtype=CAP,buffer=cp['evidence'][-1],offset=12880)
        zero=(cap['zero_sum']/cap['zero_count']).tolist();assert cp['theta'].shape==(120,2,224)
    costs={**legacy['counts'],**external,'model_parameters':448,'model_parameter_bytes':3584,'evidence_bytes':14336,
      'common_engine_bytes':62,'instrumentation_counter_bytes':96,'peak_process_rss_bytes':legacy['peak_process_rss_bytes']}
    loss=np.array([r['served_loss'] for r in trace]);pre=np.array([r['training_losses'] for r in trace])
    metrics=dict(mse_primary=float(loss[100:].mean()),mse_total=float(loss.mean()),mse_acquisition=float(loss[100:400].mean()),
        population_best_minibatch=float(pre[100:].min(axis=1).mean()),cumulative_total=float(loss.sum()))
    prefix=sha_arrays({k:np.array([r[k] for r in trace[:100]]) for k in ('winner','server','served_loss','training_losses','score_pre','score_post','ema','owner','pointers','protection')})
    return dict(metrics=metrics,resources=costs,zero_reference=zero,parameter_count=448,commits=1200,memory_payload_bytes=14336,finite=legacy['finite'],prefix_digest=prefix)

def run(family,env,init,condition,policy,rule,phase):
    name=f'{family}_e{env}_i{init}_{condition}_{policy}_{rule}';out=ROOT/'results'/phase/name
    if out.exists():raise ValueError('Refusing existing run '+name)
    cpu=time.process_time();wall=time.time()
    result=original_run(env,init,condition,policy,rule,out) if family=='original' else calibration_run(env,init,policy,rule,out)
    result.update(identity=dict(family=family,environment=env,initialization=init,condition=condition,policy=policy,rule=rule),
       cpu_seconds=time.process_time()-cpu,wall_seconds=time.time()-wall,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       files={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!='summary.json'})
    assert result['commits']==(900 if family=='original' else 1200) and result['parameter_count']==448 and result['finite']
    save(out/'summary.json',result)
    print(json.dumps(dict(run=name,cpu_seconds=result['cpu_seconds'],phase=phase)),flush=True)
    return result

def jobs(cfg,phase):
    if phase=='preflight':
        for condition in ('unchanged','changed'):
            for policy in POLICIES:
                for rule in ('sgd','agem'):yield ('original',26005,6402,condition,policy,rule,phase)
        for policy in POLICIES:
            for rule in ('sgd','agem'):yield ('calibration',51001,51008,'versioned',policy,rule,phase)
    else:
        for env in cfg['original_environments']:
            for init in cfg['initializations']:
                for condition in ('unchanged','changed'):
                    for policy in POLICIES:
                        for rule in ('sgd','agem'):yield ('original',env['seed'],init,condition,policy,rule,phase)
        for env in cfg['calibration_environments']:
            for init in cfg['initializations']:
                for policy in POLICIES:
                    for rule in ('sgd','agem'):yield ('calibration',env,init,'versioned',policy,rule,phase)

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['preflight','reporting']);args=p.parse_args()
    cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    if args.phase=='reporting':
        check_lock();assert json.loads((ROOT/'verification/preflight.json').read_text())['reporting_authorized_by_checks']
        save(ROOT/'results/reporting_start.json',dict(started_unix=time.time(),lock_sha256=sha(ROOT/'configs/source_lock.json')))
    for job in jobs(cfg,args.phase):run(*job)
if __name__=='__main__':main()
