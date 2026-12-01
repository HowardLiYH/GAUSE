"""Approved six-arm factorial; exact preserved stream, serving and observer pipeline."""
import argparse
import csv
import gzip
import json
import resource
import time
from types import FunctionType
import numpy as np
from research.adaptive_modular_gause_stage5c import runner as prior
from research.adaptive_modular_gause_stage5a.environment import Environment
from .common import ROOT,sha,save,check_lock
from .learner import learning_class,POLICIES,RULES
from .observer import Observer


def csvwrite(path,rows):
    with gzip.open(path,'wt',newline='') as f:
        fields=list(dict.fromkeys(k for row in rows for k in row))
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader();writer.writerows(rows)


def run(env,init,policy,rule,phase):
    name=f'calibration_e{env}_i{init}_versioned_{policy}_{rule}';out=ROOT/'results'/phase/name
    if out.exists():raise ValueError('Refusing overwrite: '+name)
    start=time.process_time();wall=time.time();observer=Observer(Environment(env).probes(2048))
    def factory(p,counters=None,callback=None):return learning_class(p,counters,callback,observer)
    namespace=dict(prior.calibration_run.__globals__);namespace.update(ROOT=ROOT,calibration_class=factory)
    simulate=FunctionType(prior.calibration_run.__code__,namespace,argdefs=prior.calibration_run.__defaults__)
    result=simulate(env,init,policy,rule,out)
    csvwrite(out/'protection_states.csv.gz',observer.states);csvwrite(out/'protection_capabilities.csv.gz',observer.capabilities)
    np.savez_compressed(out/'protection_geometry.npz',**{k:np.stack([r[k] for r in observer.geometry]) for k in observer.geometry[0]})
    assert len(observer.states)==120
    result.update(identity=dict(family='calibration',environment=env,initialization=init,condition='versioned',policy=policy,rule=rule),
        cpu_seconds=time.process_time()-start,wall_seconds=time.time()-wall,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,observer_counts=dict(observer.counts),
        diagnostic_states=len(observer.states),inactive_capability_observations=len(observer.capabilities),
        files={p.name:sha(p) for p in sorted(out.iterdir()) if p.name!='summary.json'})
    assert result['commits']==1200 and result['parameter_count']==448 and result['memory_payload_bytes']==14336 and result['finite']
    save(out/'summary.json',result)
    print(json.dumps(dict(run=name,cpu_seconds=result['cpu_seconds'],phase=phase)),flush=True)
    return result


def jobs(config,phase):
    environments=[51001] if phase=='preflight' else config['environments']
    initializations=[51008] if phase=='preflight' else config['initializations']
    for env in environments:
        for init in initializations:
            for policy in POLICIES:
                for rule in RULES:yield env,init,policy,rule,phase


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['preflight','reporting']);args=parser.parse_args()
    config=json.loads((ROOT/'configs/protocol.json').read_text())
    if args.phase=='reporting':
        check_lock();assert json.loads((ROOT/'verification/preflight.json').read_text())['reporting_authorized_by_checks']
        assert not (ROOT/'results/reporting_start.json').exists(),'Fresh reporting may only start once'
        save(ROOT/'results/reporting_start.json',dict(started_unix=time.time(),source_lock_sha256=sha(ROOT/'configs/source_lock.json')))
    for job in jobs(config,args.phase):run(*job)


if __name__=='__main__':main()
