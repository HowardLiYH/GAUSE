"""Read-only Stage 4A utilities and a conservative CPU ledger."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import csv
import gzip
import hashlib
import json
from pathlib import Path
import signal
import time
from contextlib import contextmanager
import numpy as np
from research.assignment_followup.core import load_checkpoint
from research.adaptive_modular_gause.core import engine as old

ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'research/adaptive_modular_gause_stage4a'
BASE=HERE/'results'
STAGES={'stage2':'adaptive_modular_gause','stage3':'adaptive_modular_gause_stage3'}
FRACTIONS=(.25,.5,.75)
SIZES=(8,16,24)
MASK=np.zeros(16,dtype=bool)

def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def charged():return sum(a.get('measured_cpu_seconds',a['reserved_cpu_seconds']) for a in read(BASE/'budget_ledger.json')['attempts'])

@contextmanager
def budget(phase,reservation=1800):
    ledger=read(BASE/'budget_ledger.json');assert charged()+reservation<7200
    index=len(ledger['attempts']);ledger['attempts'].append(dict(phase=phase,reserved_cpu_seconds=reservation,status='started'))
    save(BASE/'budget_ledger.json',ledger);start=time.process_time();wall=time.perf_counter()
    def expired(*_):raise TimeoutError('Stage 4A CPU reservation exhausted')
    before=signal.signal(signal.SIGPROF,expired);signal.setitimer(signal.ITIMER_PROF,reservation-1)
    status='complete';error=None
    try:yield
    except BaseException as exc:status='failed_measured';error=repr(exc);raise
    finally:
        signal.setitimer(signal.ITIMER_PROF,0);signal.signal(signal.SIGPROF,before)
        ledger=read(BASE/'budget_ledger.json');ledger['attempts'][index].update(status=status,measured_cpu_seconds=time.process_time()-start,wall_seconds=time.perf_counter()-wall,error=error)
        save(BASE/'budget_ledger.json',ledger)

class Writer:
    def __init__(self,path):
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.f=gzip.open(path,'wt',newline='') if str(path).endswith('.gz') else open(path,'w',newline='')
        self.writer=None;self.n=0
    def add(self,row):
        if self.writer is None:
            self.writer=csv.DictWriter(self.f,fieldnames=list(row),lineterminator='\n');self.writer.writeheader()
        self.writer.writerow(row);self.n+=1
    def close(self):self.f.close()

def runs(stage):
    p=ROOT/'research'/STAGES[stage]/'results/reporting'
    return p,[json.loads(line) for line in (p/'runs.jsonl').read_text().splitlines() if json.loads(line)['identity']['system']!='monolith']

def snapshots(events):
    # Last event at a repeated time is the observed next-visit context.
    out={}
    for event in events:
        if event['t'] in out:np.testing.assert_array_equal(event['theta'],out[event['t']]['theta'])
        out[event['t']]=event
    return [out[t] for t in sorted(out) if t>=100]

def past(stream,t,task,size,quality=False):
    rr=np.flatnonzero(stream.regimes[:t]==task)
    if not len(rr):return np.empty((0,12)),np.empty(0),np.empty(0,dtype=int)
    indices=(rr[:,None]*16+np.arange(16)).reshape(-1)[-size:]
    assert indices.max()<t*16
    zs,ys=(stream.qz,stream.qy) if quality else (stream.z,stream.y)
    return zs.reshape(-1,12)[indices],ys.reshape(-1)[indices],indices

def baseline(stream,t,task):
    rr=np.flatnonzero(stream.regimes[:t]==task)
    y=stream.qy[rr].reshape(-1)[:64]
    return float(np.mean(y*y)),len(y)

def assess(theta,z,y):
    return np.array([np.mean((old.n.forward(th,z,MASK)-y)**2) for th in theta])

def classify(loss,zero,fraction):
    adequate=np.asarray(loss)<=fraction*zero;similar=np.ptp(loss)<=.05*zero
    count=int(adequate.sum())
    return ('similar_adequate' if similar else 'unequal_adequate') if count==2 else ('unique' if count==1 else ('similar_inadequate' if similar else 'unequal_inadequate'))

def reliable_server(ema,task):
    tied=np.flatnonzero(ema[:,task]==ema[:,task].min())
    return int(tied[0]) if len(tied)==1 else -1

def capabilities(stream,t):
    tasks=sorted(set(stream.regimes[:t].tolist()))
    result=list(tasks)
    if stream.changed and t>400:result.append(4)
    return result

def current_target(stream,t,task):return 4 if stream.changed and t>=400 and task==0 else task

def phase(stream,t):
    if t<400:return 'acquisition'
    r=int(stream.regimes[min(t,899)])
    return 'changed_A' if stream.changed and r==0 else 'unchanged_returns'

def reconstruct_memory(stream,t,capacity):
    state=dict(memory_z=np.zeros((4,32,12)),memory_y=np.zeros((4,32)),memory_id=np.full((4,32),-1,dtype=int),memory_size=np.zeros(4,dtype=int))
    for task in range(4):
        z,y,ids=past(stream,t,task,capacity)
        k=len(y);state['memory_z'][task,:k]=z;state['memory_y'][task,:k]=y;state['memory_id'][task,:k]=ids;state['memory_size'][task]=k
    return state
