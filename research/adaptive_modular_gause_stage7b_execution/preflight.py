"""Prospective full-baseline parity, continuation, allocation and resource checks."""
import argparse,gc,hashlib,json,tracemalloc
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment
from research.adaptive_modular_gause_stage7a_execution.learner import Learner as OldLearner,assess as old_assess
from .common import ROOT,REPO,ARCHS,RULES,save,sha,lines,gzload,used_cpu
from .learner import Learner,assess
from .parity import digest
from . import model as m
TRACE_KEYS=('winner','server','served_loss','training_losses','score_pre','score_post','ema','owner','pointers','protection','dependency_masks','active_modules','sample_ids','sample_capabilities','projected','projection_constraint','gradient_norm','direction_norm','clipped','nonzero_blocks')
def full_parity(out,arch,rule):
    env=Environment(51001);old=OldLearner(51008,arch,rule);new=list(lines(out/'trace.jsonl.gz'))
    preserved=REPO/f'research/adaptive_modular_gause_stage7a_execution/results/preflight/e51001_i51008_{arch}_{rule}'
    archived=list(lines(preserved/'trace.jsonl.gz'));assert len(new)==len(archived)==1200
    expected_assess=gzload(preserved/'assessments.json.gz');actual_assess=gzload(out/'assessments.json.gz')
    for x,y in zip(expected_assess,actual_assess):
        assert all(y[k]==v for k,v in x.items()),('audit parity',arch,rule,x['t'])
    for t in range(1200):
        r=old.step(*env.packet(t))
        for key in TRACE_KEYS:
            assert r[key]==archived[t][key],('old drift',arch,rule,t,key)
            assert r[key]==new[t][key],('baseline trace',arch,rule,t,key)
        assert hashlib.sha256(old.theta.tobytes()).hexdigest()==new[t]['theta_sha256'],('weights',arch,rule,t)
        assert digest(old)==new[t]['state_digest'],('state',arch,rule,t)
        if (t+1)%10==0:old_assess(old)
        assert digest(old)==new[t]['after_assess_digest'],('audit/state',arch,rule,t)
    return dict(architecture=arch,rule=rule,exact_steps=1200,archived_trace_verified=True,all_preserved_state_bytes_verified=True)
def scratch_call(function,*args):
    gc.collect();tracemalloc.start();tracemalloc.reset_peak()
    result=function(*args);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return result,int(peak),int(current)
def continuation_and_scratch(out,arch,rule):
    env=Environment(51001);trace=list(lines(out/'trace.jsonl.gz'));cp=np.load(out/'checkpoints.npz')
    at=int(np.flatnonzero(cp['times']==550)[0]);obj=Learner.restore({k:cp[k][at] for k in ('theta','evidence')})
    peak_step=peak_assess=0
    for t in range(550,650):
        packet=env.packet(t);rec,peak,_=scratch_call(obj.step,*packet);peak_step=max(peak_step,peak+sum(a.nbytes for a in packet))
        rec.pop('_geometry',None)
        for key in TRACE_KEYS:
            assert rec[key]==trace[t][key],('continuation',arch,rule,t,key)
        assert hashlib.sha256(obj.theta.tobytes()).hexdigest()==trace[t]['theta_sha256']
        assert digest(obj)==trace[t]['state_digest']
        if (t+1)%10==0:
            _,peak,_=scratch_call(assess,obj);peak_assess=max(peak_assess,peak)
            j=int(np.flatnonzero(cp['times']==t+1)[0])
            np.testing.assert_array_equal(obj.theta,cp['theta'][j]);np.testing.assert_array_equal(obj.e.raw,cp['evidence'][j])
        assert digest(obj)==trace[t]['after_assess_digest']
    initialized,initial_peak,_=scratch_call(Learner,51008,arch,rule)
    # Persistent output payload is included conservatively in initialization peak.
    return dict(architecture=arch,rule=rule,start=550,continuation_steps=100,step_traced_peak_plus_packet_bytes=peak_step,
                assessment_traced_peak_bytes=peak_assess,initialization_including_persistent_bytes=initial_peak,
                scratch_limit_bytes=65536,conservative_allocation_gate_pass=max(peak_step,peak_assess,initial_peak)<=65536)
def checks():
    results=[];parity=[];continuations=[]
    source=json.loads((ROOT/'verification/preflight_source_lock.json').read_text())
    for name,expected in source.items():assert sha(REPO/name)==expected,('preflight source changed',name)
    for a in ARCHS:
        for rule in RULES:
            out=ROOT/f'results/preflight/e51001_i51008_{a}_{rule}';summary=json.loads((out/'summary.json').read_text())
            assert summary['commits']==1200 and summary['finite'] and summary['memory_payload_bytes']==14336 and summary['parameter_count']==m.PARAMETERS[a]
            assert len(gzload(out/'protection_states.json.gz'))==120 and len(gzload(out/'curves.json.gz'))==72
            for name,value in summary['files'].items():assert sha(out/name)==value
            results.append(summary)
            if a in 'ABCDEF':parity.append(full_parity(out,a,rule))
            continuations.append(continuation_and_scratch(out,a,rule))
            print(json.dumps(dict(verified=a,rule=rule,scratch=continuations[-1])),flush=True)
    scratch=all(r['conservative_allocation_gate_pass'] for r in continuations)
    save(ROOT/'verification/preflight_checks.json',dict(status='passed' if scratch else 'scratch_measurement_required',trajectories=16,
        exact_baselines=parity,continuations=continuations,worst_preflight_cpu_seconds=max(r['cpu_seconds'] for r in results),
        all_observers_included_in_trajectory_timing=True,neural_reporting_environments_opened=False))
def gate():
    check=json.loads((ROOT/'verification/preflight_checks.json').read_text());assert check['status']=='passed'
    extras=json.loads((ROOT/'verification/preflight_extras.json').read_text());assert extras['status']=='passed'
    tests=(ROOT/'verification/tests_final.log').read_text();assert '\nOK\n' in tests
    used=used_cpu();worst=check['worst_preflight_cpu_seconds'];forecast=used+2*384*worst+1200;passed=forecast<=7200
    save(ROOT/'verification/preflight.json',dict(reporting_authorized_by_checks=passed,all_verification_checks_pass=True,cpu_gate_pass=passed,
        charged_cpu_seconds=used,worst_preflight_cpu_seconds=worst,projected_total_cpu_seconds=forecast,safety_factor=2,
        reporting_trajectories=384,analysis_reserve_seconds=1200,cpu_ceiling_seconds=7200,
        preflight_checks_sha256=sha(ROOT/'verification/preflight_checks.json'),unit_tests_sha256=sha(ROOT/'verification/tests_final.log')))
    print(json.dumps(dict(passed=passed,forecast=forecast,charged=used,worst=worst)),flush=True)
    if not passed:raise SystemExit('CPU gate failed: reporting prohibited; stop for review')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['checks','gate']);a=p.parse_args();checks() if a.mode=='checks' else gate()
