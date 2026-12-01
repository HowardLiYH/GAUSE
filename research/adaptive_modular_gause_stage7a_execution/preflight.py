"""Exact baseline, continuation, scratch, prefix and empirical resource gate verification."""
import argparse,gc,json,time,tracemalloc
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment,context
from research.adaptive_modular_gause_stage5a.observers import assess as old_assess
from research.adaptive_modular_gause_stage5c.adapters import calibration_class
from research.adaptive_modular_gause_stage5a.state import Evidence as OldEvidence
from .common import ROOT,REPO,ARCHS,RULES,save,sha,lines,gzload,used_cpu
from .learner import Learner,assess
from .parity import digest
from . import model as m

TRACE_KEYS=('winner','server','served_loss','training_losses','score_pre','score_post','ema','owner','pointers','protection','sample_ids','sample_capabilities','projected','projection_constraint','gradient_norm','direction_norm','clipped')

def full_parity(out,arch,rule):
    policy='balanced' if arch=='B' else 'nonempty';env=Environment(51001)
    old=calibration_class(policy)(51008,rule);new=list(lines(out/'trace.jsonl.gz'))
    preserved=REPO/f'research/adaptive_modular_gause_stage6b/results/preflight/calibration_e51001_i51008_versioned_{policy}_{rule}'
    archived=list(lines(preserved/'trace.jsonl.gz'));assert len(new)==len(archived)==1200
    # Historical files contain only every-tenth parameter checkpoint. Reconstruct
    # the unchanged old learner to compare every intermediate parameter state.
    for t in range(1200):
        packet=env.packet(t);r=old.step(*packet)
        for key in TRACE_KEYS:
            assert r[key]==archived[t][key],('old reference drift',arch,rule,t,key)
            assert r[key]==new[t][key],('baseline trace mismatch',arch,rule,t,key,r[key],new[t][key])
        assert sha_bytes(old.theta.tobytes())==new[t]['theta_sha256'],('weights',arch,rule,t)
        assert digest(old,True)==new[t]['state_digest'],('state',arch,rule,t)
        if (t+1)%10==0:old_assess(old)
        assert digest(old,True)==new[t]['after_assess_digest'],('audit/state',arch,rule,t)
    return dict(architecture=arch,rule=rule,exact_steps=1200,archived_trace_verified=True,reconstructed_intermediate_reference=True)

def sha_bytes(data):
    import hashlib
    return hashlib.sha256(data).hexdigest()

def scratch_call(function,*args):
    # Starting after persistent state/inputs exist excludes them from the trace.
    # The total Python+NumPy traced peak is a conservative upper bound on newly
    # allocated explicit NumPy payload; numerical-library untraced workspace is RSS.
    gc.collect();tracemalloc.start();tracemalloc.reset_peak()
    result=function(*args);current,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
    return result,int(peak),int(current)

def continuation_and_scratch(out,arch,rule):
    env=Environment(51001);trace=list(lines(out/'trace.jsonl.gz'));cp=np.load(out/'checkpoints.npz')
    at=int(np.flatnonzero(cp['times']==550)[0]);obj=Learner.restore({k:cp[k][at] for k in ('theta','evidence')})
    peak_step=peak_assess=0;trace_current=0
    for t in range(550,650):
        packet=env.packet(t);input_bytes=sum(a.nbytes for a in packet)
        rec,peak,live=scratch_call(obj.step,*packet);peak_step=max(peak_step,peak+input_bytes);trace_current=max(trace_current,live)
        rec.pop('_geometry',None)
        for key in TRACE_KEYS:
            assert rec[key]==trace[t][key],('continuation',arch,rule,t,key)
        assert sha_bytes(obj.theta.tobytes())==trace[t]['theta_sha256']
        if (t+1)%10==0:
            _,peak,_=scratch_call(assess,obj);peak_assess=max(peak_assess,peak)
            j=int(np.flatnonzero(cp['times']==t+1)[0])
            np.testing.assert_array_equal(obj.theta,cp['theta'][j]);np.testing.assert_array_equal(obj.e.raw,cp['evidence'][j])
    assert peak_step<=65536,('step scratch upper bound',arch,rule,peak_step)
    assert peak_assess<=65536,('assessment scratch upper bound',arch,rule,peak_assess)
    return dict(architecture=arch,rule=rule,start=550,continuation_steps=100,
       step_traced_peak_plus_packet_bytes=peak_step,assessment_traced_peak_bytes=peak_assess,
       peak_live_traced_step_return_bytes=trace_current,scratch_limit_bytes=65536,
       note='Total traced Python+NumPy peak bounds explicit scratch conservatively; external library workspace is separately covered by RSS.')

def prefix_check():
    states={}
    for a in ARCHS:
        for rule in RULES:
            cp=np.load(ROOT/f'results/preflight/e51001_i51008_{a}_{rule}/checkpoints.npz')
            j=int(np.flatnonzero(cp['times']==100)[0]);states[a,rule]=cp['theta'][j]
    z,y,_,_=Environment(51001).packet(0);base=states['B','sgd']
    for a in ('B','E','F'):
        for rule in RULES:np.testing.assert_array_equal(states[a,rule],base)
    differences={}
    for a in ('C','D'):
        for rule in RULES:
            p=m.path(states[a,rule],a,z,0);q=m.path(base,'B',z,0)
            np.testing.assert_allclose(p,q,atol=1e-11,rtol=1e-11)
            differences[a+'_'+rule]=float(np.max(np.abs(p-q)))
    return dict(exact_B_E_F_parameter_prefix=True,composed_function_prefix_max_errors=differences,
                monolith_equivalence_not_claimed=True)

def checks():
    results=[];parity=[];continuations=[]
    source=json.loads((ROOT/'verification/preflight_source_lock.json').read_text())
    for name,expected in source.items():assert sha(REPO/name)==expected,('preflight source changed',name)
    for a in ARCHS:
        for rule in RULES:
            out=ROOT/f'results/preflight/e51001_i51008_{a}_{rule}'
            summary=json.loads((out/'summary.json').read_text())
            assert summary['commits']==1200 and summary['finite'] and summary['memory_payload_bytes']==14336 and summary['parameter_count']==448
            assert len(gzload(out/'protection_states.json.gz'))==120
            for name,value in summary['files'].items():assert sha(out/name)==value
            results.append(summary)
            if a in ('B','E'):parity.append(full_parity(out,a,rule))
            continuations.append(continuation_and_scratch(out,a,rule))
            print(json.dumps(dict(verified=a,rule=rule)),flush=True)
    result=dict(status='passed',trajectories=12,exact_baselines=parity,continuations=continuations,prefix=prefix_check(),
                worst_preflight_cpu_seconds=max(r['cpu_seconds'] for r in results),
                all_observers_included_in_trajectory_timing=True,neural_reporting_environments_opened=False)
    save(ROOT/'verification/preflight_checks.json',result)

def gate():
    check=json.loads((ROOT/'verification/preflight_checks.json').read_text());assert check['status']=='passed'
    assert json.loads((ROOT/'verification/preflight_extras.json').read_text())['status']=='passed'
    tests=(ROOT/'verification/tests_attempt_03.log').read_text();assert '\nOK\n' in tests
    used=used_cpu();worst=check['worst_preflight_cpu_seconds'];forecast=used+2*288*worst+1200
    passed=forecast<=7200
    save(ROOT/'verification/preflight.json',dict(reporting_authorized_by_checks=passed,all_verification_checks_pass=True,
        cpu_gate_pass=passed,charged_cpu_seconds=used,worst_preflight_cpu_seconds=worst,projected_total_cpu_seconds=forecast,
        safety_factor=2,reporting_trajectories=288,analysis_reserve_seconds=1200,cpu_ceiling_seconds=7200,
        preflight_checks_sha256=sha(ROOT/'verification/preflight_checks.json'),unit_tests_sha256=sha(ROOT/'verification/tests_attempt_03.log')))
    print(json.dumps(dict(passed=passed,forecast=forecast,charged=used,worst=worst)),flush=True)
    if not passed:raise SystemExit('CPU gate failed: reporting prohibited; stop for review')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['checks','gate']);a=p.parse_args()
    checks() if a.mode=='checks' else gate()
