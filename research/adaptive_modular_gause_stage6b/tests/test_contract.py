import json
from pathlib import Path
import numpy as np
from research.neural_pilot import core as n
from research.adaptive_modular_gause_stage5a.environment import Environment
from research.adaptive_modular_gause_stage5a.observers import assess
from research.adaptive_modular_gause_stage5c.adapters import calibration_class
from research.adaptive_modular_gause_stage5c.allocator import assignment
from research.adaptive_modular_gause_stage5c.analyze import aggregate
from research.adaptive_modular_gause_stage5c.metrics import CAL_GUARDS
from research.adaptive_modular_gause_stage6a.projection_diagnostic import project
from research.adaptive_modular_gause_stage6b.common import ROOT
from research.adaptive_modular_gause_stage6b.learner import learning_class
from research.adaptive_modular_gause_stage6b.observer import Observer
from research.adaptive_modular_gause_stage6b.statistics import estimate,adjust,evaluate


def saved_state():
    path=ROOT.parent/'adaptive_modular_gause_stage5c/results/preflight/calibration_e51001_i51008_versioned_nonempty_agem/checkpoints.npz'
    with np.load(path) as cp:return {k:np.array(cp[k][49],copy=True) for k in cp.files}


def test_same_state_history_contract_and_one_selected_commit():
    arrays=saved_state();env=Environment(51001)
    a=learning_class('nonempty').restore(51008,'agem',arrays)
    b=learning_class('nonempty').restore(51008,'gem',arrays)
    before=b.theta.copy();ra=a.step(*env.packet(500));rb=b.step(*env.packet(500))
    assert ra['winner']==rb['winner'] and ra['server']==rb['server']
    assert ra['sample_ids']==rb['sample_ids'] and ra['sample_capabilities']==rb['sample_capabilities']
    assert len(rb['sample_ids'])<=16 and b.e.raw.nbytes==14336 and b.theta.size==448
    assert int(b.counts[-1])==501 and int(b.e.g['revisions'].sum())==501
    assert np.array_equal(before[1-rb['winner']],b.theta[1-rb['winner']])
    assert set(b.__dict__)==set(a.__dict__) # No new persistent protection matrix/cache.
    assert min(rb['solver']['normalized_after'],default=0)>=-1e-8
    rows,which=b.sample(rb['winner'],rb['capability'],500)
    H=np.array([n.gradient(before[rb['winner']],rows[which==s]['z'],rows[which==s]['y'],np.zeros(16,bool)) for s in sorted(set(which))])
    weights=np.array([np.sum(which==s)/len(rows) for s in sorted(set(which))])
    m=n.gradient(before[rb['winner']],rows['z'],rows['y'],np.zeros(16,bool))
    assert np.allclose(weights@H,m,rtol=1e-12,atol=1e-12)


def test_observer_and_assessment_do_not_drive_gem_learning():
    arrays=saved_state();env=Environment(51001)
    observer=Observer(env.probes(2048))
    a=learning_class('nonempty',observer=observer).restore(51008,'gem',arrays)
    b=learning_class('nonempty').restore(51008,'gem',arrays)
    for t in range(500,510):
        z,y,qz,qy=env.packet(t);changed=qy.copy();changed[8:]+=100
        ra=a.step(z,y,qz,qy);rb=b.step(z,y,qz,changed)
        if t==504:assess(a)
        assert ra['server']==rb['server'] and ra['winner']==rb['winner']
        assert np.array_equal(a.theta,b.theta) and np.array_equal(a.owner,b.owner)
    assert len(observer.states)==1 and observer.capabilities
    assert all(r['sampled_conflict_after'] is not True for r in observer.capabilities)


def test_serving_precedes_current_targets_and_a1_does_not_replace_a0():
    arrays=saved_state();env=Environment(51001)
    a=learning_class('balanced').restore(51008,'gem',arrays)
    b=learning_class('balanced').restore(51008,'gem',arrays)
    z,y,qz,qy=env.packet(500)
    assert a.step(z,y,qz,qy)['server']==b.step(z,y*100,qz,qy*100)['server']
    saved=a.e.replay[4].copy();a.observe(0)
    assert np.array_equal(a.e.replay[4],saved) and int(a.e.g['pointers'][0])==0
    assert a.e.validate()


def test_storage_identity_lookup_and_projection_coordinate_permutation():
    c=np.array([[.2,.3,.7,.8],[.5,.4,.1,.2]]);owner=np.array([0,1,0,1])
    for p in ('balanced','nonempty'):
        x,xc=assignment(c,owner,[0,1],.1,p);y,yc=assignment(c[::-1],owner,[1,0],.1,p)
        assert np.array_equal(x,y) and np.array_equal(xc,yc)
    g=np.array([-1.,2.,-3.]);H=np.array([[1.,0.,1.],[0.,1.,0.]])
    perm=np.array([2,0,1]);v,_=project(g,H);w,_=project(g[perm],H[:,perm])
    assert np.allclose(w,v[perm],rtol=0,atol=1e-12)


def test_environment_averaging_and_zero_variance_inference():
    runs=[]
    for policy,values in [('balanced',[1.,9.]),('nonempty',[2.,6.])]:
        for init,value in enumerate(values):runs.append(dict(identity=dict(family='calibration',condition='versioned',rule='gem',policy=policy,environment=1,initialization=init),metrics={'mse_primary':value}))
    means={r['policy']:r['mse_primary'] for r in aggregate(runs)}
    assert (means['nonempty']-means['balanced'])/means['balanced']==-.2
    assert estimate([0.]*12)['p']==1 and estimate([-.2]*12)['p']==0
    assert estimate([0.]*12,True)['p']==0 and estimate([.1]*12,True)['p']==1
    assert estimate([.05,.05],True)['p']==1


def test_ten_test_family_all_guards_and_guard_veto():
    rows=[]
    for env in range(12):
        for policy in ('balanced','nonempty'):
            for rule in ('sgd','agem','gem'):
                value=.7 if rule=='gem' else 1.
                rows.append(dict(policy=policy,rule=rule,environment=env,mse_primary=value,**{k:value for k in CAL_GUARDS}))
    tests,comparisons,pairs,guards=evaluate(rows)
    assert len(tests)==10 and len(guards)==960 and len(pairs)==48
    assert comparisons[0]['retention_led_protection_repair'] and comparisons[1]['retention_led_protection_repair']
    next(r for r in rows if r['policy']=='nonempty' and r['rule']=='gem' and r['environment']==0)['final_A0']=2.
    _,comparisons,_,_=evaluate(rows)
    assert not comparisons[0]['retention_led_protection_repair'] and not comparisons[3]['joint_prediction_retention_success']
    example=[dict(p=p) for p in [.001,.009,.02,.2]];adjust(example)
    assert np.allclose([r['holm_p'] for r in example],[.004,.027,.04,.2])
