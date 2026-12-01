"""Independent raw endpoint, inference, constraint, version and preservation audit."""
import csv
import gzip
import json
from collections import Counter,defaultdict
import numpy as np
from scipy import stats
from research.adaptive_modular_gause_stage5a.state import Evidence
from research.adaptive_modular_gause_stage5a.environment import SCHEDULE,PARENTS
from research.adaptive_modular_gause_stage5c.allocator import MAPS
from research.adaptive_modular_gause_stage6a.projection_diagnostic import normalized
from .common import ROOT,REPO,save,sha,jsonlines,check_lock
from .preflight import resume,numerical,equal


def endpoints(path,trace):
    b={(r['visit'],r['when']):r for r in json.loads((path/'boundaries.json').read_text())}
    out={'mse_primary':float(np.mean([r['served_loss'] for r in trace[100:]]))}
    for suffix,kind in (('','served'),('_best','best')):
        def loss(visit,when,caps):return float(np.mean(np.array(b[visit,when][kind])[caps]))
        out.update({
            'A0_after_B'+suffix:loss(1,'after',0),
            'A0_after_A1'+suffix:loss(4,'after',0),
            'BCD_after_A1'+suffix:loss(4,'after',[1,2,3]),
            'A0_before_return1'+suffix:loss(6,'before',0),
            'A0_before_return2'+suffix:loss(10,'before',0),
            'A1_before_return'+suffix:loss(9,'before',4),
            'BCD_before_returns'+suffix:float(np.mean([loss(v,'before',c) for v,c in [(5,1),(7,2),(8,3),(11,1)]])),
            'final_A0'+suffix:loss(11,'after',0),
            'final_A1'+suffix:loss(11,'after',4),
            'final_BCD'+suffix:loss(11,'after',[1,2,3])})
    return out


def main():
    check_lock();cfg=json.loads((ROOT/'configs/protocol.json').read_text())
    paths=sorted((ROOT/'results/reporting').iterdir());assert len(paths)==144
    expected={(e,i,p,r) for e in cfg['environments'] for i in cfg['initializations'] for p in ('balanced','nonempty') for r in ('sgd','agem','gem')}
    seen=set();raw={};prefixes={};prefixgroups=Counter();hashes=0;versionstates=0;geometry=0;qpchecks=0;continuations=0;gem_steps=0;sample_examples=0
    for path in paths:
        summary=json.loads((path/'summary.json').read_text());ident=summary['identity'];p=ident['policy'];rule=ident['rule'];e=ident['environment'];ini=ident['initialization']
        key=(e,ini,p,rule);assert key not in seen;seen.add(key)
        for name,digest in summary['files'].items():assert sha(path/name)==digest;hashes+=1
        assert summary['commits']==summary['resources']['commits']==1200 and summary['parameter_count']==448 and summary['finite']
        assert summary['memory_payload_bytes']==14336 and summary['resources']['assignment_calls']==1100
        assert summary['resources']['map_cost_evaluations']==1100*len(MAPS[p])
        trace=list(jsonlines(path/'trace.jsonl.gz'));assert len(trace)==1200
        pointers=[0,1,2,3];protection=[-1]*5;previous=-1;history=[];history_examples=0
        for t,record in enumerate(trace):
            cap=SCHEDULE[t//100]
            if cap!=previous:
                if previous>=0:
                    counts=Counter(history[-50:]);largest=max(counts.values())
                    protection[previous]=next(k for k in reversed(history[-50:]) if counts[k]==largest)
                history=[];previous=cap
            pointers[PARENTS[cap]]=cap
            assert record['t']==t+1 and record['capability']==cap and record['pointers']==pointers and record['protection']==protection
            assert tuple(record['owner']) in MAPS[p]
            assert record['winner']==(0 if t<100 else record['owner'][PARENTS[cap]])
            assert len(record['sample_ids'])==len(record['sample_capabilities'])<=16
            for sid,s in zip(record['sample_ids'],record['sample_capabilities']):
                assert sid//64<t and sid%64<16 and SCHEDULE[(sid//64)//100]==s
                assert s!=cap and protection[s]==record['winner'];sample_examples+=1
            history_examples+=len(record['sample_ids'])
            if rule=='sgd':assert record['sample_ids']==[] and not record['projected']
            if rule=='agem':assert record['projection_constraint']>=-1e-8
            if rule=='gem':
                info=record['solver'];gem_steps+=1
                assert info['min_normalized_constraint']>=-1e-8 and info['stationarity_residual']<1e-8
                assert all(x>=-1e-8 for x in info['normalized_after'])
                assert np.isclose(info['current_dot'],record['direction_norm']**2,rtol=1e-9,atol=1e-8)
                assert sum(info['sample_counts'])==len(record['sample_ids'])
            history.append(record['winner'])
        assert history_examples==summary['resources']['memory_forward_examples']==summary['resources']['memory_backward_examples']==summary['resources']['history_gradient_examples']
        with np.load(path/'checkpoints.npz') as cp:
            assert cp['theta'].shape==(120,2,224) and cp['evidence'].shape==(120,14336)
            prefix={k:cp[k][:10].copy() for k in cp.files}
            group=(e,ini)
            if group in prefixes:assert equal(prefix,prefixes[group])
            else:prefixes[group]=prefix
            prefixgroups[group]+=1
            for j,packed in enumerate(cp['evidence']):
                evidence=Evidence(packed);assert evidence.validate();versionstates+=1
                assert int(evidence.g['t'])==int(cp['counts'][j,-1])==(j+1)*10
                assert int(evidence.g['revisions'].sum())==(j+1)*10
            with np.load(path/'protection_geometry.npz') as data:
                assert len(data['g'])==120
                for j in range(120):
                    g=data['g'][j];mask=data['capabilities'][j]>=0;H=data['H'][j][mask];v=data['raw'][j];w=data['weights'][j][mask]
                    if rule=='sgd':assert np.allclose(v,g,rtol=0,atol=1e-12)
                    elif rule=='agem':
                        m=w@H if len(H) else np.zeros(224);wanted=g.copy()
                        if m@m>0 and g@m<0:wanted=g-(g@m)/(m@m)*m
                        assert np.allclose(v,wanted,rtol=1e-10,atol=1e-11)
                    else:
                        A,_,keep=normalized(H);alpha=data['dual'][j][mask][keep]
                        assert np.all(alpha>=-1e-8) and np.linalg.norm(v-g-A.T@alpha)<1e-8
                        if len(A):assert min(A@v)>=-1e-8 and max(abs(alpha*(A@v)))<1e-8
                        assert np.isclose(g@v,v@v,atol=1e-8)
                    clipped=v*min(1.,10/np.linalg.norm(v)) if np.linalg.norm(v)>0 else v
                    assert np.allclose(clipped,data['update'][j],rtol=0,atol=1e-12)
                    rec=trace[(j+1)*10-1];after=cp['theta'][j,rec['winner']]
                    assert np.allclose(after,data['before_theta'][j]-.03*clipped,rtol=0,atol=1e-14)
                    geometry+=1
        if e==cfg['environments'][0] and ini==cfg['initializations'][0]:
            resume(path);qpchecks+=numerical(path);continuations+=1
        raw[(p,rule,e,ini)]=endpoints(path,trace)
        assert raw[(p,rule,e,ini)]['mse_primary']==summary['metrics']['mse_primary']
    assert seen==expected and len(prefixes)==24 and all(v==6 for v in prefixgroups.values())
    means={}
    for p,rule,e,ini in raw:
        if (p,rule,e) in means:continue
        entries=[raw[p,rule,e,i] for i in cfg['initializations']]
        means[p,rule,e]={k:sum(r[k] for r in entries)/2 for k in entries[0]}
    with (ROOT/'analysis/environment_metrics.csv').open() as stream:
        for row in csv.DictReader(stream):
            original_means=means[row['policy'],row['rule'],int(row['environment'])]
            for key,value in original_means.items():assert abs(value-float(row[key]))<1e-12
    contrasts={
        'nonempty_gem_vs_nonempty_agem':(('nonempty','gem'),('nonempty','agem')),
        'balanced_gem_vs_balanced_agem':(('balanced','gem'),('balanced','agem')),
        'nonempty_gem_vs_balanced_gem':(('nonempty','gem'),('balanced','gem')),
        'nonempty_gem_vs_balanced_agem':(('nonempty','gem'),('balanced','agem'))}
    tests=json.loads((ROOT/'analysis/tests.json').read_text());assert len(tests)==10
    calculated=[]
    for row in tests:
        a,b=contrasts[row['comparison']];metric=row['endpoint']
        values=np.array([(means[*a,e][metric]-means[*b,e][metric])/means[*b,e][metric] for e in cfg['environments']])
        noninfer=row['kind']=='noninferiority';constant=np.all(values==values[0])
        center=float(values[0]) if constant else float(values.mean());se=0. if constant else float(stats.sem(values))
        if constant:
            pv=(0. if center<.05 else 1.) if noninfer else (1. if center==0 else 0.)
        else:pv=float(stats.ttest_1samp(values,.05 if noninfer else 0.,alternative='less' if noninfer else 'two-sided').pvalue)
        assert abs(row['mean']-center)<1e-12 and abs(row['p']-pv)<1e-12 and row['n']==12
        if noninfer:
            assert abs(row['upper_one_sided']-(center+stats.t.ppf(.95,11)*se))<1e-12
            assert abs(row['simultaneous_upper_one_sided']-(center+stats.t.ppf(.995,11)*se))<1e-12
        else:
            for label,probability in [('lower',.025),('upper',.975),('simultaneous_lower',.0025),('simultaneous_upper',.9975)]:
                assert abs(row[label]-(center+stats.t.ppf(probability,11)*se))<1e-12
            assert row['improving_environments']==int(sum(values<0))
        calculated.append(pv)
    order=np.argsort(calculated,kind='stable');adjusted=np.maximum.accumulate(np.array(calculated)[order]*np.arange(10,0,-1)).clip(0,1)
    for index,pv in zip(order,adjusted):assert abs(tests[index]['holm_p']-pv)<1e-12
    failures=defaultdict(set);guardcount=0
    with gzip.open(ROOT/'analysis/retention_guards.csv.gz','rt') as stream:
        for row in csv.DictReader(stream):
            a,b=contrasts[row['comparison']];e=int(row['environment']);metric=row['endpoint'];x=means[*a,e][metric];y=means[*b,e][metric]
            delta=x-y;tol=max(.01,.1*y);passed=delta<=tol
            assert abs(x-float(row['candidate_loss']))<1e-12 and abs(y-float(row['reference_loss']))<1e-12
            assert abs(delta-float(row['difference']))<1e-12 and tol==float(row['tolerance']) and (row['passed']=='True')==passed
            if not passed:failures[row['comparison']].add(e)
            guardcount+=1
    assert guardcount==960
    for row in tests:
        if row['kind']=='noninferiority':assert row['noninferiority_pass']==(row['upper_one_sided']<.05 and row['holm_p']<.05)
        else:assert row['benefit_pass']==(row['mean']<=-.1 and row['upper']<0 and row['holm_p']<.05 and row['improving_environments']>=8)
    comparisons=json.loads((ROOT/'analysis/comparisons.json').read_text())
    for row in comparisons:
        subset=[r for r in tests if r['comparison']==row['comparison']]
        prediction=next(r for r in subset if r['kind']=='reduction' and r['endpoint']=='mse_primary')
        assert row['retention_failed_environments']==len(failures[row['comparison']])
        assert row['joint_prediction_retention_success']==(prediction['benefit_pass'] and not failures[row['comparison']])
        if row['retention_led_protection_repair'] is not None:
            a1=[r for r in subset if r['endpoint'].startswith('A1_')];ni=next(r for r in subset if r['kind']=='noninferiority')
            assert row['retention_led_protection_repair']==(all(r['benefit_pass'] for r in a1) and ni['noninferiority_pass'] and not failures[row['comparison']])
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    for name,digest in prior.items():assert sha(ROOT/'archive/README-at-4b174dc.md' if name=='README.md' else REPO/name)==digest,name
    save(ROOT/'verification/final_checks.json',dict(passed=True,reporting_trajectories=144,reporting_updates=172800,
        raw_files_verified=hashes,version_states_verified=versionstates,common_prefix_groups=24,geometry_states_verified=geometry,
        gem_step_certificates=gem_steps,sampled_example_versions_checked=sample_examples,reporting_continuations=continuations,
        continuation_updates=600,independent_reporting_qp_solutions=qpchecks,paired_tests_recomputed=10,retention_guards_recomputed=guardcount,
        prior_files_preserved=len(prior),unit_tests=14,source_lock_intact=True))
    print(json.dumps(dict(passed=True,trajectories=144,geometry_states=geometry,guards=guardcount,tests=10,prior_files=len(prior))),flush=True)


if __name__=='__main__':main()
