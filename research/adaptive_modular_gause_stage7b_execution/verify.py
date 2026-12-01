"""Independent raw-artifact, endpoint and statistical verification; no new learning."""
import json
from pathlib import Path
import numpy as np
from scipy import stats
from .common import ROOT,REPO,CFG,ARCHS,RULES,sha,save,lines,gzload,check_lock
from .model import ROUTES,WIDTHS,expand,PARAMETERS
from . import model as m

def independent_endpoints(curves):
    table={(r['visit'],r['updates']):r for r in curves};out={}
    points={'A0_after_B':[(1,100,0)],'A0_after_A1':[(4,100,0)],'BCD_after_A1':[(4,100,s) for s in (1,2,3)],
      'A0_before_return1':[(6,0,0)],'A0_before_return2':[(10,0,0)],'A1_before_return':[(9,0,4)],
      'BCD_before_returns':[(5,0,1),(7,0,2),(8,0,3),(11,0,1)],'final_A0':[(11,100,0)],'final_A1':[(11,100,4)],
      'final_BCD':[(11,100,s) for s in (1,2,3)]}
    for name,locations in points.items():
        for suffix,kind in (('','served'),('_best','best')):out[name+suffix]=float(sum(table[v,u][kind][s] for v,u,s in locations)/len(locations))
    return out

def verify_preflight_extras():
    from .analyze import summarize
    rows=[]
    for a in ARCHS:
        for rule in RULES:
            out=ROOT/f'results/preflight/e51001_i51008_{a}_{rule}';summary=json.loads((out/'summary.json').read_text());tr=list(lines(out/'trace.jsonl.gz'))
            counts=np.zeros(len(WIDTHS[a]),int)
            for rec in tr:
                expected=sorted(set(np.array(ROUTES[a])[rec['winner']].ravel().tolist())) if a=='G' else list(ROUTES[a][rec['winner']])
                assert expected==rec['active_modules'] and set(rec['nonzero_blocks'])<=set(expected)
                assert len(rec['sample_ids'])<=16
                for j in expected:counts[j]+=1
            assert counts.tolist()==summary['resources']['module_opportunities'][:len(counts)]
            assert summary['resources']['learner_counters']['scoring_forward_units']==1200*8*sum(WIDTHS[a])
            assert summary['resources']['learner_counters']['scoring_path_examples']==1200*8*len(ROUTES[a])
            if a=='G':
                work=summary['resources']['routing_work']
                assert work['serving_dispatch_example_modules']==1200*16*2
                assert work['current_expert_backward_unit_examples']==1200*16*14
                assert work['serving_gate_affine_multiplies']==1200*16*48
            else:
                old=REPO/f'research/adaptive_modular_gause_stage7a_execution/results/preflight/e51001_i51008_{a}_{rule}'
                if a!='H':
                    for x,y in zip(gzload(out/'curves.json.gz'),gzload(old/'curves.json.gz')):
                        for k in ('losses','served','best'):np.testing.assert_array_equal(x[k],y[k])
            summarize(out)
            cp=np.load(out/'checkpoints.npz');verify_metadata(cp,tr,a,rule)
            if a=='G':verify_routed_geometry(out,cp,np.load(out/'gradient_geometry.npz'),tr,51001)
            rows.append(dict(architecture=a,rule=rule,analysis_inputs_passed=True,counters_passed=True))
    import os,platform,sys
    environment=dict(python=sys.version,numpy=np.__version__,scipy=__import__('scipy').__version__,platform=platform.platform(),machine=platform.machine(),
        rss_units='bytes' if sys.platform=='darwin' else 'KiB',numerical_thread_environment={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS')})
    assert all(v=='1' for v in environment['numerical_thread_environment'].values())
    try:
        from threadpoolctl import threadpool_info
        environment['threadpools']=threadpool_info();assert all(x['num_threads']==1 for x in environment['threadpools'])
    except ImportError:environment['threadpools']='threadpoolctl unavailable; environment limits recorded'
    save(ROOT/'verification/preflight_extras.json',dict(status='passed',configurations=rows,baseline_evaluator_parity=True,work_counters_verified=True,environment=environment))

def verify_metadata(cp,trace,a,rule):
    from .state import State
    for index,t in enumerate(cp['times']):
        e=State(a,rule,0,cp['evidence'][index]);e.validate()
        for k in range(5):
            n=int(e.cap[k]['count'][0])
            for slot,row in enumerate(e.replay[k,:n]):
                tt,j=divmod(int(row['id']),64);rec=trace[tt]
                assert rec['capability']==k
                route=rec['prediction_routes'][j] if a=='G' else rec['server']
                probability=rec['prediction_probabilities'][j][0] if a=='G' else .5 if a in ('C','D','H') else 1.
                assert int(e.cap[k]['replay_recorded_route'][slot])==route
                assert e.recorded_probability(k,slot)==float(np.float32(probability))
        assert np.isfinite(e.cap['ema']).all()

def verify_routed_geometry(out,cp,geo,trace,environment):
    from .learner import Learner
    from .observer import Observer
    from research.adaptive_modular_gause_stage5a.environment import Environment
    env=Environment(environment);probes=env.probes(2048);caps=gzload(out/'protection_capabilities.json.gz')
    # Three prospectively fixed checkpoints include both versions and recurrence.
    for t in (500,600,1000):
        j=t//10-1;rec=trace[t-1];z,y,_,_=env.packet(t-1);before=geo['before_theta'][j];active=rec['active_modules']
        gate=m.route(before,z)
        np.testing.assert_array_equal(gate[3],rec['prediction_routes']);np.testing.assert_array_equal(gate[2],rec['prediction_probabilities'])
        np.testing.assert_array_equal(gate[0],rec['prediction_logits'])
        np.testing.assert_allclose(m.routed_gradient(before,z,y,active=active),geo['g'][j],atol=1e-12,rtol=1e-12)
        at=int(np.flatnonzero(cp['times']==t)[0]);obj=Learner.restore({k:cp[k][at] for k in ('theta','evidence')})
        if obj.rule=='agem':
            rows,kk=obj.sample(None,rec['capability'],t-1)
            assert rows['id'].tolist()==rec['sample_ids'] and kk.tolist()==rec['sample_capabilities']
            memory=m.routed_gradient(before,rows['z'],rows['y'],active=active)
            np.testing.assert_allclose(memory,geo['memory'][j],atol=1e-12,rtol=1e-12)
        # Independently materialize hybrid parameter vectors, not the observer's
        # algebraic output substitutions, on every old capability at these points.
        expert=before.copy();expert[:392]=obj.theta[:392];router=before.copy();router[392:]=obj.theta[392:]
        for row in [r for r in caps if r['t']==t-1]:
            pz,py=probes[row['capability']];old=m.routed(before,pz);new=m.routed(obj.theta,pz)
            base=float(np.mean((old-py)**2));change=float(np.mean((new-py)**2)-base)
            np.testing.assert_allclose(change,row['historical_change'],atol=1e-12,rtol=1e-12)
            np.testing.assert_allclose(float(np.mean((m.routed(expert,pz)-py)**2)-base),row['expert_only_change'],atol=1e-12)
            np.testing.assert_allclose(float(np.mean((m.routed(router,pz)-py)**2)-base),row['gate_only_change'],atol=1e-12)
            flips=np.any(m.route(before,pz)[1]!=m.route(obj.theta,pz)[1],axis=1)
            assert float(flips.mean())==row['route_flip_fraction']

def main():
    check_lock();summaries=[];raw_metrics={};geometries=0;snapshots=0
    for e in CFG['environments']:
        for i in CFG['initializations']:
            for a in ARCHS:
                for rule in RULES:
                    out=ROOT/f'results/reporting/e{e}_i{i}_{a}_{rule}';summary=json.loads((out/'summary.json').read_text());summaries.append(summary)
                    assert summary['identity']==dict(environment=e,initialization=i,architecture=a,rule=rule)
                    for name,value in summary['files'].items():assert sha(out/name)==value
                    trace=list(lines(out/'trace.jsonl.gz'));curves=gzload(out/'curves.json.gz');cp=np.load(out/'checkpoints.npz');geo=np.load(out/'gradient_geometry.npz')
                    assert len(trace)==1200 and len(curves)==72 and len(cp['times'])==144
                    assert cp['theta'].shape==(144,PARAMETERS[a]) and cp['evidence'].shape==(144,14336)
                    assert np.isfinite(cp['theta']).all();snapshots+=len(cp['times'])
                    endpoints=independent_endpoints(curves)
                    endpoints['mse_primary']=sum(r['served_loss'] for r in trace[100:])/1100
                    for name,value in endpoints.items():np.testing.assert_allclose(value,summary['metrics'][name],atol=1e-12,rtol=1e-12)
                    raw_metrics[e,i,a,rule]=endpoints
                    verify_metadata(cp,trace,a,rule)
                    if a=='G':verify_routed_geometry(out,cp,geo,trace,e)
                    counts=np.zeros(len(WIDTHS[a]),dtype=int)
                    for t,r in enumerate(trace):
                        assert r['t']==t+1
                        expected=sorted(set(np.array(ROUTES[a])[r['winner']].ravel().tolist())) if a=='G' else list(ROUTES[a][r['winner']])
                        assert r['active_modules']==expected
                        assert set(r['nonzero_blocks'])<=set(r['active_modules']);assert len(r['sample_ids'])<=16
                        assert all(identity//64<t for identity in r['sample_ids']) and r['capability'] not in r['sample_capabilities']
                        for j in r['active_modules']:counts[j]+=1
                    assert counts.tolist()==summary['resources']['module_opportunities'][:len(counts)]
                    for j in range(120):
                        t=(j+1)*10;r=trace[t-1];active=r['active_modules']
                        full=np.zeros(PARAMETERS[a],dtype=bool);start=0
                        for module,width in enumerate(WIDTHS[a]):
                            if module in active:full[start:start+14*width]=True
                            start+=14*width
                        if a=='G':full[392:]=True
                        for key in ('g','raw','applied','memory'):assert np.all(geo[key][j][~full]==0)
                        # Preserve compact reduction order for projection verification.
                        g=geo['g'][j][full];h=geo['memory'][j][full];raw=g.copy()
                        if np.max(np.abs(h))>0:
                            unit=h/np.max(np.abs(h));unit/=np.linalg.norm(unit)
                            if g@unit<0:raw-=float(g@unit)*unit
                        np.testing.assert_allclose(raw,geo['raw'][j][full],atol=1e-11,rtol=1e-11)
                        scale=min(1.,10/np.linalg.norm(raw)) if np.linalg.norm(raw)>0 else 1.
                        np.testing.assert_allclose(raw*scale,geo['applied'][j][full],atol=1e-11,rtol=1e-11)
                        k=int(np.flatnonzero(cp['times']==t)[0]);before=geo['before_theta'][j];after=cp['theta'][k]
                        np.testing.assert_array_equal(after[~full],before[~full]);np.testing.assert_allclose(after,before-.03*geo['applied'][j],atol=1e-14,rtol=0)
                        if rule=='agem':assert h@geo['applied'][j][full]>=-1e-10*max(1.,np.linalg.norm(h)*np.linalg.norm(raw))
                        geometries+=1
                    for row in gzload(out/'protection_capabilities.json.gz'):
                        if not row['overlap_modules'] and not row.get('router_overlap',False):
                            assert abs(row['historical_change'])<1e-12 and abs(row['probe_dot'])<1e-12
                        if row['block_changes']:np.testing.assert_allclose(sum(row['block_changes'])+row['interaction'],row['historical_change'],atol=1e-13)
                    for row in gzload(out/'module_removals.json.gz'):
                        assert row['useful']==(row['removal_cost']>max(.01,.1*row['full_loss']))
                        np.testing.assert_allclose(row['removed_loss']-row['full_loss'],row['removal_cost'],atol=1e-13)
    result=json.loads((ROOT/'analysis/statistics.json').read_text());envmeans={}
    for e in CFG['environments']:
        for a in ARCHS:
            for rule in RULES:
                envmeans[e,a,rule]={k:sum(raw_metrics[e,i,a,rule][k] for i in CFG['initializations'])/2 for k in raw_metrics[e,CFG['initializations'][0],a,rule]}
    for test in result['tests']:
        a,_,b,rule=test['comparison'].split('_');k=test['endpoint']
        values=np.array([(envmeans[e,a,rule][k]-envmeans[e,b,rule][k])/envmeans[e,b,rule][k] for e in CFG['environments']])
        np.testing.assert_allclose(values.mean(),test['mean'],atol=1e-12,rtol=1e-12)
        if np.all(values==values[0]):p=(0. if values[0]<.05 else 1.) if test['kind']=='noninferiority' else (1. if values[0]==0 else 0.)
        elif test['kind']=='noninferiority':p=stats.ttest_1samp(values,.05,alternative='less').pvalue
        else:p=stats.ttest_1samp(values,0.).pvalue
        np.testing.assert_allclose(p,test['p'],atol=1e-10,rtol=1e-8)
    order=np.argsort([t['p'] for t in result['tests']],kind='stable')
    corrected=np.minimum(1,np.maximum.accumulate(np.array([result['tests'][j]['p'] for j in order])*np.arange(8,0,-1)))
    for j,p in zip(order,corrected):np.testing.assert_allclose(p,result['tests'][j]['holm_p'],atol=1e-14)
    for row in result['guards']:
        a,_,b,rule=row['comparison'].split('_');k=row['endpoint'];e=row['environment']
        aa=envmeans[e,a,rule][k];bb=envmeans[e,b,rule][k]
        assert row['passed']==(aa-bb<=max(.01,.1*bb))
    assert len(result['tests'])==8 and len(result['guards'])==1920
    prior=json.loads((ROOT/'verification/prior_files_sha256.json').read_text());changed=[]
    for name,expected in prior.items():
        path=ROOT/'archive/README-at-ff0f28c.md' if name=='README.md' else REPO/name
        if sha(path)!=expected:changed.append(name)
    assert not changed,changed
    save(ROOT/'verification/final_checks.json',dict(status='passed',reporting_trajectories=len(summaries),snapshot_states=snapshots,
        gradient_geometry_states=geometries,primary_tests=8,guard_rows=1920,prior_files_verified=len(prior),prior_changes_except_archived_readme=changed,
        statistical_verifier='Independent endpoint extraction, scipy ttest_1samp, vector Holm and direct guard calculation',
        limitation='Probe and removal values are reproducible from locked source/raw states; this verifier checks their invariants, not an independent retraining study.'))
    print(json.dumps(dict(verified_runs=len(summaries),geometry_states=geometries,guards=1920)),flush=True)
if __name__=='__main__':
    import sys
    verify_preflight_extras() if '--preflight' in sys.argv else main()
