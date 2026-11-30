"""Profile -> equal-budget development selection -> source lock -> 144 reports."""
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import argparse,concurrent.futures,hashlib,json,platform,resource,shutil,subprocess,sys,time
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
from .core import ARMS,MAPS,Config,Stream,simulate,digest,VERSION,dormant_mask

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'research/neural_pilot/results'
SOURCES=('research/neural_pilot/core.py','research/neural_pilot/study.py','research/neural_pilot/preflight.py',
         'research/linear_pilot/core.py','mechlab/engine.py','mechlab/envs.py','mechlab/learner.py','mechlab/__init__.py')
PLAN={'version':VERSION,'architectures':['homogeneous','heterogeneous'],'conditions':['unchanged','changed'],
      'report_environment_seeds':[1101,1102,1103],'report_initialization_seeds':[2201,2202],
      'development_environment_seeds':[9201,9202],'development_initialization_seed':3401,
      'lambda_candidates':[0,.125,.25,.5,1,1.5],'switch_cost_candidates':[0,.01,.03,.1,.3,1],
      'fixed_map_candidates':list(MAPS),'selection':'lowest mean pre-update MSE across both conditions and development environments, per architecture',
      'n_reporting':144,'n_development':144,'workers':2,'cpu_budget_seconds':7200,
      'go_rule':{'primary':'mean pre-update MSE','minimum_relative_improvement':.10,
                 'comparators':['fixed','selected_fixed','matching','competence'],
                 'minimum_environments_improved':2,'retention_max_relative_harm':.10,
                 'retention_absolute_floor':.01,'require_both_return_conditions':True,
                 'positive':'all comparator benefit gates, with no protected-metric harm in any environment',
                 'negative':'at least 10% primary mean harm versus a strong fixed/adaptive baseline and harm in at least 2/3 environments',
                 'otherwise':'inconclusive; not proof of equivalence'},
      'uncertainty':'paired environment means, both initialization seeds averaged within environment; enumerate 27 cluster bootstrap resamples; exploratory only'}

def canonical(x):return json.loads(json.dumps(x,sort_keys=True))
def save(path,x):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n');temp.replace(path)
def source_hashes():return {p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}

def resources(state,stream,events,arm,wall,cpu):
    T,c=stream.T,stream.cfg;mono=arm=='monolith';h=32 if mono else 16;n=1 if mono else 2
    diag_events=len(events)
    return {'trainable_parameters':int(state['theta'].size),'parameter_bytes':state['theta'].nbytes,
            'persistent_array_bytes':sum(v.nbytes for v in state.values() if isinstance(v,np.ndarray)),
            'persistent_array_budget_bytes':4000,'gradient_updates':T,'gradient_examples':T*c.batch,
            'pre_prediction_examples':T*c.batch*n,'quality_prediction_examples':T*c.batch,
            'evaluation_examples':diag_events*5*c.eval_size*n,
            'diagnostic_forward_examples':T*2*5*c.diag_size*n if diag_events else 0,
            'diagnostic_gradient_examples':diag_events*4*c.diag_size*n,
            'learning_forward_multiplications':int(T*c.batch*13*h*(n+1)),
            'learning_backward_multiplications_proxy':int(T*c.batch*14*h),
            'cpu_seconds':cpu,'wall_seconds':wall,
            'worker_peak_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=='darwin' else 1024)}

def work(job):
    phase,arch,condition,es,init,arm,cfgdict,source_hash=job
    cfg=Config(**cfgdict)
    identity=canonical({'phase':phase,'architecture':arch,'condition':condition,'environment_seed':es,
                        'initialization_seed':init,'arm':arm,'config':asdict(cfg),'source_hash':source_hash})
    ident=digest(identity)[:20];folder=BASE/phase/'runs'/ident;folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/'summary.json'
    if result_path.exists():
        result=json.loads(result_path.read_text());assert result['identity']==identity
        for p,h in result.get('file_hashes',{}).items():assert hashlib.sha256((folder/p).read_bytes()).hexdigest()==h
        return result
    start=time.perf_counter();cpu=time.process_time();stream=Stream(es,condition=='changed',cfg)
    diagnostics=phase!='development'
    checkpoint=folder/'checkpoint.npz' if diagnostics else None
    sid=canonical(dict(identity,stream_hash=stream.hash))
    state,trace,events=simulate(stream,arch,arm,init,cfg,diagnostics=diagnostics,checkpoint=checkpoint,identity=sid)
    assert state['theta'].size==448 and state['counts'].sum()==stream.T
    assert np.isfinite(state['theta']).all() and np.isfinite(trace['loss']).all()
    metrics={'mse':float(trace['loss'].mean()),'cumulative_error':float(trace['loss'].sum()),
             'tie_expected_mse':float(trace['tie_expected_loss'].mean()),
             'serving_tie_rounds':int((trace['tie_count']>1).sum()),
             'recipient_switches':int(trace['recipient_switch'].sum()),
             'map_switches':int(trace['map_switches'].sum()),'clipped_updates':int(trace['clipped'].sum())}
    hashes={}
    if diagnostics:
        returns=[e for e in events if e['block']>=4 and e['updates']==0]
        unchanged=[e for e in returns if not(condition=='changed' and e['regime']==0)]
        final=events[-1];after_A=next(e for e in events if e['block']==4 and e['updates']==cfg.block)
        metrics.update({'zero_shot_all':float(np.mean([e['served'][e['regime']] for e in returns])),
                        'zero_shot_unchanged':float(np.mean([e['served'][e['regime']] for e in unchanged])),
                        'dormant_after_A':float(np.mean(after_A['served'][1:])),
                        'final_macro':float(np.mean(final['served']))})
        mask=dormant_mask(stream.regimes)
        d=trace['dormant_delta'][mask]
        metrics.update({'dormant_positive_damage_sum':float(np.maximum(d,0).sum()),
                        'dormant_positive_transfer_sum':float(np.maximum(-d,0).sum()),
                        'dormant_net_change_sum':float(d.sum())})
        with (folder/'trace.tmp').open('wb') as f:np.savez_compressed(f,**trace)
        (folder/'trace.tmp').replace(folder/'trace.npz')
        save(folder/'events.json',events)
        for p in ('trace.npz','events.json','checkpoint.npz'):hashes[p]=hashlib.sha256((folder/p).read_bytes()).hexdigest()
    result={'run_id':ident,'identity':identity,'stream_hash':stream.hash,'family':stream.family.tolist(),
            'metrics':metrics,'update_counts':state['counts'].tolist(),'file_hashes':hashes,
            'resources':resources(state,stream,events,arm,time.perf_counter()-start,time.process_time()-cpu)}
    assert result['resources']['persistent_array_bytes']<=4000
    save(result_path,result);return result

def execute(jobs,phase,budget_used,upper_run_cpu):
    directory=BASE/phase;directory.mkdir(parents=True,exist_ok=True)
    # Conservative full-phase reservation; the actual studies are far below ceiling.
    if budget_used+len(jobs)*upper_run_cpu>PLAN['cpu_budget_seconds']:
        raise RuntimeError('CPU reservation exceeds the approved budget; reporting will not start')
    results=[];start=time.perf_counter();used=budget_used
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        # Bounded dispatch: at most two active jobs; audit the budget after each pair.
        for offset in range(0,len(jobs),2):
            if used+2*upper_run_cpu>PLAN['cpu_budget_seconds']:raise RuntimeError('CPU budget stop')
            batch=list(pool.map(work,jobs[offset:offset+2]));results.extend(batch)
            used+=sum(r['resources']['cpu_seconds'] for r in batch)
            if len(results)%24==0:print(f'{phase}: {len(results)}/{len(jobs)}, cumulative CPU {used:.2f}s',flush=True)
    (directory/'runs.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in results))
    save(directory/'manifest.json',{'phase':phase,'runs':len(results),'workers':2,'numerical_threads_per_worker':1,
                                  'wall_seconds':time.perf_counter()-start,'phase_worker_cpu_seconds':used-budget_used,
                                  'cumulative_study_cpu_seconds':used,'python':platform.python_version(),
                                  'numpy':np.__version__,'platform':platform.platform(),'time':time.strftime('%Y-%m-%dT%H:%M:%S%z')})
    return results,used

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['profile','develop','report']);args=ap.parse_args()
    BASE.mkdir(exist_ok=True)
    pre=json.loads((BASE/'preflight/results.json').read_text());assert pre['passed'],'Scientific preflight failed'
    plan=canonical(dict(PLAN,learning_rate=pre['selected_lr']))
    hashes=source_hashes();sh=digest(hashes)
    lock=canonical({'plan':plan,'source_hash':sh,'source_files':hashes})
    lockpath=BASE/'design_lock.json'
    if lockpath.exists():assert json.loads(lockpath.read_text())==lock,'Source/design changed; preserve results and use a new version'
    else:
        save(lockpath,lock)
        for name in hashes:
            target=BASE/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    cfg=Config(lr=pre['selected_lr']);used=pre['cpu_seconds']
    if (BASE/'corrections.json').exists():used+=json.loads((BASE/'corrections.json').read_text())['prior_spent_cpu_seconds']
    if args.stage=='profile':
        jobs=[('profile',arch,'changed',9301,3501,arm,asdict(cfg),sh) for arch in PLAN['architectures'] for arm in ('fixed','v4_derived','matching','monolith')]
        res,used=execute(jobs,'profile',used,30)
        worst=max(r['resources']['cpu_seconds'] for r in res)
        projection=used+4*worst*(PLAN['n_development']+PLAN['n_reporting'])
        save(BASE/'profile/projection.json',{'worst_profile_cpu_seconds':worst,'safety_multiplier':4,
                                           'projected_total_cpu_seconds':projection,'budget_cpu_seconds':7200,'passed':projection<7200})
        print(json.dumps({'profiled_runs':len(res),'projected_cpu_seconds':projection,'within_budget':projection<7200}));return
    projection=json.loads((BASE/'profile/projection.json').read_text());assert projection['passed']
    used=json.loads((BASE/'profile/manifest.json').read_text())['cumulative_study_cpu_seconds']
    upper=4*projection['worst_profile_cpu_seconds']
    if args.stage=='develop':
        jobs=[]
        for arch in PLAN['architectures']:
            for arm,options in [('selected_fixed',[replace(cfg,fixed_map=m) for m in MAPS]),
                                ('v4_derived',[replace(cfg,lam=v) for v in PLAN['lambda_candidates']]),
                                ('matching',[replace(cfg,switch_cost=v) for v in PLAN['switch_cost_candidates']])]:
                for option in options:
                    for condition in PLAN['conditions']:
                        for es in PLAN['development_environment_seeds']:
                            jobs.append(('development',arch,condition,es,3401,arm,asdict(option),sh))
        results,used=execute(jobs,'development',used,upper);selections={};table=[]
        for arch in PLAN['architectures']:
            selections[arch]={}
            for arm in ('selected_fixed','v4_derived','matching'):
                choices={}
                for r in results:
                    i=r['identity']
                    if (i['architecture'],i['arm'])==(arch,arm):choices.setdefault(json.dumps(i['config'],sort_keys=True),[]).append(r['metrics']['mse'])
                best=min(choices,key=lambda k:np.mean(choices[k]));selections[arch][arm]=json.loads(best)
                table.extend({'architecture':arch,'arm':arm,'config':json.loads(k),'mean_mse':float(np.mean(vals)),
                              'runs':len(vals),'selected':k==best} for k,vals in choices.items())
        save(BASE/'development/selections.json',{'source_hash':sh,'selection_table':table,'selected':selections})
        print(json.dumps(selections,indent=2));return
    selected=json.loads((BASE/'development/selections.json').read_text());assert selected['source_hash']==sh
    used=json.loads((BASE/'development/manifest.json').read_text())['cumulative_study_cpu_seconds']
    reporting_lock={'design_lock':lock,'selected_configs':selected['selected'],
                    'selection_file_sha256':hashlib.sha256((BASE/'development/selections.json').read_bytes()).hexdigest(),
                    'locked_before_reporting':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    rp=BASE/'reporting/protocol_lock.json'
    if rp.exists():
        old=json.loads(rp.read_text());assert old['design_lock']==lock and old['selected_configs']==selected['selected']
    else:save(rp,reporting_lock)
    jobs=[]
    for arch in PLAN['architectures']:
        for condition in PLAN['conditions']:
            for es in PLAN['report_environment_seeds']:
                for init in PLAN['report_initialization_seeds']:
                    for arm in ARMS:
                        config=selected['selected'][arch].get(arm,asdict(cfg))
                        jobs.append(('reporting',arch,condition,es,init,arm,config,sh))
    results,used=execute(jobs,'reporting',used,upper)
    print(json.dumps({'complete_runs':len(results),'total_study_cpu_seconds':used,'budget_seconds':7200},indent=2))

if __name__=='__main__':main()
