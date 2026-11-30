"""Post-report arithmetic audit and descriptive aggregation; no model fitting."""
import os
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable]='1'
import csv
import math
import time
from collections import defaultdict
import numpy as np
from scipy.stats import t
from ..study import BASE, HERE, PLAN, read, save, charged, add_attempt, finish_attempt
from ..analyze import write_csv


def rows(path):
    with path.open() as f:return list(csv.DictReader(f))


def buckets(values,keys):
    result=defaultdict(list)
    for r in values:result[tuple(r[k] for k in keys)].append(r)
    return result


def main():
    started=time.process_time()
    assert charged()+120<7200
    index=add_attempt(dict(phase='delivery_saved_result_audit',reserved_cpu_seconds=120.,status='dispatched'))
    try:
        out=BASE/'analysis';summary=read(out/'summary.json')
        original_tables=list((BASE/'analysis_attempt_001_partial').glob('*.csv'))
        for old in original_tables:
            assert old.read_bytes()==(out/old.name).read_bytes(), ('Plot fix changed a table',old.name)
        effects=rows(out/'paired_effects.csv');guards=rows(out/'retention_guards.csv')
        assert len(effects)==192 and len(guards)==1152
        p=[]
        for c in summary['comparisons']:
            selected=[r for r in effects if (r['condition'],r['rule'],r['contrast'])==(c['condition'],c['rule'],c['contrast'])]
            assert len(selected)==12 and len({r['environment'] for r in selected})==12
            v=np.array([(float(r['candidate_mse'])-float(r['reference_mse']))/float(r['reference_mse']) for r in selected])
            mu=float(np.mean(v));se=math.sqrt(float(np.sum((v-mu)**2))/11/12)
            bound=float(t.ppf(.975,11))*se
            np.testing.assert_allclose([mu,mu-bound,mu+bound],[c['mean'],c['ci_low'],c['ci_high']],rtol=1e-12,atol=1e-14)
            prob=float(2*t.sf(abs(mu/se),11)) if se else (1. if mu==0 else 0.)
            p.append(prob)
            g=[r for r in guards if (r['condition'],r['rule'],r['comparison'])==(c['condition'],c['rule'],c['comparison'])]
            assert len(g)==72
            assert c['retention_guard_passed']==all(float(r['difference'])<=float(r['allowed_degradation'])+1e-12 for r in g)
        order=np.argsort(p);adjusted=np.zeros(16)
        adjusted[order]=np.minimum(1,np.maximum.accumulate(np.array(p)[order]*np.arange(16,0,-1)))
        np.testing.assert_allclose(adjusted,[c['p_holm'] for c in summary['comparisons']],rtol=1e-12,atol=1e-14)
        env=rows(out/'environment_summaries.csv')
        lookup={(r['condition'],r['environment'],r['system'],r['rule']):float(r['mse_primary']) for r in env}
        envs=sorted({r['environment'] for r in env})
        for r in summary['interactions']:
            c,f=r['condition'],r['family']
            v=[lookup[c,k,f+'_persistent','agem']-lookup[c,k,f+'_continuous','agem']-
               lookup[c,k,f+'_persistent','sgd']+lookup[c,k,f+'_continuous','sgd'] for k in envs]
            np.testing.assert_allclose(v,__import__('json').loads(r['effects']),rtol=1e-12,atol=1e-14)
        # Report prospective diagnostic questions; these group means introduce no tests.
        windows=[r for r in rows(out/'commitment_windows.csv') if int(r['start'])>=100]
        keys=['condition','system','rule','environment','initialization','phase','started_with_switch']
        assoc=[]
        for key,rr in buckets(windows,keys).items():
            assoc.append(dict(zip(keys,key),windows=len(rr),
                mean_recipient_probe_improvement=float(np.mean([float(r['recipient_probe_improvement']) for r in rr])),
                mean_capability_improvement=float(np.mean([float(r['capability_improvement']) for r in rr])),
                mean_served_improvement=float(np.mean([float(r['served_improvement']) for r in rr])),
                mean_online_mse=float(np.mean([float(r['mean_online_mse']) for r in rr]))))
        write_csv(out/'switch_start_associations.csv',assoc)
        offline=BASE/'offline_stage2'
        own=rows(offline/'capability_ownership.csv');byenv=[]
        for key,rr in buckets(own,['condition','environment','system','rule']).items():
            close=[r for r in rr if r['apparently_redundant']=='True']
            byenv.append(dict(zip(['condition','environment','system','rule'],key),observations=len(rr),redundant_observations=len(close),
                owner_best_fraction=float(np.mean([r['owner_is_best']=='True' for r in rr])),
                mean_owner_excess=float(np.mean([float(r['owner_excess']) for r in rr])),
                **{f'both_competent_given_close_{f}':float(np.mean([r[f'both_competent_{f}']=='True' for r in close])) if close else None for f in [.25,.5,.75]}))
        write_csv(offline/'ownership_by_environment.csv',byenv)
        phase=rows(offline/'phase_interference.csv');means={}
        keys=['condition','environment','system','phase','rule']
        for key,rr in buckets(phase,keys).items():
            assert len(rr)==2
            means[key]={m:float(np.mean([float(r[m]) for r in rr])) for m in ['served_damage','capability_damage','capability_transfer','inactive_task_observations']}
        paired=[]
        for key,a in means.items():
            if key[-1]!='agem':continue
            b=means[key[:-1]+('sgd',)]
            paired.append(dict(zip(keys,key),**{m:a[m]-b[m] for m in ['served_damage','capability_damage','capability_transfer']},
                observed_inactive_tasks_per_initialization=a['inactive_task_observations']))
        write_csv(offline/'agem_phase_environment_effects.csv',paired)
        result=dict(passed=True,primary_comparisons_recomputed=16,interactions_recomputed=4,retention_guards_checked=1152,
            plot_fix_numerical_tables_byte_identical=len(original_tables),
            diagnostic_association_groups=len(assoc),ownership_environment_groups=len(byenv),agem_phase_environment_pairs=len(paired),
            new_training=False,additional_hypothesis_tests=False,
            interpretation='Switching groups and probe rows are descriptive dependent observations, not independent randomized switch treatments.')
        save(BASE/'verification/delivery_audit.json',result)
        finish_attempt(index,status='complete',measured_cpu_seconds=time.process_time()-started)
        print(result)
    except Exception as error:
        finish_attempt(index,status='failed_measured',measured_cpu_seconds=time.process_time()-started,error=repr(error))
        raise


if __name__=='__main__':main()
