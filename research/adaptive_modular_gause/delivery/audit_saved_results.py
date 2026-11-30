"""Post-report arithmetic audit using saved summaries, not new model fits.

This file is outside the prereport scientific source set. It independently
checks the locked analysis outputs and cannot change the experiment criteria.
"""
import csv
import json
import math
from pathlib import Path
import statistics
import time
from research.adaptive_modular_gause.experiments.stage2_protection import BASE, PLAN, save, add_attempt, finish_attempt, charged


def main():
    assert charged()+60<7200
    index=add_attempt(dict(phase='saved_results_arithmetic_audit',reserved_cpu_seconds=60,status='dispatched'))
    start=time.process_time()
    try:
        runs=[json.loads(x) for x in (BASE/'reporting/runs.jsonl').read_text().splitlines()]
        by_key={}
        for r in runs:
            i=r['identity'];key=(i['condition'],i['environment']['seed'],i['system'],i['rule'])
            by_key.setdefault(key,[]).append(r['metrics'])
        average={key:{m:statistics.mean([r[m] for r in items]) for m in ['mse_primary']+PLAN['protected_metrics']}
                 for key,items in by_key.items()}
        output=BASE/'analysis'
        comparisons=list(csv.DictReader((output/'comparisons.csv').open()))
        effects=list(csv.DictReader((output/'paired_effects.csv').open()))
        guard_rows=list(csv.DictReader((output/'retention_guards.csv').open()))
        envs=sorted({r['identity']['environment']['seed'] for r in runs})
        verified=0
        for row in comparisons:
            values=[];guard=True
            for env in envs:
                candidate=average[row['condition'],env,row['candidate_system'],row['candidate_rule']]
                reference=average[row['condition'],env,row['reference_system'],row['reference_rule']]
                value=candidate['mse_primary']/reference['mse_primary']-1
                values.append(value)
                saved=next(r for r in effects if r['condition']==row['condition'] and
                     r['comparison']==row['comparison'] and int(r['environment'])==env)
                assert math.isclose(value,float(saved['relative_effect']),abs_tol=1e-12)
                for metric in PLAN['protected_metrics']:
                    ok=candidate[metric]-reference[metric]<=max(.01,.1*reference[metric])+1e-12
                    record=next(r for r in guard_rows if r['condition']==row['condition'] and
                           r['comparison']==row['comparison'] and int(r['environment'])==env and r['metric']==metric)
                    assert ok==(record['passed']=='True');guard &= ok
            mean=statistics.mean(values);half=2.570581835636314*statistics.stdev(values)/math.sqrt(6)
            assert math.isclose(mean,float(row['mean']),abs_tol=1e-12)
            assert math.isclose(mean-half,float(row['ci_low']),abs_tol=1e-10)
            assert math.isclose(mean+half,float(row['ci_high']),abs_tol=1e-10)
            assert guard==(row['retention_guard_passed']=='True')
            assert sum(v<0 for v in values)==int(row['benefiting_environments'])
            verified+=1
        ordered=sorted(comparisons,key=lambda r:float(r['p']))
        maximum=0.
        for j,row in enumerate(ordered):
            maximum=max(maximum,min(1.,(54-j)*float(row['p'])))
            assert math.isclose(maximum,float(row['p_holm']),abs_tol=1e-12)
        interactions=list(csv.DictReader((output/'interactions.csv').open()))
        for row in interactions:
            values=[]
            for env in envs:
                def value(system,rule):return average[row['condition'],env,system,rule]['mse_primary']
                values.append(value(row['system'],row['rule'])-value(row['system'],'sgd')-
                              value('matching',row['rule'])+value('matching','sgd'))
            assert math.isclose(statistics.mean(values),float(row['mean']),abs_tol=1e-12)
        result=dict(passed=True,verified_primary_contrasts=verified,verified_individual_effects=len(effects),
                    verified_retention_guards=len(guard_rows),verified_interactions=len(interactions),
                    no_new_training=True,criteria_unchanged=True,all_strong_benefits_absent=all(r['strong_prediction_benefit']=='False' for r in comparisons))
        save(BASE/'verification/arithmetic_audit.json',result)
        print(json.dumps(result,indent=2))
    except BaseException:
        finish_attempt(index,status='failed_measured',measured_cpu_seconds=time.process_time()-start)
        raise
    finish_attempt(index,status='complete',measured_cpu_seconds=time.process_time()-start)


if __name__=='__main__':main()
