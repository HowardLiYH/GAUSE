"""Exploratory magnitude disclosure and independent descriptive-mean audit only.

Added after the locked primary analysis. Uses existing CSV quantities; no new
examples, gradients, parameter updates or inferential success tests.
"""
import json
from collections import defaultdict
from statistics import mean
from research.adaptive_modular_gause_stage6a.analyze import readcsv
from .common import ROOT,save


def main():
    runs=[];rates=defaultdict(lambda:defaultdict(list))
    for path in sorted((ROOT/'results/reporting').iterdir()):
        identity=json.loads((path/'summary.json').read_text())['identity']
        rows=[r for r in readcsv(path/'protection_capabilities.csv.gz') if r['capability']==4 and r['phase']=='A1_dormant']
        sampled=[r for r in rows if r['sampled']];compatible=[r for r in sampled if not r['sampled_conflict_after']]
        entry=dict(**identity)
        for name,values in {
            'mean_sampled_finite_change':[r['sampled_finite_change'] for r in sampled],
            'mean_positive_sampled_finite_change':[max(0.,r['sampled_finite_change']) for r in sampled],
            'compatible_mean_sampled_finite_change':[r['sampled_finite_change'] for r in compatible],
            'compatible_mean_positive_sampled_finite_change':[max(0.,r['sampled_finite_change']) for r in compatible],
        }.items():entry[name]=mean(values) if values else None
        runs.append(entry)
        for name,values in {
            'individual_conflict_after':[r['sampled_conflict_after'] for r in sampled],
            'probe_conflict_sampled':[r['probe_conflict'] for r in sampled],
            'sample_compatible_sample_damage':[r['sampled_finite_damage'] for r in compatible],
            'sample_compatible_probe_damage':[r['probe_finite_damage'] for r in compatible],
        }.items():
            if values:rates[identity['policy'],identity['rule'],name][identity['environment']].append(mean(values))
    grouped=defaultdict(lambda:defaultdict(list))
    for row in runs:
        for key,value in row.items():
            if key.startswith(('mean_','compatible_')) and value is not None:grouped[row['policy'],row['rule'],key][row['environment']].append(value)
    results=[]
    for key,envs in sorted(grouped.items()):
        values={str(e):mean(v) for e,v in envs.items()}
        results.append(dict(policy=key[0],rule=key[1],quantity=key[2],mean=mean(values.values()),environment_values=values,n=len(values)))
    original=json.loads((ROOT/'analysis/protection_means.json').read_text());checks=0
    for (p,r,k),envs in rates.items():
        expected=next(x for x in original if x['policy']==p and x['rule']==r and x['phase']=='A1_dormant' and x['capability']==4)[k]
        assert abs(mean(mean(v) for v in envs.values())-expected)<1e-12;checks+=1
    save(ROOT/'analysis/exploratory_finite_magnitudes.json',dict(status='Post-primary-analysis descriptive magnitude disclosure; no new tests or training',rows=results))
    save(ROOT/'verification/diagnostic_summary_checks.json',dict(passed=True,independently_recomputed_focal_estimates=checks,new_training_updates=0,new_gradients=0))
    print(json.dumps(dict(passed=True,independent_estimates=checks,magnitudes=results)),flush=True)


if __name__=='__main__':main()
