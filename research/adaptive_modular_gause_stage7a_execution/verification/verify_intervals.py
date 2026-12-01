"""Read-only publication audit added after reporting; approved criteria unchanged.

This supplement does not alter the prospectively locked analysis or experimental
source. It independently checks interval displays and decision flags from the
released environment-pair effects. No neural computation or new test is added.
"""
import json
from pathlib import Path
import numpy as np
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'analysis/statistics.json').read_text())
for test in data['tests']:
    values=np.array([r[test['endpoint']+'_relative'] for r in data['pairs'] if r['comparison']==test['comparison']])
    assert len(values)==12
    constant=np.all(values==values[0]);center=float(values[0]) if constant else float(np.average(values))
    se=0. if constant else float(stats.sem(values))
    np.testing.assert_allclose(se,test['se'],atol=1e-14)
    if test['kind']=='reduction':
        if se:
            low,high=stats.t.interval(.95,11,loc=center,scale=se)
            slo,shi=stats.t.interval(1-.05/18,11,loc=center,scale=se)
        else:low=high=slo=shi=center
        np.testing.assert_allclose([test['lower'],test['upper'],test['simultaneous_lower'],test['simultaneous_upper']],[low,high,slo,shi],atol=1e-13)
        passed=center<=-.1 and high<0 and test['holm_p']<.05 and np.count_nonzero(values<0)>=8
        assert test['benefit_pass']==bool(passed)
    else:
        upper=center+stats.t.isf(.05,11)*se;sim=center+stats.t.isf(.05/18,11)*se
        np.testing.assert_allclose([test['upper_one_sided'],test['simultaneous_upper_one_sided']],[upper,sim],atol=1e-13)
        assert test['noninferiority_pass']==bool(upper<.05 and test['holm_p']<.05)
for contrast in data['comparisons']:
    tests=[t for t in data['tests'] if t['comparison']==contrast['comparison']]
    guards=[g for g in data['guards'] if g['comparison']==contrast['comparison']]
    assert len(guards)==240
    safe=all(g['passed'] for g in guards)
    pred=next(t for t in tests if t['kind']=='reduction' and t['endpoint']=='mse_primary')
    assert contrast['prediction_led_success']==(pred['benefit_pass'] and safe)
    if contrast['candidate']=='D' and contrast['reference']=='E':
        retained=[t for t in tests if t['endpoint'].startswith('A1_')]
        ni=next(t for t in tests if t['kind']=='noninferiority')
        assert contrast['retention_led_success']==(all(t['benefit_pass'] for t in retained) and ni['noninferiority_pass'] and safe)
result=dict(status='passed',intervals_and_test_flags=18,contrast_decisions=12,primary_definition_changes=0,
            prospective_analysis_modified=False,neural_computations=0)
(ROOT/'verification/intervals_and_decisions.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
