import unittest
import numpy as np
from research.adaptive_modular_gause_stage7b_execution.statistics import estimate,evaluate,adjust,CAL_GUARDS
class StatisticsTests(unittest.TestCase):
    def test_exact_family_and_guards(self):
        rows=[]
        for e in range(12):
            for a in 'ABCDEFHG':
                for rule in ('sgd','agem'):
                    row=dict(environment=e,architecture=a,rule=rule,mse_primary=1.)
                    row.update({k:1. for k in CAL_GUARDS});rows.append(row)
        out=evaluate(rows);self.assertEqual(len(out['tests']),8);self.assertEqual(len(out['guards']),1920)
        self.assertTrue(all(x['passed'] for x in out['guards']));self.assertFalse(any(x['prediction_led_success'] for x in out['comparisons']))
        with self.assertRaises(AssertionError):evaluate(rows[:-1])
        rows[0]['mse_primary']=np.nan
        # A is descriptive; a primary-reference zero must fail, never be floored.
        next(r for r in rows if r['architecture']=='E')['mse_primary']=0.
        with self.assertRaises(AssertionError):evaluate(rows)
    def test_constant_and_holm(self):
        self.assertEqual(estimate([0.]*12)['p'],1.)
        self.assertEqual(estimate([-.2]*12)['p'],0.)
        self.assertEqual(estimate([.05]*12,True)['p'],1.)
        self.assertEqual(estimate([.04]*12,True)['p'],0.)
        rows=[dict(p=x) for x in [.03,.001,.04]];adjust(rows)
        np.testing.assert_allclose([r['holm_p'] for r in rows],[.06,.003,.06])
