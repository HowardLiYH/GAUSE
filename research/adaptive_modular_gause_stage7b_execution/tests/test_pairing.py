import unittest
from ..analyze import average_initializations
from ..common import CFG
class Pairing(unittest.TestCase):
    def test_average_before_relative_effect(self):
        rows=[]
        for a,values in [('G',(1.,5.)),('H',(2.,8.))]:
            for seed,value in zip(CFG['initializations'],values):rows.append(dict(architecture=a,rule='sgd',environment=51001,initialization=seed,mse_primary=value))
        by={r['architecture']:r for r in average_initializations(rows)}
        self.assertEqual(by['G']['mse_primary'],3.);self.assertEqual(by['H']['mse_primary'],5.)
        self.assertEqual((3.-5.)/5.,-.4);self.assertNotEqual((-.5-.375)/2,-.4)
        with self.assertRaises(AssertionError):average_initializations(rows[:-1])
