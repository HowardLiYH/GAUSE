import unittest,tracemalloc
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment
from research.adaptive_modular_gause_stage7a_execution import model as m
from research.adaptive_modular_gause_stage7a_execution.statistics import metrics
from research.adaptive_modular_gause_stage7a_execution.observer import Observer
class DiagnosticTests(unittest.TestCase):
    def test_frozen_and_removal_compositions(self):
        env=Environment(51001);z,y=env.packet(0)[:2]
        for a in ('C','D'):
            before=m.initialize(51008,a);after=before.copy();active=m.ROUTES[a][1]
            for j in active:after[m.SLICES[a][j]]+=.01
            observer=Observer([],[]);bo=observer.outputs(before,a,z);ao=observer.outputs(after,a,z)
            paths=observer.compose(bo,a)
            for r,members in enumerate(m.ROUTES[a]):
                for j in active:
                    hybrid=before.copy();hybrid[m.SLICES[a][j]]=after[m.SLICES[a][j]]
                    derived=paths[:,r].copy()
                    if j in members:derived+=ao[:,j]-bo[:,j]
                    np.testing.assert_allclose(derived,m.path(hybrid,a,z,r),atol=1e-14,rtol=1e-14)
                for j in members:
                    zeroed=before.copy();W,b,v=m.legacy.unpack(zeroed[m.SLICES[a][j]]);v[:]=0
                    np.testing.assert_allclose(paths[:,r]-bo[:,j],m.path(zeroed,a,z,r),atol=1e-14,rtol=1e-14)
    def test_endpoint_fixture(self):
        curves=[]
        for v in range(12):
            for u in (0,1,5,20,50,100):
                values=[v*1000+u*10+s for s in range(5)]
                curves.append(dict(visit=v,updates=u,served=values,best=[x-.5 for x in values]))
        trace=[dict(served_loss=1.,training_losses=[.75,1.]) for _ in range(1200)]
        out=metrics(trace,curves)
        expected=dict(A0_after_B=2000,A0_after_A1=5000,BCD_after_A1=5002,A0_before_return1=6000,
                      A0_before_return2=10000,A1_before_return=9004,BCD_before_returns=7751.75,final_A0=12000,final_A1=12004,final_BCD=12002)
        for name,value in expected.items():
            self.assertEqual(out[name],value);self.assertEqual(out[name+'_best'],value-.5)
        self.assertEqual(out['minibatch_serving_gap'],.25)
    def test_numpy_payload_is_traced(self):
        tracemalloc.start();a=np.empty(4000,dtype='f8');snapshot=tracemalloc.take_snapshot()
        domain=np.lib.tracemalloc_domain
        n=sum(t.size for t in snapshot.traces if t.domain==domain)
        _,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        self.assertGreaterEqual(n,a.nbytes);self.assertGreaterEqual(peak,a.nbytes)
