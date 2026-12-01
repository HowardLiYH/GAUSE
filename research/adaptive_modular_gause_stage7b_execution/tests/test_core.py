import unittest
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment
from research.adaptive_modular_gause.core.update_rules import direction,clip
from .. import model as m
from ..learner import Learner,assess
from ..state import State
from ..common import ARCHS,RULES

class Core(unittest.TestCase):
    def setUp(self):self.z,self.y,self.qz,self.qy=Environment(51001).packet(0)
    def test_capacity_initialization(self):
        for a in ARCHS:
            theta=m.initialize(51008,a)
            self.assertEqual(theta.size,m.PARAMETERS[a]);self.assertLessEqual(theta.size,448)
            for rule in RULES:
                obj=Learner(51008,a,rule);self.assertEqual(obj.e.raw.nbytes,14336);obj.e.validate()
        np.testing.assert_array_equal(m.initialize(51008,'H'),m.initialize(51008,'G')[:392])
        base=m.initialize(51008,'C');h=m.initialize(51008,'H')
        for j in range(4):
            w,b,v=m.legacy.unpack(base[j*112:(j+1)*112]);ww,bb,vv=m.legacy.unpack(h[j*98:(j+1)*98])
            np.testing.assert_array_equal(w[:7],ww);np.testing.assert_array_equal(b[:7],bb)
            np.testing.assert_array_equal(v[:7]*np.sqrt(8/7),vv)
    def test_ties_and_sorting(self):
        scores=np.random.default_rng(33).integers(-2,3,(100,4)).astype(float)
        expected=np.sort(np.argsort(-scores,axis=1,kind='stable')[:,:2],axis=1)
        work={};np.testing.assert_array_equal(m.select_pair(scores,work),expected)
        self.assertEqual(work['rank_comparators'],500)
        np.testing.assert_array_equal(m.select_pair(np.zeros((1,4))),[[0,1]])
    def test_all_complete_gradients(self):
        theta=m.initialize(51008,'G');z=self.z[:4];y=self.y[:4]
        gradient=m.routed_gradient(theta,z,y);numerical=np.zeros(444);step=1e-6
        for j in range(444):
            plus=theta.copy();minus=theta.copy();plus[j]+=step;minus[j]-=step
            # This also checks gate probabilities are differentiated, not detached.
            numerical[j]=(np.mean((m.routed(plus,z)-y)**2)-np.mean((m.routed(minus,z)-y)**2))/(2*step)
        np.testing.assert_allclose(gradient,numerical,atol=3e-8,rtol=3e-6)
        self.assertGreater(np.linalg.norm(gradient[392:]),1e-4)
        np.testing.assert_allclose(gradient[392:440].reshape(4,12).sum(axis=0),0,atol=1e-13)
        self.assertAlmostEqual(gradient[440:].sum(),0,places=13)
    def test_cached_causal_probabilities_have_gate_derivative(self):
        theta=m.initialize(51008,'G');gate=m.route(theta,self.z)
        np.testing.assert_array_equal(m.routed_gradient(theta,self.z,self.y),m.routed_gradient(theta,self.z,self.y,gate=gate))
    def test_batch_normalization_and_restriction(self):
        theta=m.initialize(51008,'G');g=m.routed_gradient(theta,self.z,self.y,active=(0,2))
        rows=[m.routed_gradient(theta,self.z[j:j+1],self.y[j:j+1],active=(0,2)) for j in range(16)]
        np.testing.assert_allclose(g,np.mean(rows,axis=0),atol=1e-12,rtol=1e-12)
        np.testing.assert_array_equal(g[98:196],0);np.testing.assert_array_equal(g[294:392],0)
        before=theta.copy();m.commit(theta,'G',(0,2),g)
        self.assertEqual(before[98:196].tobytes(),theta[98:196].tobytes());self.assertEqual(before[294:392].tobytes(),theta[294:392].tobytes())
    def test_uniform_gate_and_equal_outputs(self):
        theta=m.initialize(51008,'G');theta[392:]=0
        for r,(i,j) in enumerate(m.ROUTES['G']):
            np.testing.assert_allclose(m.path(theta,'G',self.z,r),m.module(theta,'G',i,self.z)+m.module(theta,'G',j,self.z),atol=0,rtol=0)
        for j in range(1,4):theta[j*98:(j+1)*98]=theta[:98]
        np.testing.assert_allclose(m.routed_gradient(theta,self.z,self.y)[392:],0,atol=1e-14)
    def test_discontinuous_membership(self):
        theta=np.zeros(444)
        for j,output in enumerate([0,0,1,2]):theta[j*98+84]=np.arctanh(.5);theta[j*98+91]=2*output
        epsilon=1e-8;theta[440:]=[epsilon,0,-epsilon,-2*epsilon];z=np.zeros((1,12));y=np.zeros(1)
        np.testing.assert_array_equal(m.routed_gradient(theta,z,y),0)
        self.assertEqual(float(m.routed(theta,z)[0]),0)
        theta[442]+=2*epsilon
        self.assertEqual(float(m.routed(theta,z)[0]),1)
    def test_causality_quality_and_metadata(self):
        a=Learner(51008,'G','sgd');b=Learner(51008,'G','sgd')
        da=a.predict(self.z);db=b.predict(self.z)
        np.testing.assert_array_equal(da.prediction,db.prediction)
        ra=a.learn(self.z,self.y,self.qz,self.qy,da);rb=b.learn(self.z,self.y,self.qz,self.qy[::-1],db)
        np.testing.assert_array_equal(a.theta,b.theta);self.assertEqual(ra['active_modules'],rb['active_modules'])
        self.assertEqual(int(a.e.cap[0]['dependency_mask'])&16,16)
        for slot,row in enumerate(a.e.replay[0]):
            index=int(row['id'])%64
            self.assertEqual(int(a.e.cap[0]['replay_recorded_route'][slot]),int(da.route[index]))
            self.assertEqual(a.e.recorded_probability(0,slot),float(np.float32(da.gate[2][index,0])))
        frozen=a.theta.copy();assess(a);np.testing.assert_array_equal(a.theta,frozen)
    def test_current_function_replay_and_router_projection(self):
        obj=Learner(51008,'G','agem');env=Environment(51001)
        for t in [0,1,100]:
            z,y,qz,qy=env.packet(t);obj.step(z,y,qz,qy)
        rows,kk=obj.sample(None,1,3);self.assertTrue(len(rows)>0);self.assertTrue(np.all(kk==0))
        active=(0,1);g=obj.memory_gradient(rows,kk,active,count=False)
        expected=m.routed_gradient(obj.theta,rows['z'],rows['y'],active=active)
        np.testing.assert_array_equal(g,expected);self.assertGreater(np.linalg.norm(g[392:]),0)
        direction_,info=direction(-g,g,'agem');self.assertTrue(info['projected']);self.assertGreaterEqual(float(g@direction_),-1e-12)
        clipped,_,_=clip(direction_,10);self.assertGreaterEqual(float(g@clipped),-1e-12)
        np.testing.assert_array_equal(g[196:392],0)
    def test_h_width8_fixture_and_width7_gradient(self):
        widths,slices=m.WIDTHS['H'],m.SLICES['H']
        try:
            m.WIDTHS['H']=m.WIDTHS['C'];m.SLICES['H']=m.SLICES['C'];theta=m.initialize(51008,'C')
            for r in range(6):
                np.testing.assert_array_equal(m.path(theta,'H',self.z,r),m.path(theta,'C',self.z,r))
                np.testing.assert_array_equal(m.gradient(theta,'H',self.z,self.y,r),m.gradient(theta,'C',self.z,self.y,r))
        finally:m.WIDTHS['H']=widths;m.SLICES['H']=slices
        theta=m.initialize(51008,'H');g=m.gradient(theta,'H',self.z,self.y,0);step=1e-6
        for j in (0,84,91,97,98,182,189,195):
            a=theta.copy();b=theta.copy();a[j]+=step;b[j]-=step
            numeric=(np.mean((m.path(a,'H',self.z,0)-self.y)**2)-np.mean((m.path(b,'H',self.z,0)-self.y)**2))/(2*step)
            self.assertAlmostEqual(g[j],numeric,places=7)
if __name__=='__main__':unittest.main()
