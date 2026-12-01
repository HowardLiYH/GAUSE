import unittest
from unittest.mock import patch
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment
from research.adaptive_modular_gause.core.update_rules import direction,clip
from .. import model as m
from ..learner import Learner,assess
from ..observer import Observer
from ..state import State,CAP,GLOBAL

class Contracts(unittest.TestCase):
    def test_dynamic_loss_below_every_clamped_pair(self):
        theta=np.zeros(444)
        for j,value in enumerate([-1.,0.,0.,1.]):theta[j*98+84]=np.arctanh(.5);theta[j*98+91]=2*value
        theta[392:440].reshape(4,12)[:,0]=[-1,-1,1,1]
        z=np.zeros((2,12));z[:,0]=[-1,1];y=z[:,0]
        served=float(np.mean((m.routed(theta,z)-y)**2));best=float(np.mean((m.clamped_paths(theta,z)-y[:,None])**2,axis=0).min())
        self.assertEqual(served,0);self.assertGreater(best,0);self.assertLess(served-best,0)
    def test_actual_sparse_dispatch_and_work(self):
        theta=m.initialize(51008,'G');z,y=Environment(51001).packet(0)[:2];work={};calls=[];original=m.module
        def counted(theta,arch,j,z,cache=False):calls.append((j,len(z)));return original(theta,arch,j,z,cache)
        with patch.object(m,'module',counted):pred=m.routed(theta,z,work=work)
        self.assertEqual(sum(n for _,n in calls),32);self.assertEqual(work['dispatch_example_modules'],32)
        self.assertEqual(work['expert_forward_unit_examples'],224);self.assertEqual(work['gate_affine_multiplies'],768)
        self.assertEqual(work['logit_values'],64);self.assertEqual(work['selected_softmax_examples'],16)
        self.assertEqual(work['rank_comparators'],80);self.assertEqual(work['expert_forward_calls'],len(calls))
        work={};m.routed_gradient(theta,z,y,active=(0,),work=work);members=m.route(theta,z)[1]
        self.assertEqual(work['expert_backward_unit_examples'],7*int((members==0).sum()))
        self.assertEqual(work['gate_backward_examples'],16);self.assertEqual(work['gate_gradient_outer_products'],32)
    def test_router_historical_correction_outside_current_pair(self):
        theta=m.initialize(51008,'G');theta[392:]=0;theta[392:440].reshape(4,12)[:,0]=[2,1,-1,-2]
        z=np.zeros((1,12));z[0,0]=1;oldz=-z;active=(0,1)
        g=m.routed_gradient(theta,z,np.array([3.]),active=active);h=m.routed_gradient(theta,oldz,np.array([2.]),active=active)
        np.testing.assert_array_equal(g[416:440],0);np.testing.assert_array_equal(h[196:392],0)
        self.assertGreater(np.linalg.norm(h[416:440]),0)
        # An opposing eligible gradient makes projection necessary; historical gate
        # rows outside today's selected set remain permitted correction coordinates.
        bad=g-h;raw,info=direction(bad,h,'agem');self.assertTrue(info['projected'])
        self.assertGreater(np.linalg.norm(raw[416:440]-bad[416:440]),0)
        self.assertGreaterEqual(float(h@raw),-1e-10)
        projected,_,_=clip(raw,10);before=theta.copy();m.commit(theta,'G',active,projected)
        self.assertEqual(theta[196:392].tobytes(),before[196:392].tobytes())
        zero,info=direction(np.zeros(444),np.zeros(444),'agem');np.testing.assert_array_equal(zero,0)
    def test_hybrid_router_and_expert_composition(self):
        theta=m.initialize(51008,'G');after=theta.copy();after[:392]+=.01;after[392:]+=.02
        z,y=Environment(51001).packet(0)[:2];o=Observer([],[]);before=o.routed_full(theta,z);new=o.routed_full(after,z)
        expert=theta.copy();expert[:392]=after[:392];gate=theta.copy();gate[392:]=after[392:]
        np.testing.assert_allclose(o.weighted(new['outputs'],before['members'],before['p']),m.routed(expert,z),atol=1e-14)
        np.testing.assert_allclose(o.weighted(before['outputs'],new['members'],new['p']),m.routed(gate,z),atol=1e-14)
        for j in range(4):
            zeroed=theta.copy();zeroed[j*98+91:(j+1)*98]=0
            reduction=2*np.sum(np.where(before['members']==j,before['p'],0),axis=1)*before['outputs'][:,j]
            np.testing.assert_allclose(before['pred']-reduction,m.routed(zeroed,z,gate=m.route(theta,z)),atol=1e-14)
    def test_unknown_and_tie_continuation(self):
        env=Environment(51001);obj=Learner(51008,'G','sgd');z,y=env.unknown_probes(16)[0];raw=obj.e.raw.copy()
        with self.assertRaises(ValueError):obj.predict(z)
        np.testing.assert_array_equal(raw,obj.e.raw)
        p=m.routed(obj.theta,z);self.assertTrue(np.isfinite(p).all());np.testing.assert_array_equal(raw,obj.e.raw)
        obj.theta[392:]=0;restored=Learner.restore(obj.snapshot());packet=env.packet(0)
        a=obj.step(*packet);b=restored.step(*packet)
        self.assertEqual(a['prediction_routes'],b['prediction_routes']);np.testing.assert_array_equal(obj.e.raw,restored.e.raw);np.testing.assert_array_equal(obj.theta,restored.theta)
    def test_metadata_offsets_and_partial_fifo(self):
        self.assertEqual(CAP.fields['replay_recorded_route'][1],177);self.assertEqual(CAP.fields['replay_recorded_probability_first2'][1],184)
        self.assertEqual(GLOBAL.fields['replay_recorded_probability_remaining'][1],386);self.assertEqual(GLOBAL.fields['reserved'][1],486)
        e=State('G','agem',51008);env=Environment(51001)
        for t,n in enumerate([3,2,4,1]):
            z,y=env.packet(t)[:2];routes=np.arange(n)%6;probs=np.linspace(.1,.9,n)
            e.insert(0,0,z[:n],y[:n],t);e.record_predictions(0,routes,probs,t);e.g['t']=t+1;e.validate()
            for slot,row in enumerate(e.replay[0,:int(e.cap[0]['count'][0])]):
                tt,j=divmod(int(row['id']),64);nn=[3,2,4,1][tt]
                self.assertEqual(e.recorded_probability(0,slot),float(np.float32(np.linspace(.1,.9,nn)[j])))
                self.assertEqual(int(e.cap[0]['replay_recorded_route'][slot]),j%6)
    def test_targets_cannot_change_current_masks_or_predictions(self):
        env=Environment(51001);z,y,qz,qy=env.packet(0);a=Learner(51008,'G','agem');b=Learner(51008,'G','agem')
        da=a.predict(z);db=b.predict(z);np.testing.assert_array_equal(da.prediction,db.prediction)
        ra=a.learn(z,y,qz,qy,da);rb=b.learn(z,y[::-1],qz,qy[::-1],db)
        self.assertEqual(ra['prediction_routes'],rb['prediction_routes']);self.assertEqual(ra['active_modules'],rb['active_modules'])
        # Assessment output is discarded; calling it cannot change a subsequent
        # update's serving/learning parameters, even though consumption is tracked.
        c=Learner.restore(a.snapshot());assess(c);packet=env.packet(1)
        a.step(*packet);c.step(*packet);np.testing.assert_array_equal(a.theta,c.theta)
