import inspect,unittest
import numpy as np
from scipy.optimize import minimize
from research.neural_pilot import core as old
from research.adaptive_modular_gause_stage5a.environment import Environment,context
from research.adaptive_modular_gause.core.update_rules import direction,clip
from research.adaptive_modular_gause_stage5c.allocator import MAPS,assignment
from research.adaptive_modular_gause_stage7a_execution import model as m
from research.adaptive_modular_gause_stage7a_execution.learner import Learner,assess
from research.adaptive_modular_gause_stage7a_execution.state import CAP,GLOBAL,OBS,COUNTERS
from research.adaptive_modular_gause_stage7a_execution.common import ARCHS,LAYOUT

class CoreTests(unittest.TestCase):
    def setUp(self):
        self.env=Environment(51001);self.packet=self.env.packet(0)
    def test_counts_layout_and_initialization(self):
        for a in ARCHS:
            o=Learner(51008,a,'sgd');self.assertEqual(o.theta.nbytes,3584);self.assertEqual(o.e.raw.nbytes,14336)
            self.assertEqual(CAP.itemsize,192);self.assertEqual(GLOBAL.itemsize,496);self.assertEqual(OBS.itemsize,112)
            for x in (o.e.replay,o.e.discovery,o.e.audit,o.e.cap,o.e.g):self.assertTrue(np.shares_memory(x,o.e.raw))
            for key,d in [('capability_fields',CAP),('global_fields',GLOBAL)]:
                for f in LAYOUT[key]:self.assertEqual(d.fields[f['name']][1],f['offset'])
            o.e.validate()
            for r in m.ROUTES[a]:self.assertEqual(sum(14*m.WIDTHS[a][j] for j in r),448 if a=='A' else 224)
        z=self.packet[0]
        whole=np.concatenate([old.initialize(51008,'homogeneous',identity=i) for i in (0,1)])
        for a in ('B','E','F'):np.testing.assert_array_equal(m.initialize(51008,a),whole)
        c=m.initialize(51008,'C');d=m.initialize(51008,'D')
        np.testing.assert_array_equal(c,d)
        np.testing.assert_allclose(m.path(c,'C',z,0),old.forward(whole[:224],z,m.MASKS[16]),atol=1e-15,rtol=1e-14)
        np.testing.assert_allclose(m.path(c,'C',z,5),old.forward(whole[224:],z,m.MASKS[16]),atol=1e-15,rtol=1e-14)
        np.testing.assert_allclose(m.path(d,'D',z,0),m.path(c,'C',z,0),atol=0,rtol=0)
    def test_composition_and_all_parameter_finite_differences(self):
        z,y,_,_=self.packet;z=z[:3];y=y[:3]
        for a in ARCHS:
            theta=m.initialize(51008,a)
            for r,active in enumerate(m.ROUTES[a]):
                direct=sum((m.module(theta,a,j,z) for j in active))*m.gain(a)
                np.testing.assert_array_equal(direct,m.path(theta,a,z,r))
                analytic=m.expand(m.gradient(theta,a,z,y,r),a,active);numerical=np.zeros(448)
                for j in range(448):
                    plus=theta.copy();minus=theta.copy();plus[j]+=1e-6;minus[j]-=1e-6
                    numerical[j]=(np.mean((m.path(plus,a,z,r)-y)**2)-np.mean((m.path(minus,a,z,r)-y)**2))/(2e-6)
                np.testing.assert_allclose(analytic,numerical,atol=1e-6,rtol=1e-4)
    def test_complete_historical_gradient_restriction(self):
        z,y,_,_=self.packet;o=Learner(51008,'D','agem')
        g=m.gradient(o.theta,'D',z,y,0,active=(0,2))
        self.assertTrue(np.any(g[:112]));np.testing.assert_array_equal(g[112:],0)
        oldg=m.gradient(o.theta,'D',z,y,0)
        np.testing.assert_array_equal(g[:112],oldg[:112])
        theta=o.theta.copy();theta[m.SLICES['D'][1]]+=.1
        self.assertFalse(np.array_equal(m.gradient(theta,'D',z,y,0,active=(0,2))[:112],g[:112]))
        np.testing.assert_array_equal(m.gradient(theta,'C',z,y,5,active=(0,1)),0)
    def test_causal_decisions_and_inactive_blocks(self):
        for a in ARCHS:
            o=Learner(51008,a,'agem');o.e.g['t']=100
            z,y,qz,qy=self.packet;snap=o.snapshot()
            first=o.predict(z);rec=o.learn(z,y,qz,qy,first)
            changed=Learner.restore(snap);p=changed.predict(z);rr=changed.learn(z,-y,qz,qy,p)
            self.assertEqual(first.route,p.route);self.assertEqual(rec['winner'],rr['winner'])
            scoring=Learner.restore(snap);p2=scoring.predict(z);self.assertEqual(first.route,p2.route)
            scoring.learn(z,y,qz,-qy,p2)
            assessment=Learner.restore(snap);p3=assessment.predict(z);qnew=qy.copy();qnew[8:]+=100
            ra=assessment.learn(z,y,qz,qnew,p3)
            self.assertEqual(rec['winner'],ra['winner']);np.testing.assert_array_equal(o.theta,assessment.theta)
            for j in set(range(len(m.WIDTHS[a])))-set(rec['active_modules']):
                np.testing.assert_array_equal(o.theta[m.SLICES[a][j]],snap['theta'][m.SLICES[a][j]])
        source=inspect.getsource(Learner)
        for forbidden in ('Environment(','.probes(','.components(','.means(','SCHEDULE'):self.assertNotIn(forbidden,source)
    def test_ties_and_version_local_selection(self):
        for a in ('C','D','F'):
            o=Learner(51008,a,'sgd');o.e.g['t']=100
            self.assertEqual(o.select(0),0);o.e.g['last_learning_route'][0]=1
            self.assertEqual(o.select(0),1);self.assertEqual(o.select(4),0)
            o.e.cap[0]['ema'][0]=0.;self.assertEqual(o.select(0),0)
        for policy in ('balanced','nonempty'):
            for owner in MAPS[policy]:
                got,_=assignment(np.ones((2,4)),np.array(owner),np.arange(2),.1,policy)
                np.testing.assert_array_equal(got,owner)
        o=Learner(51008,'C','sgd');self.assertEqual(o.server(0),o.server(0))
    def test_history_majority_recency_and_no_oracle_boundary(self):
        o=Learner(51008,'C','sgd');o.observe(0);o.e.g['history'][:4]=[0,1,1,0];o.e.g['history_count']=4;o.e.g['t']=4
        o.observe(0);self.assertEqual(o.e.cap[0]['historical_route'],-1)
        o.observe(1);self.assertEqual(o.e.cap[0]['historical_route'],0);self.assertEqual(o.e.cap[0]['dependency_mask'],3)
        self.assertEqual(o.e.cap[0]['historical_finalized_round'],4)
        o.e.g['history'][:3]=[3,4,3];o.e.g['history_count']=3;o.observe(4)
        self.assertEqual(o.e.cap[1]['historical_route'],3);self.assertEqual(o.e.cap[4]['historical_route'],-1)
    def test_sampling_versions_and_weighted_gradient(self):
        o=Learner(51008,'C','agem')
        for s,r in [(0,0),(1,1),(2,2),(3,5)]:
            z,y=self.env.batch(s,16,8200,s);o.e.insert(s,0,z,y,s)
            o.e.cap[s]['historical_route']=r;o.e.cap[s]['dependency_mask']=o.e.g['route_masks'][r]
        o.e.g['t']=10
        rows,kk=o.sample(0,4,10);self.assertEqual(len(rows),16);self.assertNotIn(3,kk)
        self.assertNotIn(4,kk);self.assertLessEqual(len(set(rows['id'].tolist())),16)
        actual=o.memory_gradient(rows,kk,(0,1),count=False)
        expected=sum(m.gradient(o.theta,'C',rows[j:j+1]['z'],rows[j:j+1]['y'],int(o.e.cap[int(kk[j])]['historical_route']),(0,1)) for j in range(len(rows)))/len(rows)
        np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=1e-12)
        np.testing.assert_array_equal(rows['id'],o.sample(0,4,10)[0]['id'])
        z,y=self.env.batch(4,16,8200,0)
        with self.assertRaises(ValueError):o.e.insert(0,0,z,y,10)
        before=o.e.cap[0].copy();o.e.insert(4,0,z,y,10);np.testing.assert_array_equal(o.e.cap[0],before)
        unknown=z.copy();unknown[:,11]=0
        with self.assertRaises(ValueError):o.predict(unknown)
    def test_projection_independent_solver_and_edge_cases(self):
        g=np.array([-2.,1.,3.]);h=np.array([1.,2.,0.])
        projected,_=direction(g,h,'agem');np.testing.assert_array_equal(projected,g)
        g=np.array([-4.,1.,3.]);d,_=direction(g,h,'agem')
        solution=minimize(lambda x:.5*np.sum((x-g)**2),g,jac=lambda x:x-g,
            constraints=[dict(type='ineq',fun=lambda x:h@x,jac=lambda x:h)],method='SLSQP',options={'ftol':1e-12})
        self.assertTrue(solution.success);np.testing.assert_allclose(d,solution.x,atol=1e-8,rtol=1e-8)
        for scale in (1.,1e-250,1e250):
            x,_=direction(g,h*scale,'agem');np.testing.assert_allclose(x,d,atol=1e-14)
        np.testing.assert_array_equal(direction(g,np.zeros(3),'agem')[0],g)
        np.testing.assert_array_equal(direction(np.zeros(3),h,'agem')[0],0)
        clipped,_,flag=clip(d*100,10);self.assertTrue(flag);self.assertGreaterEqual(h@clipped,-1e-12)
        with self.assertRaises(ValueError):direction(np.array([np.nan]),None,'sgd')
    def test_hand_counted_step_and_checkpoint(self):
        for a in ARCHS:
            o=Learner(51008,a,'sgd');rec=o.step(*self.packet)
            counts=dict(zip(COUNTERS,map(int,o.e.g['work_counters'])))
            self.assertEqual(counts['joint_commits'],1);self.assertEqual(counts['scoring_forward_units'],8*32)
            self.assertEqual(counts['scoring_path_examples'],8*len(o.routes))
            self.assertEqual(counts['current_backward_units'],16*(32 if a=='A' else 16))
            self.assertEqual(counts['history_examples'],0);self.assertEqual(counts['route_objective_evaluations'],0)
            restored=Learner.restore(o.snapshot());q=self.env.packet(1)
            self.assertEqual(o.step(*q),restored.step(*q));np.testing.assert_array_equal(o.e.raw,restored.e.raw)
            np.testing.assert_array_equal(o.theta,restored.theta)
    def test_audit_refresh_and_consumption(self):
        o=Learner(51008,'B','sgd')
        for t in range(10):o.step(*self.env.packet(t))
        old=o.e.audit.copy();self.assertEqual(o.e.cap[0]['count'][2],8)
        out=assess(o);queried=out[0]['queried']
        if not queried:o.e.consume(0)
        o.step(*self.env.packet(10));self.assertEqual(o.e.cap[0]['count'][2],4)
        self.assertFalse(np.array_equal(old[0],o.e.audit[0]));self.assertEqual(o.e.cap[0]['consumed'],0)
        o.step(*self.env.packet(11));self.assertEqual(o.e.cap[0]['count'][2],8)
        self.assertEqual(o.e.cap[0]['audit_block'],2)

if __name__=='__main__':unittest.main()
