import numpy as np
from scipy.optimize import minimize
from research.adaptive_modular_gause_stage6a.projection_diagnostic import project,normalized
from research.adaptive_modular_gause.core.update_rules import direction,clip

def test_empty_and_zero_constraints():
    g=np.array([1.,-2.])
    for H in (np.empty((0,2)),np.zeros((3,2))):assert np.array_equal(project(g,H)[0],g)
def test_single_constraint_equals_agem():
    g=np.array([-2.,3.]);H=np.array([[1.,0.]])
    assert np.allclose(project(g,H)[0],direction(g,H[0],'agem')[0],atol=1e-14)
def test_cancellation_counterexample():
    g=np.array([-1.,2.]);H=np.eye(2);aggregate=H.mean(axis=0)
    a=direction(g,aggregate,'agem')[0];v,_=project(g,H)
    assert aggregate@a>0 and H[0]@a<0 and np.allclose(v,[0.,2.])
def test_opposing_duplicate_and_rank_deficient():
    H=np.array([[1.,0.],[-1.,0.],[2.,0.],[0.,0.]])
    v,info=project(np.array([3.,-2.]),H);assert np.allclose(v,[0.,-2.]) and info['rank']==1
def test_tiny_nonzero_constraint_is_not_discarded():
    v,info=project(np.array([-2.,1.]),np.array([[1e-200,0.]]))
    assert np.allclose(v,[0.,1.]) and info['near_zero_rows']==1 and info['exact_zero_rows']==0
def test_zero_direction_and_clipping():
    H=np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    v,_=project(np.array([2.,3.]),H);assert np.linalg.norm(v)<1e-12
    v,_=project(np.array([-4.,12.]),np.eye(2));u,_,_=clip(v,1.)
    assert np.min(u)>=-1e-12 and np.isclose(np.linalg.norm(u),1.)
def test_qp_matches_independent_slsqp_on_small_fixtures():
    rng=np.random.default_rng(107)
    for _ in range(60):
        H=rng.normal(size=(4,7));g=rng.normal(size=7);v,info=project(g,H)
        ref=minimize(lambda x:.5*np.sum((x-g)**2),np.zeros(7),jac=lambda x:x-g,
            constraints=[{'type':'ineq','fun':lambda x:H@x,'jac':lambda x:H}],method='SLSQP',options={'ftol':1e-12,'maxiter':300})
        assert ref.success and np.allclose(v,ref.x,atol=2e-7)
        assert np.isclose(g@v,v@v,atol=1e-8) and info['stationarity_residual']<1e-10
def test_row_scaling_and_permutation():
    H=np.array([[1.,0.,0.],[-1.,1.,0.],[0.,0.,1.]])
    g=np.array([-2.,-3.,4.]);a,_=project(g,H);b,_=project(g,H[::-1]*np.array([1e-80,2.,1e80])[:,None])
    assert np.allclose(a,b,atol=1e-10)
