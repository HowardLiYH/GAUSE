import ast
from pathlib import Path
import numpy as np
from research.adaptive_modular_gause_stage5a1.core import estimates,select,costs,best_map,MAPS,paired_statistics,spearman

def test_fixed_hybrids_and_unavailable_fallback():
    e=np.arange(10.).reshape(5,2);d=e+4;valid=np.array([True,True,False,True,True]);out=estimates(e,d,valid,4)
    assert np.array_equal(out[0],e) and np.array_equal(out[1,2],e[2])
    assert np.array_equal(out[2,4],e[4]) and np.array_equal(out[2,0],d[0])
    assert np.array_equal(out[3,0],e[0]+2) and np.array_equal(out[3,2],e[2])
    assert np.array_equal(e,np.arange(10.).reshape(5,2))

def test_paired_covariance_can_help_or_hurt():
    positive=paired_statistics(np.array([[1.,2.],[2.,3.],[3.,4.]]))
    negative=paired_statistics(np.array([[1.,3.],[2.,2.],[3.,1.]]))
    assert positive['variance']<positive['independent_variance']
    assert negative['variance']>negative['independent_variance']
    for r in (positive,negative):assert abs(r['variance_identity_residual'])<1e-12

def test_ranking_does_not_certify_adequacy():
    bad=np.array([3.,4.]);assert select(bad,.3)==0 and bad.min()>.5
    # A shared loss offset changes absolute error but preserves difference/decision.
    assert select(bad+100,.3)==0 and np.diff(bad+100)==np.diff(bad)
    assert select(np.array([1.,1.]),.1)==0 and select(np.array([1.,1.]),.9)==1

def test_matching_pointer_and_switch_cost():
    losses=np.array([[.1,2.],[.1,2.],[2.,.1],[2.,.1],[4.,.2]])
    incumbent=np.array([0,1,0,1]);p=[4,1,2,3];c=costs(losses,p,incumbent)
    manual=[]
    for m in MAPS:
        manual.append(sum(losses[p[r],m[r]] for r in range(4))/4+.1*sum(m[r]!=incumbent[r] for r in range(4))/4)
    assert np.allclose(c,manual) and all(np.bincount(m).tolist()==[2,2] for m in MAPS)
    old=costs(losses,[0,1,2,3],incumbent);assert not np.array_equal(c,old)
    eq=costs(np.ones((5,2)),p,incumbent);assert np.array_equal(MAPS[best_map(eq,incumbent)],incumbent)

def test_current_vs_incoming_incumbent_are_not_interchangeable():
    x=np.array([[0,.08],[0,.08],[.08,0],[.08,0],[0,0]])
    old=np.array([0,1,0,1]);new=np.array([0,0,1,1])
    assert not np.array_equal(costs(x,[0,1,2,3],old),costs(x,[0,1,2,3],new))

def test_spearman_handles_ties_and_undefined():
    assert np.isclose(spearman([1,2,2,4],[2,3,3,8]),1)
    assert spearman([1,1,1],[1,2,3]) is None

def test_no_update_entry_points_in_analysis_sources():
    root=Path(__file__).resolve().parents[1]
    for name in ('core.py','scan.py','summarize.py'):
        p=root/name
        if not p.exists():continue
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node,ast.Call):
                fun=node.func
                label=fun.attr if isinstance(fun,ast.Attribute) else fun.id if isinstance(fun,ast.Name) else ''
                assert label not in ('step','simulate','gradient','initialize','restore','consume','packet','batch'),(name,label)
