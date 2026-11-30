"""Isolated code bindings: no mutation of historical modules or data."""
import copy,inspect,textwrap
from types import FunctionType,SimpleNamespace
import numpy as np
from research.adaptive_modular_gause.core import engine as original
from research.adaptive_modular_gause.core import allocation as allocation_module
from research.adaptive_modular_gause_stage5a import learner as calibration
from .allocator import assignment,MAPS

def numerical_proxy(n,policy,counters):
    def choose(compat,old,ids,cost):
        counters['assignment_calls']+=1;counters['map_cost_evaluations']+=len(MAPS[policy])
        return assignment(compat,old,ids,cost,policy)
    return SimpleNamespace(**{**vars(n),'matching_assignment':choose})

def original_simulator(policy,counters=None,snapshots=None):
    counters={} if counters is None else counters
    counters.setdefault('assignment_calls',0);counters.setdefault('map_cost_evaluations',0)
    ag=dict(allocation_module.allocate.__globals__);ag['n']=numerical_proxy(allocation_module.n,policy,counters)
    allocate=FunctionType(allocation_module.allocate.__code__,ag,argdefs=allocation_module.allocate.__defaults__)
    sg=dict(original.step.__globals__);sg['allocate']=allocate
    step=FunctionType(original.step.__code__,sg,argdefs=original.step.__defaults__);step.__kwdefaults__=original.step.__kwdefaults__
    gg=dict(original.simulate.__globals__);gg['step']=step
    if snapshots is not None:
        def checkpoint(path,state,trace,events,identity):
            snapshots.append(copy.deepcopy(state))
        gg['n']=SimpleNamespace(**{**vars(original.n),'checkpoint_save':checkpoint})
    sim=FunctionType(original.simulate.__code__,gg,argdefs=original.simulate.__defaults__);sim.__kwdefaults__=original.simulate.__kwdefaults__
    return sim

def calibration_class(policy,counters=None,callback=None):
    counters={} if counters is None else counters
    counters.setdefault('assignment_calls',0);counters.setdefault('map_cost_evaluations',0)
    source=textwrap.dedent(inspect.getsource(calibration.Learner.step))
    old="np.bincount(self.owner,minlength=2).tolist()==[2,2]"
    assert source.count(old)==1
    # The sole source edit relaxes the assertion to match the intervention's set.
    source=source.replace(old,"tuple(self.owner) in FEASIBLE")
    glob=dict(calibration.Learner.step.__globals__);glob['n']=numerical_proxy(calibration.n,policy,counters);glob['FEASIBLE']=MAPS[policy]
    exec(compile(source,'<Stage5C calibration step binding>','exec'),glob)
    inherited=glob['step']
    class BoundLearner(calibration.Learner):
        def step(self,*args,**kwargs):
            result=inherited(self,*args,**kwargs)
            if callback is not None:callback(self,result)
            return result
    return BoundLearner
