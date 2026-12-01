"""Isolated selected-expert protection intervention; historical code is untouched."""
import inspect
import textwrap
import numpy as np
from research.neural_pilot import core as n
from research.adaptive_modular_gause_stage5a import learner as old
from research.adaptive_modular_gause_stage5c.adapters import numerical_proxy
from research.adaptive_modular_gause_stage5c.allocator import MAPS
from research.adaptive_modular_gause.core.update_rules import direction
from research.adaptive_modular_gause_stage6a.projection_diagnostic import project, normalized, norm

RULES=('sgd','agem','gem')
POLICIES=('balanced','nonempty')


def learning_class(policy,counters=None,callback=None,observer=None):
    if policy not in POLICIES:raise ValueError(policy)
    counters={} if counters is None else counters
    for key in ('assignment_calls','map_cost_evaluations','current_gradient_calls','history_gradient_calls',
                'history_gradient_examples','solver_calls','solver_subsets','max_solver_known_array_bytes'):
        counters.setdefault(key,0)
    latest={}

    def protect(obj,g,rows,capabilities):
        counters['current_gradient_calls']+=1
        if len(rows):
            obj.count('memory_forward_examples',len(rows));obj.count('memory_backward_examples',len(rows))
            counters['history_gradient_examples']+=len(rows)
        if obj.rule!='gem':
            m=None
            if len(rows):
                m=n.gradient(obj.theta[obj._selected_for_projection],rows['z'],rows['y'],old.MASK)
                counters['history_gradient_calls']+=1
            latest['solver']=None
            return direction(g,m,obj.rule)
        ids=sorted(set(capabilities.tolist()))
        H=np.array([n.gradient(obj.theta[obj._selected_for_projection],rows[capabilities==s]['z'],
            rows[capabilities==s]['y'],old.MASK) for s in ids]).reshape(-1,224)
        counters['history_gradient_calls']+=len(ids)
        v,certificate=project(g,H)
        A,length,keep=normalized(H)
        counters['solver_calls']+=1;counters['solver_subsets']+=certificate['candidates_tested']
        # Known simultaneous major arrays only; actual solver temporaries/RSS are additional.
        counters['max_solver_known_array_bytes']=max(counters['max_solver_known_array_bytes'],
            H.nbytes+A.nbytes+g.nbytes+v.nbytes+8*len(H)**2+8*len(H))
        latest['solver']=dict(**certificate,capabilities=ids,sample_counts=[int(np.sum(capabilities==s)) for s in ids],
            history_norms=length.tolist(),raw_before=(H@g).tolist(),raw_after=(H@v).tolist(),
            normalized_before=(A@g).tolist(),normalized_after=(A@v).tolist(),current_dot=float(g@v),
            retained_energy=float(v@v/(g@g)) if norm(g)>0 else None,
            near_zero=bool(norm(v)<=1e-10*max(1.,norm(g))))
        return v,dict(projected=bool(norm(v-g)>1e-12),constraint=float(np.min(A@v)) if len(A) else 0.)

    source=textwrap.dedent(inspect.getsource(old.Learner.step))
    replacement="""m=None
    if len(rows):
        m=n.gradient(self.theta[winner],rows['z'],rows['y'],MASK)
        self.count('memory_forward_examples',len(rows));self.count('memory_backward_examples',len(rows))
    raw,info=direction(g,m,self.rule)"""
    assert source.count(replacement)==1
    source=source.replace(replacement,"self._selected_for_projection=winner\n    raw,info=protect(self,g,rows,kk)\n    del self._selected_for_projection")
    assert source.count("if self.rule=='agem'")==1
    source=source.replace("if self.rule=='agem'","if self.rule in ('agem','gem')")
    assert source.count('np.bincount(self.owner,minlength=2).tolist()==[2,2]')==1
    source=source.replace('np.bincount(self.owner,minlength=2).tolist()==[2,2]','tuple(self.owner) in FEASIBLE')
    namespace=dict(old.Learner.step.__globals__)
    namespace.update(n=numerical_proxy(old.n,policy,counters),protect=protect,FEASIBLE=MAPS[policy])
    exec(compile(source,'<Stage6B selected-expert protection binding>','exec'),namespace)
    inherited=namespace['step']

    class Learner(old.Learner):
        def __init__(self,seed,rule):
            if rule not in RULES:raise ValueError(rule)
            super().__init__(seed,'agem' if rule=='gem' else rule)
            self.rule=rule

        def step(self,z,y,qz,qy):
            t=int(self.e.g['t']);capture=observer is not None and (t+1)%10==0
            before=self.theta.copy() if capture else None
            latest.clear()
            record=inherited(self,z,y,qz,qy)
            record['solver']=latest['solver']
            if capture:observer(self,record,before,z,y)
            if callback is not None:callback(self,record)
            latest.clear()
            return record

    return Learner
