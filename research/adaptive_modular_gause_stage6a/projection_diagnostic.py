"""Offline mathematical projection only. No learner, optimizer or committed update."""
import itertools
import numpy as np
TOL=1e-10
RCOND=1e-12
def norm(x):
    scale=float(np.max(np.abs(x))) if np.size(x) else 0.
    return 0. if scale==0 else scale*float(np.linalg.norm(x/scale))
def normalized(H):
    H=np.asarray(H,float);length=np.array([norm(row) for row in H])
    keep=np.flatnonzero(length>0)
    A=np.array([H[j]/length[j] for j in keep]).reshape(len(keep),H.shape[1])
    return A,length,keep
def project(g,H):
    g=np.asarray(g,float);H=np.asarray(H,float).reshape(-1,len(g))
    if not np.isfinite(g).all() or not np.isfinite(H).all():raise ValueError('Nonfinite diagnostic gradient')
    if len(H)>4:raise ValueError('At most four inactive capabilities')
    A,length,keep=normalized(H);scale=max(1.,norm(g));tol=TOL*scale
    candidates=[];tested=0
    for size in range(len(A)+1):
        for subset in itertools.combinations(range(len(A)),size):
            tested+=1;alpha=np.zeros(len(A))
            if subset:
                B=A[list(subset)];gram=B@B.T;rhs=-(B@g)
                solution=np.linalg.lstsq(gram,rhs,rcond=RCOND)[0]
                if norm(gram@solution-rhs)>tol or np.min(solution)<-tol:continue
                alpha[list(subset)]=solution
            v=g+A.T@alpha;dots=A@v
            if len(A) and np.min(dots)<-tol:continue
            if len(A) and np.max(np.abs(alpha*dots))>TOL*max(1.,norm(g)**2,norm(alpha)*norm(v)):continue
            objective=.5*float((v-g)@(v-g))
            candidates.append((objective,subset,v,alpha,dots))
    if not candidates:raise ArithmeticError('No KKT-certified diagnostic projection; no fallback')
    objective,subset,v,alpha,dots=min(candidates,key=lambda x:(x[0],x[1]))
    full=np.zeros(len(H));full[keep]=alpha
    return v,dict(objective=objective,active_constraints=int(np.sum(np.abs(dots)<=tol)),positive_multipliers=int(np.sum(alpha>tol)),
        candidates_tested=tested,normalized_dual=full.tolist(),min_normalized_constraint=float(dots.min()) if len(dots) else 0.,
        stationarity_residual=norm(v-g-A.T@alpha),complementarity=float(np.max(np.abs(alpha*dots))) if len(dots) else 0.,
        exact_zero_rows=int(np.sum(length==0)),near_zero_rows=int(np.sum((length>0)&(length<=1e-12))),rank=int(np.linalg.matrix_rank(A,tol=RCOND)) if len(A) else 0)
