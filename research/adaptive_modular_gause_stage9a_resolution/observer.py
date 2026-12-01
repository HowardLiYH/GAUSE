"""Read-only evaluator; held-out results never enter learner state or decisions."""
import hashlib,pickle
import numpy as np
from model import normalize,ce

def cells(errors,losses,labels,mask):
    n=np.bincount(labels[mask],minlength=11)
    err=np.stack([np.bincount(labels[mask],weights=e[mask],minlength=11) for e in errors]).astype(int)
    ls=np.stack([np.bincount(labels[mask],weights=e[mask],minlength=11) for e in losses])
    macro=None if np.any(n==0) else (err/n[None,:]).mean(axis=1).tolist()
    return dict(counts=n.tolist(),errors=err.tolist(),ce_sums=ls.tolist(),macro_error=macro,
                example_error=(err.sum(axis=1)/max(1,n.sum())).tolist(),mean_ce=(ls.sum(axis=1)/max(1,n.sum())).tolist())

class Observer:
    def __init__(self):self.previous={};self.work=dict(forward_examples=0,forward_units=0,path_examples=0,removal_examples=0);self.snapshot_count=0;self.raw_predictions={};self.raw_ce={}
    def snapshot(self,learner,data):
        digest=hashlib.sha256(pickle.dumps(learner,protocol=5)).hexdigest();result=[]
        for context,(ix,labels,groups) in data.evals.items():
            paths=[];mods=[]
            for start in range(0,len(ix),128):
                features=data.eval_features(ix[start:start+128]);z=normalize(features,np.full(len(features),context))
                _,m,p=learner.head.forward(z);paths.append(p);mods.append(m)
                self.work['forward_examples']+=len(z);self.work['forward_units']+=len(z)*sum(learner.head.widths)
                self.work['path_examples']+=len(z)*len(learner.paths)
            paths=np.concatenate(paths,axis=1);mods=np.concatenate(mods,axis=1)
            losses=np.stack([ce(p,labels)[0] for p in paths]);errors=np.argmax(paths,axis=2)!=labels[None,:]
            serve=learner.serve_route(context) if learner.core else 0
            if data.mode!='development':
                key=f's{self.snapshot_count:02d}_b{context+1:02d}'
                self.raw_predictions[key]=np.argmax(paths,axis=2).astype(np.uint8)
                self.raw_ce[key]=losses.astype(np.float32)
            groups_out={name:cells(errors,losses,labels,mask) for name,mask in groups.items()}
            removal=[]
            for j in learner.paths[serve]:
                removed=paths[serve]-mods[j];loss,_=ce(removed,labels)
                removal.append(dict(module=j,ce_increase=float((loss-losses[serve]).mean(dtype=np.float64)),
                                    useful_example_fraction=float(np.mean(loss>losses[serve])),
                                    error_change=float(np.mean(np.argmax(removed,axis=1)!=labels)-np.mean(errors[serve]))))
                self.work['removal_examples']+=len(labels)
            previous=self.previous.get(context)
            changed=None if previous is None else np.mean(np.abs(paths-previous),axis=(1,2),dtype=np.float64).tolist()
            self.previous[context]=paths.copy()
            result.append(dict(context=context,served_route=serve,groups=groups_out,removal=removal,
                               fixed_path_mean_absolute_logit_change=changed,
                               best_complete_path=int(np.argmin(groups_out['primary']['macro_error'])),
                               observed=bool(learner.observed[context])))
        self.snapshot_count+=1
        assert hashlib.sha256(pickle.dumps(learner,protocol=5)).hexdigest()==digest,'Evaluator mutated learner'
        return result
