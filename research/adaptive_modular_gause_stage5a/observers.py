"""Functional-state observers; no learning/routing decision reads these results."""
import numpy as np
from research.neural_pilot import core as n
from .learner import MASK
from .state import STATUSES
THRESHOLDS=(.25,.5,.75)
def stats(theta,rows):
    losses=(n.forward(theta,rows['z'],MASK)-rows['y'])**2
    mean=float(losses.mean());var=float(losses.var(ddof=1)) if len(rows)>1 else float('nan')
    return mean,var,float(np.sqrt(var/len(rows)))
def classify(mean,se,epsilon,conservative=False):
    if not conservative: return 'adequate' if mean<=epsilon else 'inadequate'
    if mean+2*se<=epsilon: return 'adequate'
    if mean-2*se>epsilon: return 'inadequate'
    return 'uncertain'
def freshness_status(e,s,i):
    m=e.cap[s]
    if not m['ema_count']: return 'unobserved'
    if not e.eligible(s): return 'insufficient'
    if int(e.g['revisions'][i])!=int(m['assessment_model'][i]): return 'stale'
    # Assessments remember their evidence revision; a later FIFO change invalidates a cached claim.
    if int(m['assessment_evidence'])!=int(m['evidence_revision']): return 'stale'
    if e.ages(s)[0]>300: return 'stale'
    return 'current'
def assess(learner):
    e=learner.e;t=int(e.g['t']);rows_out=[]
    for s in range(5):
        m=e.cap[s];eligible=e.eligible(s);age,young=e.ages(s)
        observed=bool(m['ema_count']);discovery=e.discovery[s,:int(m['count'][1])]
        pre_model_age=(e.g['revisions'].astype('int64')-m['assessment_model'].astype('int64')).tolist()
        if len(discovery):
            ds=np.array([stats(th,discovery) for th in learner.theta]);learner.count('discovery_examples',2*len(discovery))
            m['mean']=ds[:,0];m['variance']=ds[:,1];m['assessment_time']=t
            m['assessment_model']=e.g['revisions'];m['assessment_evidence']=m['evidence_revision'];m['discovery_queries']+=1
        else: ds=np.full((2,3),np.nan)
        zero=float(m['zero_sum']/64) if m['zero_count']==64 else None
        bstate='unobserved' if not observed else 'insufficient' if not eligible else None
        states={a:[] for a in THRESHOLDS}
        for a in THRESHOLDS:
            for i in range(2):
                if bstate: states[a].append([bstate]*3)
                else:
                    c='stale' if freshness_status(e,s,i)!='current' else classify(ds[i,0],ds[i,2],a*zero,True)
                    states[a].append([classify(m['ema'][i],0,a*zero),classify(ds[i,0],0,a*zero),c])
        ready=e.audit_ready(s);audit_age,audit_young=e.ages(s,2)
        candidate=any(x[2] in ('adequate','inadequate') for x in states[.5])
        query=bool(candidate and ready and audit_age<=300)
        ablock=int(m['audit_block']);audit=None
        if query:
            audit=np.array([stats(th,e.audit[s]) for th in learner.theta]);learner.count('audit_examples',16)
            m['audit_mean']=audit[:,0];e.consume(s)
        for i in range(2):
            out_states={}
            for a in THRESHOLDS:
                abc=states[a][i];c=abc[2]
                if c not in ('adequate','inadequate'): d=c
                elif not query: d='stale' if ready and audit_age>300 else 'audit_unavailable'
                else:
                    audit_s=classify(audit[i,0],audit[i,2],a*zero,True)
                    d=c if audit_s==c else 'uncertain'
                out_states[str(a)]=abc+[d]
            m['status'][i]=STATUSES.index(out_states['0.5'][2])
            estimates=[float(m['ema'][i]) if observed else None, float(ds[i,0]) if len(discovery) else None,
                       float(ds[i,0]) if len(discovery) else None,
                       float(audit[i,0]) if query else float(ds[i,0]) if len(discovery) else None]
            rows_out.append(dict(t=t,capability=s,expert=i,eligible=eligible,observed=observed,
              dormant=observed and s!=int(e.g['previous']),zero_reference=zero,
              observation_age=age,youngest_observation_age=young,assessment_age=0 if observed else None,
              model_update_age=0 if observed else None,previous_model_update_age=pre_model_age[i],
              ema_observation_age=t-int(m['ema_time']) if observed else None,
              ema_model_update_age=int(e.g['revisions'][i])-int(m['ema_revision'][i]) if observed else None,
              model_revision=int(e.g['revisions'][i]),evidence_revision=int(m['evidence_revision']),
              distinct_observations=len(discovery),variance=float(ds[i,1]) if len(discovery)>1 else None,
              standard_error=float(ds[i,2]) if len(discovery)>1 else None,estimates=estimates,statuses=out_states,
              audit_available=ready,audit_candidate=candidate,audit_queried=query,audit_block=ablock,
              audit_age=audit_age,audit_mean=float(audit[i,0]) if query else None,
              audit_se=float(audit[i,2]) if query else None,
              discovery_audit_disagree=bool(classify(ds[i,0],0,.5*zero)!=classify(audit[i,0],0,.5*zero)) if query else None))
    return rows_out

def cached_diagnostics(learner):
    e=learner.e;t=int(e.g['t']);out=[]
    for s in range(5):
        m=e.cap[s]
        for i in range(2):
            out.append(dict(t=t,capability=s,expert=i,status=freshness_status(e,s,i),
              model_update_age=int(e.g['revisions'][i])-int(m['assessment_model'][i]),
              assessment_age=t-int(m['assessment_time']),observation_age=e.ages(s)[0],
              evidence_revision=int(m['evidence_revision']),assessed_evidence_revision=int(m['assessment_evidence'])))
    return out
