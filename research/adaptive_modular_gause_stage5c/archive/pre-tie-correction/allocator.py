"""Only intervention: fixed feasible assignment set, inherited objective and ties."""
import itertools
import numpy as np
POLICIES=('balanced','nonempty','unrestricted')
ALL=tuple(itertools.product((0,1),repeat=4))
MAPS={
 'balanced':tuple(m for m in ALL if sum(m)==2),
 'nonempty':tuple(m for m in ALL if 1<=sum(m)<=3),
 'unrestricted':ALL}

def assignment(compat,old_owner,identities,cost,policy='balanced'):
    rows={int(i):pos for pos,i in enumerate(identities)}
    objectives=[]
    for mapping in MAPS[policy]:
        value=np.mean([compat[rows[mapping[r]],r] for r in range(4)])
        value+=cost*np.mean(np.asarray(mapping)!=old_owner)
        objectives.append(value)
    minimum=min(objectives);candidates=[j for j,v in enumerate(objectives) if v==minimum]
    if tuple(old_owner) in MAPS[policy]:
        old_index=MAPS[policy].index(tuple(old_owner))
        if old_index in candidates:return np.array(old_owner),np.array(objectives)
    return np.array(MAPS[policy][candidates[0]]),np.array(objectives)

def separable(compat,old_owner,identities,cost):
    rows={int(i):pos for pos,i in enumerate(identities)};owner=np.asarray(old_owner).copy()
    for r,old in enumerate(old_owner):
        other=1-int(old)
        if compat[rows[other],r]+cost<compat[rows[int(old)],r]:owner[r]=other
    return owner
