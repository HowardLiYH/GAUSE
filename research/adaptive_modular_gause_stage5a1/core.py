"""Pure offline estimators and decisions: no training/update/generator access."""
import itertools
import numpy as np
MAPS=np.array([tuple(0 if r in pair else 1 for r in range(4)) for pair in itertools.combinations(range(4),2)],dtype=int)
NAMES=('A_EMA','B_discovery','C_phase','D_blend')

def estimates(ema,discovery,available,active):
    """Shapes: (5,2), (5,2), (5,); output (4,5,2), no new persistent state."""
    ema=np.asarray(ema);discovery=np.asarray(discovery);available=np.asarray(available,dtype=bool)
    if ema.shape!=(5,2) or discovery.shape!=(5,2) or available.shape!=(5,):raise ValueError('Shape')
    d=np.where(available[:,None],discovery,ema)
    phase=d.copy();phase[active]=ema[active]
    blend=.5*(ema+d);blend[active]=ema[active]
    return np.stack((ema,d,phase,blend))

def select(losses,uniform):
    ties=np.flatnonzero(losses==np.min(losses))
    return int(ties[min(int(float(uniform)*len(ties)),len(ties)-1)])

def costs(losses,pointers,incumbent,switch_cost=.1):
    # Parent losses, not all five version losses: A uses its latest observed pointer.
    parent=losses[np.asarray(pointers,dtype=int)]
    return np.array([parent[np.arange(4),m].mean()+switch_cost*np.mean(m!=incumbent) for m in MAPS])

def best_map(values,incumbent):
    candidates=np.flatnonzero(values==values.min())
    current=np.flatnonzero(np.all(MAPS==incumbent,axis=1))
    if len(current) and current[0] in candidates:return int(current[0])
    return int(candidates[0])

def squared_losses(theta,z,y):
    w=theta[:192].reshape(16,12);b=theta[192:208];v=theta[208:]
    return (np.tanh(z@w.T+b)@v-y)**2

def paired_statistics(losses):
    """Rows are shared observations, columns are expert losses."""
    n=len(losses)
    if n<2:raise ValueError('At least two paired observations')
    v=losses.var(axis=0,ddof=1);d=losses[:,0]-losses[:,1];vd=float(d.var(ddof=1))
    cov=float(np.sum((losses[:,0]-losses[:,0].mean())*(losses[:,1]-losses[:,1].mean()))/(n-1))
    return dict(n=n,means=losses.mean(axis=0).tolist(),delta=float(d.mean()),variance=vd,
       covariance=cov,independent_variance=float(v.sum()),paired_se=float(np.sqrt(max(0,vd)/n)),
       independent_se=float(np.sqrt(v.sum()/n)),variance_identity_residual=float(vd-(v.sum()-2*cov)))

def age_bin(value):
    if value is None or value<0:return 'unobserved'
    return '0' if value==0 else '1-10' if value<=10 else '11-50' if value<=50 else '51-100' if value<=100 else '101-300' if value<=300 else '>300'
def gap_bin(value):return '<.05' if value<.05 else '.05-.15' if value<.15 else '.15-.40' if value<.4 else '>=.40'

def ranks(values):
    values=np.asarray(values);order=np.argsort(values,kind='stable');out=np.empty(len(values));i=0
    while i<len(order):
        j=i+1
        while j<len(order) and values[order[j]]==values[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2;i=j
    return out

def spearman(x,y):
    if len(x)<3:return None
    a=ranks(x);b=ranks(y)
    if a.std()==0 or b.std()==0:return None
    return float(np.corrcoef(a,b)[0,1])
