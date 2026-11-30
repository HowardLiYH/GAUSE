"""Separate versioned calibration generator; never passed into the learner."""
import numpy as np
NAMES=('A0','B','C','D','A1')
PARENTS=np.array([0,1,2,3,0])
TOKENS=np.array([-1,0,0,0,1])
SCHEDULE=(0,1,2,3,4,1,0,2,3,4,0,1)
def rng(seed, domain, index=0):
    return np.random.default_rng(np.random.SeedSequence([int(seed),int(domain),int(index)]))
def context(z):
    z=np.asarray(z)
    if z.ndim!=2 or z.shape[1]!=12: raise ValueError('Input schema')
    label=z[:,7:11]
    if not np.all((label==0)|(label==1)) or not np.all(label.sum(axis=1)==1): raise ValueError('Parent context')
    parents=np.argmax(label,axis=1)
    if not np.all(parents==parents[0]) or not np.all(z[:,11]==z[0,11]): raise ValueError('Mixed context')
    p=int(parents[0]); token=float(z[0,11])
    if p==0: return 0 if token==-1 else 4 if token==1 else None
    return p if token==0 else None
class Environment:
    def __init__(self, seed):
        self.seed=int(seed)
        q,r=np.linalg.qr(rng(seed,8100).normal(size=(7,5)),mode='reduced')
        self.directions=(q*np.where(np.diag(r)>=0,1.,-1.)).T
    def components(self,u):
        return np.sin(1.5*(u@self.directions.T))/np.sqrt((1-np.exp(-4.5))/2)
    def means(self,u):
        h=self.components(u)
        return np.column_stack((h[:,0],(h[:,0]+.5*h[:,1])/np.sqrt(1.25),
             (h[:,0]+.5*h[:,2])/np.sqrt(1.25),(h[:,3]+h[:,4])/np.sqrt(2),(h[:,0]+h[:,4])/np.sqrt(2)))
    def batch(self,s,n,domain,index=0,unknown=False):
        random=rng(self.seed,domain,index); u=random.normal(size=(n,7))
        z=np.zeros((n,12)); z[:,:7]=u; z[:,7+PARENTS[s]]=1
        z[:,11]=0 if unknown else TOKENS[s]
        y=self.means(u)[:,s]+.1*random.normal(size=n)
        return z,y
    def packet(self,t):
        s=SCHEDULE[t//100]
        z,y=self.batch(s,16,8200,t);qz,qy=self.batch(s,16,8201,t)
        return z,y,qz,qy
    def probes(self,n=2048):
        return [self.batch(s,n,8300,s) for s in range(5)]
    def unknown_probes(self,n=2048):
        # Identical input draws and target noise for the paired versions.
        return [self.batch(s,n,8301,0,unknown=True) for s in (0,4)]
