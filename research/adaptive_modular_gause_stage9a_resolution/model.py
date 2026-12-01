"""Fixed Stage 9A float32 heads and complete-logit derivatives; no fitted encoder."""
import itertools
import numpy as np

D=2058
K=11
WIDTHS={'A':(32,),'B':(16,16),'E':(16,16),'F':(16,16),'C':(8,8,8,8),'H':(7,7,7,7),'linear':()}
PATHS={a:tuple(itertools.combinations(range(4),2)) if a in ('C','H') else tuple((j,) for j in range(len(w))) for a,w in WIDTHS.items()}
PATHS['linear']=((0,),)

def ce(logits,y,mask=None):
    """Per-example losses and derivative of their mean, including short batches."""
    a=logits.copy()
    if mask is not None:a[:,~mask]=-np.inf
    a-=a.max(axis=1,keepdims=True)
    p=np.exp(a);den=p.sum(axis=1,keepdims=True)
    losses=np.log(den[:,0])-a[np.arange(len(y)),y]
    p/=den;p[np.arange(len(y)),y]-=1;p/=np.float32(len(y))
    return losses,p

def normalize(features,contexts):
    z=np.zeros((len(features),D),np.float32)
    norms=np.linalg.norm(features,axis=1,keepdims=True)
    np.divide(features,norms,out=z[:,:2048],where=norms!=0)
    z[:,:2048]*=np.float32(np.sqrt(2048))
    z[np.arange(len(z)),2048+np.asarray(contexts)]=1
    return z

class Head:
    def __init__(self,arch,seed):
        self.arch=arch;self.widths=WIDTHS[arch];self.paths=PATHS[arch]
        self.gain=np.float32(1/np.sqrt(2) if arch=='A' else 1)
        rng=np.random.default_rng(seed)
        if arch=='linear':
            rng=np.random.default_rng(np.random.SeedSequence([seed,9001]))
            self.theta=np.concatenate([rng.normal(0,1/np.sqrt(D),(D,K)).astype(np.float32).ravel(),np.zeros(K,np.float32)])
            self.units=[np.arange(1)];return
        w=rng.normal(0,1/np.sqrt(D),(32,D)).astype(np.float32)
        b=np.zeros(32,np.float32);v=rng.normal(0,1/4,(32,K)).astype(np.float32)
        if arch=='H':
            ids=np.concatenate([np.arange(j*8,j*8+7) for j in range(4)])
            w=w[ids];b=b[ids];v=v[ids]*np.float32(np.sqrt(8/7))
        self.theta=np.concatenate([w.ravel(),b,v.ravel()])
        edges=np.cumsum([0,*self.widths]);self.units=[np.arange(edges[j],edges[j+1]) for j in range(len(self.widths))]
    def views(self,theta=None):
        t=self.theta if theta is None else theta
        if self.arch=='linear':return t[:D*K].reshape(D,K),t[D*K:]
        h=sum(self.widths);return t[:h*D].reshape(h,D),t[h*D:h*(D+1)],t[h*(D+1):].reshape(h,K)
    def forward(self,z):
        if self.arch=='linear':
            w,b=self.views();out=z@w+b
            return None,out[None,:,:],out[None,:,:]
        w,b,v=self.views();h=np.tanh(z@w.T+b)
        modules=np.stack([(h[:,ids]@v[ids])*self.gain for ids in self.units])
        paths=np.stack([sum((modules[j] for j in p),start=np.zeros_like(modules[0])) for p in self.paths])
        return h,modules,paths
    def gradient(self,z,h,dlogits,path,eligible=None):
        g=np.zeros_like(self.theta)
        if self.arch=='linear':
            gw,gb=self.views(g);gw[:]=z.T@dlogits;gb[:]=dlogits.sum(axis=0);return g
        active=self.paths[path] if eligible is None else tuple(j for j in self.paths[path] if j in eligible)
        if not active:return g
        ids=np.concatenate([self.units[j] for j in active]);w,b,v=self.views();gw,gb,gv=self.views(g)
        hv=h[:,ids];d=dlogits*self.gain
        gv[ids]=hv.T@d
        dh=(d@v[ids].T)*(1-hv*hv)
        gw[ids]=dh.T@z;gb[ids]=dh.sum(axis=0)
        return g
    def block_norms(self,delta):
        if self.arch=='linear':return [float(np.linalg.norm(delta))]
        w,b,v=self.views(delta)
        return [float(np.sqrt(np.sum(w[i].astype(np.float64)**2)+np.sum(b[i].astype(np.float64)**2)+np.sum(v[i].astype(np.float64)**2))) for i in self.units]
    def mask_blocks(self,g,eligible):
        if self.arch=='linear':return
        w,b,v=self.views(g)
        for j,ids in enumerate(self.units):
            if j not in eligible:w[ids]=0;b[ids]=0;v[ids]=0


def correlations(end,start,previous):
    """PVBF equations on their defined domain. No invented degeneracy fallback."""
    delta=np.abs(end-start);mean=float(delta.mean(dtype=np.float64))
    if not np.isfinite(mean) or mean<=0:raise ArithmeticError('PVBF undefined mean displacement')
    relative=delta/np.float32(mean);lo=float(relative.min());hi=float(relative.max())
    if not np.isfinite(hi-lo) or hi<=lo:raise ArithmeticError('PVBF undefined min-max span')
    current=(relative-np.float32(lo))/np.float32(hi-lo)*np.float32(1.5)+np.float32(.5)
    return np.maximum(previous,current),dict(mean_displacement=mean,relative_min=lo,relative_max=hi)
