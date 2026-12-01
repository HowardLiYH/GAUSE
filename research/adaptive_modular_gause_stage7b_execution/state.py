"""The exact approved common packed layout, with no retained assessment caches."""
import numpy as np
from research.adaptive_modular_gause_stage5a.state import OBS,Evidence
from research.adaptive_modular_gause_stage5a.environment import PARENTS,TOKENS,context
from .common import LAYOUT,ARCHS,RULES
from .model import WIDTHS,ROUTES

def dtype(fields,size):
    d=np.dtype({'names':[x['name'] for x in fields],
      'formats':[(('<'+x['type'],(x['count'],)) if x['count']>1 else '<'+x['type']) for x in fields],
      'offsets':[x['offset'] for x in fields],'itemsize':size})
    return d
CAP=dtype(LAYOUT['capability_fields'],192)
GLOBAL=dtype(LAYOUT['global_fields'],496)
COUNTERS=tuple(LAYOUT['work_counter_names'])

class State:
    # Views all share one backing byte allocation; no numerical caches outside it.
    __slots__=('raw','replay','discovery','audit','cap','g')
    insert=Evidence.insert
    eligible=Evidence.eligible
    audit_ready=Evidence.audit_ready
    consume=Evidence.consume
    ages=Evidence.ages
    def __init__(self,arch,rule,seed,raw=None):
        self.raw=np.zeros(14336,dtype='u1') if raw is None else raw.copy()
        assert self.raw.shape==(14336,)
        self.replay=np.ndarray((5,7),dtype=OBS,buffer=self.raw,offset=0)
        self.discovery=np.ndarray((5,8),dtype=OBS,buffer=self.raw,offset=3920)
        self.audit=np.ndarray((5,8),dtype=OBS,buffer=self.raw,offset=8400)
        self.cap=np.ndarray((5,),dtype=CAP,buffer=self.raw,offset=12880)
        self.g=np.ndarray((),dtype=GLOBAL,buffer=self.raw,offset=13840)
        if raw is None:
            self.cap['parent']=PARENTS;self.cap['version']=TOKENS
            self.cap['capability']=np.arange(5);self.cap['schema']=1
            self.cap['replay_recorded_route']=255
            self.cap['historical_route']=-1;self.cap['ema'][:,:len(ROUTES[arch])]=1.01
            self.g['initialization_seed']=seed;self.g['previous_cap']=-1
            self.g['pointers']=[0,1,2,3];self.g['ownership']=[0,1,0,1] if arch in ('B','E') else [-1]*4
            self.g['last_learning_route']=-1;self.g['history']=-1
            self.g['settings']=[.03,.1,.2,10.]
            self.g['schema_version']=2;self.g['architecture_id']=ARCHS.index(arch);self.g['rule_id']=RULES.index(rule)
            self.g['route_count']=len(ROUTES[arch]);self.g['module_count']=len(WIDTHS[arch])
            self.g['module_widths'][:len(WIDTHS[arch])]=WIDTHS[arch]
            self.g['route_masks'][:len(ROUTES[arch])]=[sum(1<<i for i in r) for r in ROUTES[arch]]
    def score(self,s,losses,targets,t):
        m=self.cap[s];R=int(self.g['route_count'])
        m['ema'][:R]=.8*m['ema'][:R]+.2*losses;m['ema_count']+=1;m['ema_time']=t+1
        take=min(64-int(m['zero_count']),len(targets))
        if take>0:m['zero_sum']+=float(targets[:take]@targets[:take]);m['zero_count']+=take
    def validate(self):
        assert self.raw.nbytes==14336 and OBS.itemsize==112 and CAP.itemsize==192 and GLOBAL.itemsize==496
        assert np.all(self.cap['count']<=np.array([7,8,8]))
        assert np.array_equal(self.cap['parent'],PARENTS) and np.array_equal(self.cap['version'],TOKENS)
        assert np.all(self.g['reserved']==0)
        for s in range(5):
            r=int(self.cap[s]['historical_route']);mask=int(self.cap[s]['dependency_mask'])
            if int(self.g['architecture_id'])==ARCHS.index('G'):
                occupied=int(self.cap[s]['count'][0]);expected=16 if occupied else 0
                for rr in self.cap[s]['replay_recorded_route'][:occupied]:expected|=int(self.g['route_masks'][rr])
                assert r==-1 and mask==expected
            else:assert mask==(int(self.g['route_masks'][r]) if r>=0 else 0)
            for j in range(7):
                rr=int(self.cap[s]['replay_recorded_route'][j]);p=self.recorded_probability(s,j)
                if j<int(self.cap[s]['count'][0]):assert 0<=rr<int(self.g['route_count']) and 0<=p<=1
                else:assert rr==255 and p==0
            for c,a in enumerate((self.replay,self.discovery,self.audit)):
                rows=a[s,:int(self.cap[s]['count'][c])]
                if not len(rows):continue
                assert context(rows['z'])==s and len(np.unique(rows['id']))==len(rows)
                assert np.all(rows['id']//64<int(self.g['t']))
                offset=rows['id']%64
                assert np.all((offset>=(0,24,28)[c])&(offset<(16,28,32)[c]))
        return True

    def recorded_probability(self,s,j):
        return float(self.cap[s]['replay_recorded_probability_first2'][j] if j<2 else self.g['replay_recorded_probability_remaining'][5*s+j-2])
    def record_predictions(self,s,routes,probabilities,t):
        max_error=0.
        for slot in range(int(self.cap[s]['count'][0])):
            ident=int(self.replay[s,slot]['id'])
            if ident//64!=t:continue
            j=ident%64;value=float(probabilities[j]);stored=np.float32(value)
            self.cap[s]['replay_recorded_route'][slot]=routes[j]
            if slot<2:self.cap[s]['replay_recorded_probability_first2'][slot]=stored
            else:self.g['replay_recorded_probability_remaining'][5*s+slot-2]=stored
            max_error=max(max_error,abs(value-float(stored)))
        if int(self.g['architecture_id'])==ARCHS.index('G'):
            mask=16
            for rr in self.cap[s]['replay_recorded_route'][:int(self.cap[s]['count'][0])]:mask|=int(self.g['route_masks'][rr])
            self.cap[s]['dependency_mask']=mask
        return max_error
