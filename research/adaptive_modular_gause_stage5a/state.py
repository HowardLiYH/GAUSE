"""One 14,336-byte packed evidence/manager allocation, without Python object fields."""
import numpy as np
from .environment import PARENTS,TOKENS,context
OBS=np.dtype([('z','<f8',(12,)),('y','<f8'),('id','<u8')],align=False)
def padded(fields,size):
    used=np.dtype(fields,align=False).itemsize
    if used>size: raise ValueError((used,size))
    return np.dtype(fields+[('_reserved','u1',(size-used,))],align=False)
CAP=padded([
 ('parent','<u4'),('version','<i4'),('capability','<u4'),('schema','<u4'),
 ('count','u1',(3,)),('pos','u1',(3,)),('consumed','u1'),('status','u1',(2,)),('protection','i1'),('_pad','u1',(6,)),
 ('last_observed','<u8'),('evidence_revision','<u8'),('zero_sum','<f8'),('zero_count','<u8'),
 ('ema','<f8',(2,)),('ema_count','<u8'),('ema_time','<u8'),('ema_revision','<u8',(2,)),
 ('mean','<f8',(2,)),('variance','<f8',(2,)),('assessment_time','<u8'),('assessment_model','<u8',(2,)),
 ('assessment_evidence','<u8'),('audit_mean','<f8',(2,)),('audit_block','<u8'),('consumed_time','<u8'),
 ('ready_time','<u8'),('audit_queries','<u8'),('discovery_queries','<u8'),('refresh_wait_total','<u8')],256)
GLOBAL=padded([('pointers','<i4',(4,)),('revisions','<u8',(2,)),('t','<u8'),
 ('settings','<f8',(4,)),('counters','<u8',(4,)),('unknown_count','<u8'),('previous','<i8')],176)
STATUSES=('unobserved','insufficient','adequate','inadequate','uncertain','stale','version_unknown','audit_unavailable')
class Evidence:
    def __init__(self,raw=None):
        self.raw=np.zeros(14336,dtype='u1') if raw is None else raw.copy()
        if self.raw.nbytes!=14336: raise ValueError('Packed budget')
        self.replay=np.ndarray((5,7),dtype=OBS,buffer=self.raw,offset=0)
        self.discovery=np.ndarray((5,8),dtype=OBS,buffer=self.raw,offset=3920)
        self.audit=np.ndarray((5,8),dtype=OBS,buffer=self.raw,offset=8400)
        self.cap=np.ndarray((5,),dtype=CAP,buffer=self.raw,offset=12880)
        self.g=np.ndarray((),dtype=GLOBAL,buffer=self.raw,offset=14160)
        if raw is None:
            self.cap['parent']=PARENTS; self.cap['version']=TOKENS;self.cap['capability']=np.arange(5);self.cap['schema']=1
            self.cap['protection']=-1;self.cap['ema']=1.01;self.cap['mean']=np.nan;self.cap['variance']=np.nan;self.cap['audit_mean']=np.nan
            self.g['pointers']=[0,1,2,3];self.g['previous']=-1;self.g['settings']=[.5,.25,.75,300]
    def insert(self,s,channel,z,y,t):
        if context(z)!=s or s is None: raise ValueError('Wrong/unknown version insertion')
        channel=int(channel);m=self.cap[s];a=(self.replay,self.discovery,self.audit)[channel]
        # IDs t*64 + channel offset; train 0:16, score16:24 (not stored), discovery24:28, audit28:32.
        offsets=(0,24,28)
        if channel==2 and m['consumed']:
            m['count'][2]=0;m['pos'][2]=0;m['consumed']=0
            a[s].fill(0)
        for j,(zz,yy) in enumerate(zip(z,y)):
            if channel==2 and m['count'][2]==8: break
            p=int(m['pos'][channel]); a[s,p]=(zz,yy,t*64+offsets[channel]+j)
            m['pos'][channel]=(p+1)%a.shape[1];m['count'][channel]=min(a.shape[1],int(m['count'][channel])+1)
        m['last_observed']=t+1
        if channel==1: m['evidence_revision']+=1
        if channel==2 and m['count'][2]==8 and m['ready_time']<=m['consumed_time']:
            m['ready_time']=t+1;m['audit_block']+=1
            if m['consumed_time']: m['refresh_wait_total']+=(t+1)-int(m['consumed_time'])
    def score(self,s,losses,targets,t):
        m=self.cap[s];m['ema']=.8*m['ema']+.2*losses;m['ema_count']+=1
        m['ema_time']=t+1;m['ema_revision']=self.g['revisions']
        take=min(64-int(m['zero_count']),len(targets))
        if take>0: m['zero_sum']+=float(targets[:take]@targets[:take]);m['zero_count']+=take
    def eligible(self,s):
        m=self.cap[s];return bool(m['zero_count']==64 and m['count'][1]==8)
    def audit_ready(self,s):
        m=self.cap[s];return bool(m['count'][2]==8 and not m['consumed'])
    def consume(self,s):
        if not self.audit_ready(s): raise ValueError('Audit exhausted')
        m=self.cap[s];m['consumed']=1;m['consumed_time']=self.g['t'];m['audit_queries']+=1
    def ages(self,s,channel=1):
        m=self.cap[s];a=(self.replay,self.discovery,self.audit)[channel]
        ids=a[s,:int(m['count'][channel])]['id']
        if not len(ids): return -1,-1
        age=int(self.g['t'])-(ids//64+1).astype('int64')
        return int(age.max()),int(age.min())
    def validate(self):
        assert self.raw.nbytes==14336 and OBS.itemsize==112 and CAP.itemsize==256 and GLOBAL.itemsize==176
        assert np.all(self.cap['count']<=np.array([7,8,8]))
        assert np.array_equal(self.cap['parent'],PARENTS) and np.array_equal(self.cap['version'],TOKENS)
        for s in range(5):
            for c,a in enumerate((self.replay,self.discovery,self.audit)):
                rows=a[s,:int(self.cap[s]['count'][c])]
                if not len(rows): continue
                assert context(rows['z'])==s
                assert len(np.unique(rows['id']))==len(rows)
                assert np.all(rows['id']//64<int(self.g['t']))
                offset=rows['id']%64
                assert np.all((offset>= (0,24,28)[c]) & (offset< (16,28,32)[c]))
        return True
