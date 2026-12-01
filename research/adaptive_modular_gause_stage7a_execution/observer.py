"""Read-only full-path probes, gradient diagnostics and frozen/module-removal ablations."""
from collections import Counter
import numpy as np
from . import model as m

class Observer:
    def __init__(self,probes,unknown):
        self.probes=probes;self.unknown=unknown;self.counts=Counter()
        self.states=[];self.capabilities=[];self.removals=[];self.geometry=[]
    def outputs(self,theta,arch,z):
        # All ablation inputs are processed in bounded blocks; reuse scalar outputs.
        out=np.empty((len(z),len(m.WIDTHS[arch])))
        for start in range(0,len(z),128):
            block=z[start:start+128]
            for j,h in enumerate(m.WIDTHS[arch]):
                out[start:start+len(block),j]=m.module(theta,arch,j,block)
                self.counts['forward_module_calls']+=1;self.counts['forward_unit_examples']+=len(block)*h
        return out
    def compose(self,outputs,arch):
        values=[]
        for route in m.ROUTES[arch]:
            value=outputs[:,route[0]]
            for j in route[1:]:value=value+outputs[:,j]
            values.append(value*m.gain(arch))
        self.counts['composition_additions']+=len(outputs)*sum(len(r)-1 for r in m.ROUTES[arch])
        self.counts['path_examples']+=len(outputs)*len(m.ROUTES[arch])
        return np.column_stack(values)
    def matrix(self,theta,arch):
        return np.array([np.mean((self.compose(self.outputs(theta,arch,z),arch)-y[:,None])**2,axis=0) for z,y in self.probes]).T
    def measure(self,obj,visit,updates,capability,unknown=False,removal=False):
        matrix=self.matrix(obj.theta,obj.arch);servers=[obj.server(s) for s in range(5)]
        row=dict(t=int(obj.e.g['t']),visit=visit,updates=updates,capability=capability,losses=matrix.tolist(),
          servers=servers,served=[float(matrix[servers[s],s]) for s in range(5)],best=matrix.min(axis=0).tolist(),
          historical_routes=obj.e.cap['historical_route'].tolist())
        if unknown:
            pointer=int(obj.e.g['pointers'][0]);server=obj.server(pointer)
            um=np.array([np.mean((self.compose(self.outputs(obj.theta,obj.arch,z),obj.arch)-y[:,None])**2,axis=0) for z,y in self.unknown]).T
            row.update(unknown_status='version_unknown',unknown_certified=False,unknown_server=server,unknown_loss=float(um[server].mean()),
                       unknown_best_fixed_route_loss=float(um.mean(axis=1).min()),unknown_losses=um.tolist())
        if removal:
            for s,(z,y) in enumerate(self.probes):
                if not obj.e.cap[s]['ema_count']:continue
                outputs=self.outputs(obj.theta,obj.arch,z);paths=self.compose(outputs,obj.arch)
                for kind,r in [('served',servers[s]),('historical',int(obj.e.cap[s]['historical_route']))]:
                    if r<0:continue
                    full=float(np.mean((paths[:,r]-y)**2))
                    for j in m.ROUTES[obj.arch][r]:
                        reduced=paths[:,r]-m.gain(obj.arch)*outputs[:,j]
                        loss=float(np.mean((reduced-y)**2));self.counts['removal_path_examples']+=len(y)
                        self.removals.append(dict(t=row['t'],visit=visit,capability=s,kind=kind,route=r,module=j,full_loss=full,
                          removed_loss=loss,removal_cost=loss-full,useful=bool(loss-full>max(.01,.1*full))))
        return row
    def probe_gradient(self,theta,arch,z,y,r,active):
        # Observer-only full-batch gradients. These arrays never reach learning.
        self.counts['gradient_forward_unit_examples']+=len(y)*sum(m.WIDTHS[arch][j] for j in m.ROUTES[arch][r])
        self.counts['gradient_backward_unit_examples']+=len(y)*sum(m.WIDTHS[arch][j] for j in active if j in m.ROUTES[arch][r])
        self.counts['gradient_calls']+=1
        return m.gradient(theta,arch,z,y,r,active)
    def update(self,obj,rec,z,y,geometry):
        before,g,raw,update,memory=geometry;t=rec['t']-1;s=rec['capability'];r=rec['winner'];active=m.ROUTES[obj.arch][r]
        applied=m.expand(update,obj.arch,active);np.testing.assert_allclose(obj.theta,before-.03*applied,atol=1e-14,rtol=0)
        rows,kk=obj.sample(r,s,t);ids=sorted(set(kk.tolist()))
        if obj.rule=='agem':
            assert rows['id'].tolist()==rec['sample_ids'] and kk.tolist()==rec['sample_capabilities']
        H={k:self.probe_gradient(before,obj.arch,rows[kk==k]['z'],rows[kk==k]['y'],int(obj.e.cap[k]['historical_route']),active) for k in ids}
        sampled_mean=None if not len(rows) else sum(len(rows[kk==k])/len(rows)*H[k] for k in ids)
        if memory is not None:np.testing.assert_allclose(memory,sampled_mean,atol=1e-11,rtol=1e-11)
        self.geometry.append(dict(before_theta=before,g=m.expand(g,obj.arch,active),raw=m.expand(raw,obj.arch,active),applied=applied,
                             memory=np.zeros(448) if memory is None else m.expand(memory,obj.arch,active)))
        self.states.append(dict(t=t,capability=s,route=r,active_modules=list(active),hypothetical_sample_size=len(rows),
          actual_sample_size=len(rec['sample_ids']),aggregate_dot=None if memory is None else float(memory@update),
          retained_energy=float(raw@raw/(g@g)) if g@g>0 else None,projected=rec['projected'],clipped=rec['clipped']))
        for k,(pz,py) in enumerate(self.probes):
            if k==s or not obj.e.cap[k]['ema_count']:continue
            historical=int(obj.e.cap[k]['historical_route'])
            if historical<0:continue
            bo=self.outputs(before,obj.arch,pz);ao=self.outputs(obj.theta,obj.arch,pz)
            bp=self.compose(bo,obj.arch);ap=self.compose(ao,obj.arch)
            bl=np.mean((bp-py[:,None])**2,axis=0);al=np.mean((ap-py[:,None])**2,axis=0)
            q=self.probe_gradient(before,obj.arch,pz,py,historical,active)
            h=H.get(k);subset=rows[kk==k];sample_delta=None
            if h is not None:
                pp=m.path(before,obj.arch,subset['z'],historical);pa=m.path(obj.theta,obj.arch,subset['z'],historical)
                sample_delta=float(np.mean((pa-subset['y'])**2)-np.mean((pp-subset['y'])**2))
                self.counts['sample_diagnostic_forward_unit_examples']+=2*len(subset)*sum(m.WIDTHS[obj.arch][j] for j in m.ROUTES[obj.arch][historical])
            delta=float(al[historical]-bl[historical]);block_changes=[]
            if obj.arch in ('C','D'):
                for j in active:
                    value=bp[:,historical].copy()
                    if j in m.ROUTES[obj.arch][historical]:value+=m.gain(obj.arch)*(ao[:,j]-bo[:,j])
                    block_changes.append(float(np.mean((value-py)**2)-bl[historical]))
                    self.counts['frozen_hybrid_path_examples']+=len(py)
            oldserver=obj.server(k,index=t);newserver=obj.server(k,index=t+1)
            tolerance=lambda x:1e-10*max(1.,float(np.linalg.norm(x)*np.linalg.norm(update)))
            self.capabilities.append(dict(t=t,active_capability=s,capability=k,historical_route=historical,learning_route=r,
                overlap_modules=[j for j in active if j in m.ROUTES[obj.arch][historical]],sample_count=len(subset),
                replay_used=bool(len(subset) and obj.rule=='agem'),history_norm=None if h is None else float(np.linalg.norm(h)),
                sample_dot_before=None if h is None else float(h@g),sample_dot_after=None if h is None else float(h@update),
                sampled_conflict=None if h is None else bool(h@update < -tolerance(h)),
                probe_norm=float(np.linalg.norm(q)),probe_dot=float(q@update),probe_conflict=bool(q@update < -tolerance(q)),
                sampled_finite_change=sample_delta,historical_before=float(bl[historical]),historical_change=delta,
                positive_damage=max(0.,delta),positive_transfer=max(0.,-delta),
                population_before=float(bl.min()),population_change=float(al.min()-bl.min()),
                served_before=float(bl[oldserver]),served_after=float(al[newserver]),
                retrieval_gap_before=float(bl[oldserver]-bl.min()),retrieval_gap_after=float(al[newserver]-al.min()),
                historical_is_best=bool(bl[historical]==bl.min()),ema_age=t-int(obj.e.cap[k]['ema_time']),
                block_changes=block_changes,block_ids=list(active),interaction=None if not block_changes else delta-sum(block_changes)))
