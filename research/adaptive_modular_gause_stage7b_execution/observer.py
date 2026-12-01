"""Read-only full-path probes, gradient diagnostics and frozen/module-removal ablations."""
from collections import Counter
import numpy as np
from . import model as m

class Observer:
    def __init__(self,probes,unknown,means=None):
        self.probes=probes;self.unknown=unknown;self.means=means;self.counts=Counter()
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
        if arch=='G':return np.array([np.mean((self.routed_full(theta,z)['paths']-y[:,None])**2,axis=0) for z,y in self.probes]).T
        return np.array([np.mean((self.compose(self.outputs(theta,arch,z),arch)-y[:,None])**2,axis=0) for z,y in self.probes]).T
    def measure(self,obj,visit,updates,capability,unknown=False,removal=False):
        if obj.arch=='G':return self.measure_routed(obj,visit,updates,capability,unknown,removal)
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
        if obj.arch=='G':return self.update_routed(obj,rec,z,y,geometry)
        before,g,raw,update,memory=geometry;t=rec['t']-1;s=rec['capability'];r=rec['winner'];active=m.ROUTES[obj.arch][r]
        applied=m.expand(update,obj.arch,active);np.testing.assert_allclose(obj.theta,before-.03*applied,atol=1e-14,rtol=0)
        rows,kk=obj.sample(r,s,t);ids=sorted(set(kk.tolist()))
        if obj.rule=='agem':
            assert rows['id'].tolist()==rec['sample_ids'] and kk.tolist()==rec['sample_capabilities']
        H={k:self.probe_gradient(before,obj.arch,rows[kk==k]['z'],rows[kk==k]['y'],int(obj.e.cap[k]['historical_route']),active) for k in ids}
        sampled_mean=None if not len(rows) else sum(len(rows[kk==k])/len(rows)*H[k] for k in ids)
        if memory is not None:np.testing.assert_allclose(memory,sampled_mean,atol=1e-11,rtol=1e-11)
        self.geometry.append(dict(before_theta=before,g=m.expand(g,obj.arch,active),raw=m.expand(raw,obj.arch,active),applied=applied,
                             memory=np.zeros(m.PARAMETERS[obj.arch]) if memory is None else m.expand(memory,obj.arch,active)))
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
            if obj.arch in ('C','D','H'):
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

    def routed_full(self,theta,z):
        outputs=self.outputs(theta,'G',z);scores=m.logits(theta,z,self.counts,'gate_')
        members=m.select_pair(scores,self.counts,'gate_');p=m.pair_softmax(scores,members,self.counts,'gate_')
        pred=self.weighted(outputs,members,p)
        paths=m.clamped_paths(theta,z,outputs=outputs,scores=scores,work=self.counts,prefix='clamped_')
        uniform=m.clamped_paths(theta,z,outputs=outputs,unweighted=True)
        self.counts['unweighted_pair_examples']+=6*len(z)
        return dict(outputs=outputs,scores=scores,members=members,p=p,pred=pred,paths=paths,unweighted=uniform,
                    routes=m.PAIR_IDS[members[:,0],members[:,1]])

    def weighted(self,outputs,members,p):
        values=np.take_along_axis(outputs,members,axis=1);self.counts['dynamic_weighted_examples']+=len(outputs)
        return 2*(p[:,0]*values[:,0]+p[:,1]*values[:,1])

    def measure_routed(self,obj,visit,updates,capability,unknown,removal):
        matrices=[];uniform=[];served=[];routing=[]
        for s,(z,y) in enumerate(self.probes):
            b=self.routed_full(obj.theta,z);losses=np.mean((b['paths']-y[:,None])**2,axis=0)
            matrices.append(losses);uniform.append(np.mean((b['unweighted']-y[:,None])**2,axis=0));served.append(float(np.mean((b['pred']-y)**2)))
            mu=self.means[s];clean=(b['paths']-mu[:,None])**2;noisy=(b['paths']-y[:,None])**2
            record=dict(capability=s,route_counts=np.bincount(b['routes'],minlength=6).tolist(),
                module_counts=np.bincount(b['members'].ravel(),minlength=4).tolist(),
                probability_entropy=float(np.mean(-np.sum(b['p']*np.log(np.maximum(b['p'],np.finfo(float).tiny)),axis=1))),
                mean_target_served=float(np.mean((b['pred']-mu)**2)),mean_target_fixed=float(clean.mean(axis=0).min()),
                mean_target_input_oracle=float(clean.min(axis=1).mean()),noisy_input_oracle=float(noisy.min(axis=1).mean()),
                noise_selection_excess=float(np.mean(clean[np.arange(len(y)),np.argmin(noisy,axis=1)])-clean.min(axis=1).mean()),
                sign_bins=[dict(feature=j,nonnegative=positive,n=int(((z[:,j]>=0)==positive).sum()),
                    routes=np.bincount(b['routes'][(z[:,j]>=0)==positive],minlength=6).tolist()) for j in range(7) for positive in (False,True)])
            routing.append(record)
            if removal and obj.e.cap[s]['ema_count']:
                for j in range(4):
                    selected=(b['members']==j);contribution=2*np.sum(np.where(selected,b['p'],0),axis=1)*b['outputs'][:,j]
                    reduced=b['pred']-contribution;full=served[-1];cost=float(np.mean((reduced-y)**2)-full)
                    self.counts['removal_path_examples']+=len(y)
                    self.removals.append(dict(t=int(obj.e.g['t']),visit=visit,capability=s,kind='served',route=None,module=j,full_loss=full,
                        removed_loss=full+cost,removal_cost=cost,useful=cost>max(.01,.1*full),selected_examples=int(selected.sum())))
                self.recorded_removal(obj,visit,s)
        matrix=np.array(matrices).T
        row=dict(t=int(obj.e.g['t']),visit=visit,updates=updates,capability=capability,losses=matrix.tolist(),servers=[None]*5,
            served=served,best=matrix.min(axis=0).tolist(),unweighted_losses=np.array(uniform).T.tolist(),
            historical_routes=[-1]*5,historical_policy='per-example-record/current-function',routing=routing)
        if unknown:
            values=[];fixed=[]
            for z,y in self.unknown:
                b=self.routed_full(obj.theta,z);values.append(float(np.mean((b['pred']-y)**2)));fixed.append(np.mean((b['paths']-y[:,None])**2,axis=0))
            row.update(unknown_status='version_unknown',unknown_certified=False,unknown_server=None,unknown_loss=float(np.mean(values)),
                unknown_best_fixed_route_loss=float(np.mean(fixed,axis=0).min()),unknown_losses=np.array(fixed).T.tolist())
        return row

    def recorded_values(self,obj,s,theta):
        n=int(obj.e.cap[s]['count'][0]);rows=obj.e.replay[s,:n]
        routes=obj.e.cap[s]['replay_recorded_route'][:n].astype(int);members=np.array(m.ROUTES['G'])[routes]
        probabilities=np.array([obj.e.recorded_probability(s,j) for j in range(n)])
        p=np.column_stack([probabilities,1-probabilities]);outputs=self.outputs(theta,'G',rows['z'])
        return rows,members,p,outputs,self.weighted(outputs,members,p)

    def recorded_removal(self,obj,visit,s):
        if not obj.e.cap[s]['count'][0]:return
        rows,members,p,outputs,pred=self.recorded_values(obj,s,obj.theta);full=float(np.mean((pred-rows['y'])**2))
        for j in range(4):
            reduced=pred-2*np.sum(np.where(members==j,p,0),axis=1)*outputs[:,j];cost=float(np.mean((reduced-rows['y'])**2)-full)
            self.counts['recorded_replay_removal_examples']+=len(rows)
            self.removals.append(dict(t=int(obj.e.g['t']),visit=visit,capability=s,kind='recorded_replay',route=None,module=j,full_loss=full,
                removed_loss=full+cost,removal_cost=cost,useful=cost>max(.01,.1*full),selected_examples=int((members==j).sum()),examples=len(rows)))

    def update_routed(self,obj,rec,z,y,geometry):
        before,g,raw,update,memory=geometry;t=rec['t']-1;s=rec['capability'];active=tuple(rec['active_modules'])
        np.testing.assert_allclose(obj.theta,before-.03*update,atol=1e-14,rtol=0)
        rows,kk=obj.sample(None,s,t);ids=sorted(set(kk.tolist()))
        if obj.rule=='agem':assert rows['id'].tolist()==rec['sample_ids'] and kk.tolist()==rec['sample_capabilities']
        H={k:m.routed_gradient(before,rows[kk==k]['z'],rows[kk==k]['y'],active=active,work=self.counts,prefix='sample_gradient_') for k in ids}
        sampled=None if not len(rows) else sum(len(rows[kk==k])/len(rows)*H[k] for k in ids)
        if memory is not None:np.testing.assert_allclose(memory,sampled,atol=1e-11,rtol=1e-11)
        self.geometry.append(dict(before_theta=before,g=g,raw=raw,applied=update,memory=np.zeros(444) if memory is None else memory))
        self.states.append(dict(t=t,capability=s,route=rec['winner'],active_modules=list(active),router_eligible=True,hypothetical_sample_size=len(rows),
            actual_sample_size=len(rec['sample_ids']),aggregate_dot=None if memory is None else float(memory@update),
            retained_energy=float(raw@raw/(g@g)) if g@g>0 else None,projected=rec['projected'],clipped=rec['clipped']))
        for k,(pz,py) in enumerate(self.probes):
            if k==s or not obj.e.cap[k]['ema_count'] or not obj.e.cap[k]['historical_finalized_round']:continue
            bp=self.routed_full(before,pz);ap=self.routed_full(obj.theta,pz)
            bl=float(np.mean((bp['pred']-py)**2));al=float(np.mean((ap['pred']-py)**2));delta=al-bl
            q=m.routed_gradient(before,pz,py,active=active,work=self.counts,prefix='probe_gradient_')
            expert_pred=self.weighted(ap['outputs'],bp['members'],bp['p']);gate_pred=self.weighted(bp['outputs'],ap['members'],ap['p'])
            reweight_p=m.pair_softmax(ap['scores'],bp['members'],self.counts,'frozen_')
            reweight_pred=self.weighted(bp['outputs'],bp['members'],reweight_p)
            expert_change=float(np.mean((expert_pred-py)**2)-bl);gate_change=float(np.mean((gate_pred-py)**2)-bl)
            reweight_change=float(np.mean((reweight_pred-py)**2)-bl)
            flip=np.any(bp['members']!=ap['members'],axis=1)
            sorted_scores=np.sort(bp['scores'],axis=1);margins=sorted_scores[:,2]-sorted_scores[:,1]
            max_change=np.max(np.abs(ap['scores']-bp['scores']),axis=1);stable=margins>2*max_change+1e-12
            assert not np.any(flip&stable)
            self.counts['margin_evaluation_examples']+=len(py)
            pdense=np.zeros((len(py),4));adense=np.zeros_like(pdense)
            np.put_along_axis(pdense,bp['members'],bp['p'],axis=1);np.put_along_axis(adense,ap['members'],ap['p'],axis=1)
            h=H.get(k);subset=rows[kk==k];sample_delta=None;sample_flips=None
            if h is not None:
                sg=m.route(before,subset['z'],work=self.counts,prefix='replay_check_');ag=m.route(obj.theta,subset['z'],work=self.counts,prefix='replay_check_')
                pp=m.routed(before,subset['z'],gate=sg,work=self.counts,prefix='replay_check_');pa=m.routed(obj.theta,subset['z'],gate=ag,work=self.counts,prefix='replay_check_')
                sample_delta=float(np.mean((pa-subset['y'])**2)-np.mean((pp-subset['y'])**2));sample_flips=float(np.mean(sg[3]!=ag[3]))
            rrows,rmembers,rp,_,recorded_before=self.recorded_values(obj,k,before)
            _,_,_,_,recorded_after=self.recorded_values(obj,k,obj.theta)
            current=m.route(obj.theta,rrows['z'],work=self.counts,prefix='recorded_drift_')
            current_pred=m.routed(obj.theta,rrows['z'],gate=current,work=self.counts,prefix='recorded_drift_')
            recorded_loss=float(np.mean((recorded_after-rrows['y'])**2));current_replay=float(np.mean((current_pred-rrows['y'])**2))
            tol=lambda x:1e-10*max(1.,float(np.linalg.norm(x)*np.linalg.norm(update)))
            old_best=float(np.min(np.mean((bp['paths']-py[:,None])**2,axis=0)));new_best=float(np.min(np.mean((ap['paths']-py[:,None])**2,axis=0)))
            self.capabilities.append(dict(t=t,active_capability=s,capability=k,historical_route=None,learning_route=rec['winner'],
                overlap_modules=sorted(set(bp['members'].ravel().tolist())&set(active)),router_overlap=True,sample_count=len(subset),replay_used=bool(len(subset) and obj.rule=='agem'),
                history_norm=None if h is None else float(np.linalg.norm(h)),sample_dot_before=None if h is None else float(h@g),sample_dot_after=None if h is None else float(h@update),
                sampled_conflict=None if h is None else bool(h@update < -tol(h)),probe_norm=float(np.linalg.norm(q)),probe_dot=float(q@update),probe_conflict=bool(q@update < -tol(q)),
                sampled_finite_change=sample_delta,sampled_route_flip_fraction=sample_flips,historical_before=bl,historical_change=delta,
                positive_damage=max(0.,delta),positive_transfer=max(0.,-delta),population_before=old_best,population_change=new_best-old_best,
                served_before=bl,served_after=al,retrieval_gap_before=bl-old_best,retrieval_gap_after=al-new_best,
                gap_semantics='signed dynamic-minus-best-fixed',historical_is_best=None,ema_age=t-int(obj.e.cap[k]['ema_time']),
                block_changes=[expert_change,gate_change],block_ids=['experts','router'],interaction=delta-expert_change-gate_change,
                expert_only_change=expert_change,gate_only_change=gate_change,frozen_old_route_and_weights_expert_change=expert_change,
                smooth_reweight_change=reweight_change,membership_change_effect=gate_change-reweight_change,
                route_flip_fraction=float(flip.mean()),mean_logit_margin=float(margins.mean()),minimum_logit_margin=float(margins.min()),
                sufficient_stable_fraction=float(stable.mean()),mean_probability_l1_change=float(np.mean(np.sum(np.abs(adense-pdense),axis=1))),
                recorded_replay_loss=recorded_loss,current_replay_loss=current_replay,recorded_replay_change=float(np.mean((recorded_after-rrows['y'])**2)-np.mean((recorded_before-rrows['y'])**2)),
                recorded_current_route_disagreement=float(np.mean(np.any(rmembers!=current[1],axis=1))),
                recorded_mean_age=float(np.mean(t-(rrows['id']//64).astype(int))),
                recorded_probability_discrepancy_same_pair=None if not np.any(np.all(rmembers==current[1],axis=1)) else float(np.mean(np.abs(rp[np.all(rmembers==current[1],axis=1),0]-current[2][np.all(rmembers==current[1],axis=1),0])))))
