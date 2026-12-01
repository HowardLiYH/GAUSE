"""Retrospective measurements, with no return value read by learning or serving."""
from collections import Counter
import numpy as np
from research.neural_pilot import core as n
from research.adaptive_modular_gause_stage5a.learner import MASK
from research.adaptive_modular_gause_stage6a.projection_diagnostic import project, norm, normalized
from research.adaptive_modular_gause.core.update_rules import direction,clip


def phase(t):
    v=t//100
    return 'common_acquisition' if v==0 else 'initial_BCD' if v<4 else 'A1_acquisition' if v==4 else 'A1_dormant' if v<9 else 'A1_return' if v==9 else 'late_A0_B'


def mse(theta,z,y):return float(np.mean((n.forward(theta,z,MASK)-y)**2))


class Observer:
    def __init__(self,probes):
        self.probes=probes;self.states=[];self.capabilities=[];self.geometry=[];self.counts=Counter()

    def __call__(self,obj,record,before,z,y):
        t=record['t']-1;winner=record['winner'];cap=record['capability'];theta=before[winner]
        g=n.gradient(theta,z,y,MASK);self.counts['current_gradient_calls']+=1;self.counts['current_gradient_examples']+=len(y)
        rows,which=obj.sample(winner,cap,t);ids=sorted(set(which.tolist()))
        if obj.rule in ('agem','gem'):
            assert rows['id'].tolist()==record['sample_ids'] and which.tolist()==record['sample_capabilities']
        H=np.array([n.gradient(theta,rows[which==s]['z'],rows[which==s]['y'],MASK) for s in ids]).reshape(-1,224)
        weights=np.array([np.sum(which==s)/len(rows) for s in ids]);m=None
        self.counts['separate_history_gradient_calls']+=len(ids);self.counts['separate_history_gradient_examples']+=len(rows)
        if len(rows):
            m=n.gradient(theta,rows['z'],rows['y'],MASK)
            assert np.allclose(m,weights@H,rtol=1e-11,atol=1e-12)
            self.counts['aggregate_history_gradient_calls']+=1;self.counts['aggregate_history_gradient_examples']+=len(rows)
        agem,_=direction(g,m,'agem');dual=np.zeros(len(H));info={}
        if obj.rule=='gem':
            raw,info=project(g,H);dual=np.array(info['normalized_dual'])
            self.counts['diagnostic_solver_calls']+=1;self.counts['diagnostic_solver_subsets']+=info['candidates_tested']
        else:raw=g if obj.rule=='sgd' else agem
        v,_,clipped=clip(raw,10.)
        assert clipped==record['clipped'] and np.isclose(norm(raw),record['direction_norm'],atol=1e-11,rtol=1e-11)
        assert np.array_equal(obj.theta[1-winner],before[1-winner])
        assert np.allclose(obj.theta[winner],theta-.03*v,rtol=0,atol=1e-14)
        A,hn,keep=normalized(H);scale=1e-10*max(1.,norm(v));qv=norm(g)
        state=dict(t=t,phase=phase(t),winner=winner,active_capability=cap,sample_size=len(rows),eligible_capabilities=len(ids),
            individual_conflicts_before=int(np.sum(A@g<-1e-10*max(1.,norm(g)))),
            individual_conflicts_after=int(np.sum(A@v<-scale)),
            aggregate_cancellation_any=bool(len(A) and np.any(A@agem<-1e-10*max(1.,norm(agem)))),
            aggregate_dot=0. if m is None or norm(m)==0 else float(m@v/norm(m)),
            retained_energy=float(raw@raw/(g@g)) if qv else None,current_descent=float(g@raw/(g@g)) if qv else None,
            near_zero=bool(norm(raw)<=1e-10*max(1.,qv)),active_constraints=info.get('active_constraints'),clipped=clipped)
        self.states.append(state)
        padded=np.zeros((4,224));padded[:len(H)]=H;capids=np.full(4,-1);capids[:len(ids)]=ids
        self.geometry.append(dict(g=g,H=padded,capabilities=capids,weights=np.pad(weights,(0,4-len(weights))),
            raw=raw,update=v,dual=np.pad(dual,(0,4-len(dual))),before_theta=theta))
        for s in range(5):
            if s==cap or not obj.e.cap[s]['zero_count']:continue
            pz,py=self.probes[s];q=n.gradient(theta,pz,py,MASK)
            losses=np.array([mse(th,pz,py) for th in before]);after=mse(obj.theta[winner],pz,py)
            population=losses.copy();population[winner]=after;qn=norm(q)
            self.counts['probe_gradient_calls']+=1;self.counts['probe_gradient_examples']+=len(py)
            self.counts['probe_forward_only_examples']+=3*len(py)
            sampled=s in ids;subset=rows[which==s];h=H[ids.index(s)] if sampled else None
            hnorm=norm(h) if sampled else 0.;delta=after-losses[winner]
            sample_delta=None
            if sampled:
                sample_before=mse(theta,subset['z'],subset['y'])
                sample_delta=mse(obj.theta[winner],subset['z'],subset['y'])-sample_before
                self.counts['sample_loss_forward_only_examples']+=2*len(subset)
            protector=int(obj.e.cap[s]['protection'])
            self.capabilities.append(dict(t=t,phase=phase(t),active_capability=cap,capability=s,winner=winner,protector=protector,
                eligible=protector==winner,sampled=sampled,actual_replay_used=sampled and obj.rule!='sgd',sample_count=len(subset),
                history_norm=None if not sampled else hnorm,probe_norm=qn,
                h_dot_before=None if not sampled else float(h@g),h_dot_after=None if not sampled else float(h@v),
                h_dot_agem=None if not sampled else float(h@agem),q_dot_after=float(q@v),
                sampled_conflict_before=None if not sampled else bool(hnorm>0 and h@g/hnorm<-1e-10*max(1.,norm(g))),
                sampled_conflict_after=None if not sampled else bool(hnorm>0 and h@v/hnorm<-scale),
                aggregate_cancellation=None if not sampled else bool(hnorm>0 and h@agem/hnorm<-1e-10*max(1.,norm(agem))),
                probe_conflict=bool(qn>0 and q@v/qn<-scale),
                sampled_finite_change=sample_delta,sampled_finite_damage=None if not sampled else bool(sample_delta>1e-10*max(1.,sample_before)),
                probe_before=float(losses[winner]),probe_change=float(delta),probe_finite_damage=bool(delta>1e-10*max(1.,losses[winner])),
                positive_backward_transfer=bool(delta<-1e-10*max(1.,losses[winner])),
                population_before=float(losses.min()),population_change=float(population.min()-losses.min()),
                holder_matches_best=protector==int(losses.argmin()),sample_max_age=None if not sampled else int(t-np.min(subset['id']//64))))
