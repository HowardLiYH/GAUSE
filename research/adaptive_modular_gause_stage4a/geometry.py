"""Same-state gradient diagnostics. Never construct or commit updated parameters."""
from .common import np,old,MASK,reconstruct_memory,reliable_server,past
from research.adaptive_modular_gause.core.update_rules import direction,clip
from research.adaptive_modular_gause.core.memory import sample


def projected(g,m):return clip(direction(g,m,'agem')[0],old.CFG.clip_norm)[0]


def inspect_snapshot(stream,trace,event,tape,capacity=32):
    t=event['t'];assert 100<=t<900
    theta=np.asarray(event['theta']);theta.flags.writeable=False
    original=theta.tobytes();ids=event['identities'];task=int(stream.regimes[t])
    winner=ids.index(int(trace['winner_id'][t]));other=1-winner
    memory=reconstruct_memory(stream,t,capacity);owners=trace['protection_map'][t]
    eligible=[r for r in range(4) if r!=task and owners[r]==ids[winner] and memory['memory_size'][r]>0]
    receiver_tasks=[r for r in range(4) if r!=task and owners[r]==ids[other] and memory['memory_size'][r]>0]
    work=dict(gradient_calls=0,gradient_examples=0)
    def grad(i,z,y):
        work['gradient_calls']+=1;work['gradient_examples']+=len(y)
        return old.n.gradient(theta[i],z,y,MASK)
    def historical(i,tasks):
        z,y,_,_=sample(memory,tasks,tape['replay_priority'][t],tape['replay_task_order'][t])
        return grad(i,z,y) if len(y) else None
    g=grad(winner,stream.z[t],stream.y[t]);m=historical(winner,eligible)
    if capacity==32:
        np.testing.assert_allclose(np.linalg.norm(g),trace['grad_norm'][t],rtol=1e-9,atol=1e-11)
        if trace['gradient_pair_valid'][t]:
            assert m is not None
            np.testing.assert_allclose([np.linalg.norm(m),g@m],[trace['memory_norm'][t],trace['gradient_dot'][t]],rtol=1e-8,atol=1e-10)
    full=projected(g,m);g2=float(g@g)
    base_cost=float((g@clip(g,old.CFG.clip_norm)[0]-g@full)/g2) if g2 else 0.
    task_g={r:grad(winner,*past(stream,t,r,capacity)[:2]) for r in eligible}
    if eligible:
        receiver_g=grad(other,stream.z[t],stream.y[t]);receiver_m=historical(other,receiver_tasks)
        receiver_base=projected(receiver_g,receiver_m);recv2=float(receiver_g@receiver_g)
    out=[]
    for released in eligible:
        rest=[r for r in eligible if r!=released];after=projected(g,historical(winner,rest))
        gain=float(g@(after-full)/g2) if g2 else 0.
        individual_dot=float(g@task_g[released]);remaining=[float(after@task_g[r]) for r in rest]
        # A task-mean calculation separates changing task sets from resampling.
        full_mean=np.mean(list(task_g.values()),axis=0)
        reduced_mean=np.mean([task_g[r] for r in rest],axis=0) if rest else None
        deterministic_gain=float(g@(projected(g,reduced_mean)-projected(g,full_mean))/g2) if g2 else 0.
        recv_after=projected(receiver_g,historical(other,receiver_tasks+[released]))
        recv_cost=float(receiver_g@(receiver_base-recv_after)/recv2) if recv2 else 0.
        out.append(dict(task=released,incumbent=ids[winner],receiver=ids[other],current_task=task,
            capacity=capacity,obligations_before=len(eligible),individual_gradient_conflict=individual_dot<0,
            aggregate_projection_cost=base_cost,release_descent_gain=gain,meaningful_release=gain>=.01,
            fixed_taskmean_release_gain=deterministic_gain,
            remaining_task_conflicts=sum(v<-1e-10 for v in remaining),minimum_remaining_dot=min(remaining) if remaining else None,
            receiving_expert_added_cost=recv_cost,receiving_expert_bottleneck=recv_cost>=.01))
    assert theta.tobytes()==original
    return out,work
