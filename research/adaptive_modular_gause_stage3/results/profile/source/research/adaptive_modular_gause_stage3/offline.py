"""Read-only Stage 2 diagnostics; no new optimization or simulated trajectories."""
import json
import numpy as np
from research.assignment_followup.core import load_checkpoint
from .study import ROOT, BASE, PLAN, save, e
from .analyze import write_csv


def corr(x,y):
    return float(np.corrcoef(x,y)[0,1]) if len(x)>2 and np.std(x)>0 and np.std(y)>0 else None


def main():
    source=ROOT/'research/adaptive_modular_gause/results'
    runs=[json.loads(v) for v in (source/'reporting/runs.jsonl').read_text().splitlines()]
    out=BASE/'offline_stage2';replay=[];phase_rows=[];ownership=[];streams={}
    for row in runs:
        state,tr,events,_=load_checkpoint(source/'reporting/runs'/row['run_id']/'checkpoint.npz')
        i=row['identity'];env=i['environment']['seed'];condition=i['condition']
        common=dict(environment=env,condition=condition,system=i['system'],rule=i['rule'],initialization=i['initialization'])
        observed=tr['observer_valid'].astype(bool);valid=observed&tr['history_used'].astype(bool)
        if i['rule']=='replay':
            g2=tr['grad_norm'][valid]**2;m2=tr['memory_norm'][valid]**2;dot=tr['gradient_dot'][valid]
            reconstructed=.25*g2+.25*m2+.5*dot
            np.testing.assert_allclose(reconstructed,tr['direction_norm'][valid]**2,rtol=1e-10,atol=1e-12)
            sacrifice=tr['current_loss_after'][valid]-tr['unrestricted_current_after'][valid]
            replay.append(dict(common,observations=int(valid.sum()),mean_current_sacrifice=float(sacrifice.mean()),
                mean_current_weight_energy_term=float((.25*g2).mean()),mean_memory_energy_term=float((.25*m2).mean()),
                mean_cross_energy_term=float((.5*dot).mean()),corr_sacrifice_current_gradient_squared=corr(sacrifice,g2),
                corr_sacrifice_gradient_dot=corr(sacrifice,dot),causal_weighting_effect_identified=False))
        dormant=e.n.dormant_mask(np.repeat(e.n.SCHEDULE,100))
        for phase in (1,2,3):
            obs=observed&(tr['phase']==phase);mask=obs[:,None]&dormant
            if not obs.any():continue
            phase_rows.append(dict(common,phase=phase,observed_updates=int(obs.sum()),inactive_task_observations=int(mask.sum()),
                served_damage=float(np.maximum(tr['served_delta'][mask],0).sum()),
                capability_damage=float(np.maximum(tr['capability_delta'][mask],0).sum()),
                capability_transfer=float(np.maximum(-tr['capability_delta'][mask],0).sum())))
        if i['system']=='monolith':continue
        if (env,condition) not in streams:streams[env,condition]=e.n.Stream(env,condition=='changed',e.CFG)
        stream=streams[env,condition]
        for event in events:
            if event['t']<400:continue
            matrix=np.array(event['matrix'])
            for task,target in enumerate(event['targets']):
                if task==event['regime'] or event['protection'][task]<0:continue
                values=matrix[:,target];zero=float(np.mean(stream.ey[target]**2));owner=event['identities'].index(event['protection'][task])
                close=float(np.ptp(values))/zero<=.05
                record=dict(common,t=event['t'],block=event['block'],updates=event['updates'],task=task,
                    zero_predictor_error=zero,first_error=float(values[0]),second_error=float(values[1]),
                    normalized_gap=float(np.ptp(values)/zero),apparently_redundant=bool(close),
                    owner_is_best=bool(values[owner]<=values.min()+1e-12),owner_excess=float(values[owner]-values.min()))
                for fraction in PLAN['offline_stage2']['competence_fractions']:
                    record[f'both_competent_{fraction}']=bool(np.all(values<=fraction*zero))
                ownership.append(record)
    grouped={}
    for row in runs:
        i=row['identity'];key=(i['condition'],i['environment']['seed'],i['system'],i['rule'])
        grouped.setdefault(key,[]).append(row['metrics'])
    paired=[]
    for (condition,env,system,rule),items in grouped.items():
        if rule=='sgd':continue
        base=grouped[condition,env,system,'sgd']
        for metric in ['A_after_B','zero_shot_unchanged','dormant_after_A']:
            served=np.mean([r[metric] for r in items])-np.mean([r[metric] for r in base])
            best=np.mean([r[metric+'_best'] for r in items])-np.mean([r[metric+'_best'] for r in base])
            paired.append(dict(condition=condition,environment=env,system=system,rule=rule,endpoint=metric,
                served_change=float(served),capability_change=float(best),improved_capability_worse_serving=bool(best<0 and served>0)))
    for name,rows in [('replay_geometry',replay),('phase_interference',phase_rows),('capability_ownership',ownership),('paired_retention',paired)]:write_csv(out/(name+'.csv'),rows)
    # Summaries are descriptive. Checkpoint/task rows are not independent samples.
    close=[r for r in ownership if r['apparently_redundant']]
    summary=dict(no_new_training=True,source_runs=288,replay_geometry_verified=True,
        causal_replay_weight_effect_identified=False,paired_retention_cases=len(paired),
        improved_capability_worse_serving_cases=sum(r['improved_capability_worse_serving'] for r in paired),
        observed_inactive_capability_records=len(ownership),apparent_redundancy_records=len(close),
        pooled_owner_best_fraction=float(np.mean([r['owner_is_best'] for r in ownership])),
        both_competent_given_apparent_redundancy={str(f):float(np.mean([r[f'both_competent_{f}'] for r in close])) if close else None for f in [.25,.5,.75]},
        checkpoint_rows_independent=False,thresholds=PLAN['offline_stage2'])
    save(out/'summary.json',summary);print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
