"""Verify the derivation and decompose saved first-B decisions without new fits."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from research.neural_pilot import core as n

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/quality_gate/results/mathematics'


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    random=np.random.default_rng(20261130); cases=0
    for R in (2,3,4,8,16):
        for _ in range(1000):
            alpha=random.dirichlet(np.ones(R),size=2);q=random.random(2);lam=2*random.random()
            a=alpha[:,1];m=alpha.max(axis=1)
            direct=q+lam*a-lam*(m-a)
            G=m[0]-m[1]+2*(a[1]-a[0])
            np.testing.assert_allclose(direct[0]-direct[1],q[0]-q[1]-lam*G,atol=2e-15)
            eps=1-alpha[0,0];zeta=np.max(np.abs(alpha[1]-1/R))
            assert G>=1+1/R-3*(eps+zeta)-1e-14
            cases+=1
        threshold=R/(R+1)
        assert np.isclose(1-threshold*(1+1/R),0)
        assert 1-(threshold+.01)*(1+1/R)<0
        # With a strictly positive unused quality, the threshold already excludes.
        assert (1-.001)-threshold*(1+1/R)<0
    # Check exact transformed-loss regret bound at eligible endpoint.
    for qstar in np.linspace(.06,1,100):
        q=qstar-.05;L=1.01
        np.testing.assert_allclose(L*(1/q-1)-L*(1/qstar-1),L*.05/(qstar*(qstar-.05)),rtol=1e-12)
    old=ROOT/'research/assignment_followup/results/reporting'
    records=[json.loads(line) for line in (old/'runs.jsonl').read_text().splitlines()]
    rows=[]
    for record in records:
        identity=record['identity']
        if identity['arm']!='gause' or identity['condition']!='unchanged':continue
        path=old/'runs'/record['run_id']/'trace.npz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['file_hashes']['trace.npz']
        with np.load(path,allow_pickle=False) as trace:
            alpha=np.exp(trace['loga'][99]);q=1/(1+trace['all_loss'][100]/1.01)
            specialist=int(trace['winner_id'][99]);unused=1-specialist
            a=alpha[:,1];m=alpha.max(axis=1);lam=1.5
            scores={'competence':q,'bonus_only':q+lam*a,'penalty_only':q-lam*(m-a),
                    'original':q+lam*a-lam*(m-a)}
            u=n.rng(identity['initialization_seed'],251).random(900)[100]
            choices={name:int(n.choose(score,[0,1],u,True)) for name,score in scores.items()}
            assert choices['original']==int(trace['winner_id'][100])
            np.testing.assert_array_equal(scores['original'],trace['scores'][100])
            eligible=np.flatnonzero(q>=q.max()-.05)
            choices['gated']=int(eligible[n.choose(scores['original'][eligible],eligible,u,True)])
            G=m[specialist]-m[unused]+2*(a[unused]-a[specialist])
            row={'environment_seed':identity['environment_seed'],'initialization_seed':identity['initialization_seed'],
                 'group':identity['group'],'same_family_A_B':int(record['family'][0]==record['family'][1]),
                 'specialist':specialist,'unused':unused,'specialist_quality':q[specialist],'unused_quality':q[unused],
                 'quality_advantage':q[specialist]-q[unused],'bonus_disadvantage':lam*(a[unused]-a[specialist]),
                 'penalty_disadvantage':lam*((m[specialist]-a[specialist])-(m[unused]-a[unused])),
                 'total_affinity_disadvantage':lam*G,'finite_mse_structural_exclusion':bool(lam*G>=1),
                 **{name+'_winner':winner for name,winner in choices.items()}}
            for name,score in scores.items():
                row[name+'_specialist_score']=float(score[specialist]);row[name+'_unused_score']=float(score[unused])
            rows.append(row)
    assert len(rows)==12
    with (OUT/'saved_first_B_decomposition.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
    related=[r for r in rows if r['same_family_A_B']]
    summary={'verified_random_nonsaturated_identities':cases,'transformed_loss_bound_checks':100,
             'saved_states':len(rows),'related_task_states':len(related),
             'related_states_selecting_A_specialist':{name:sum(r[name+'_winner']==r['specialist'] for r in related)
                                                    for name in ('competence','bonus_only','penalty_only','original','gated')},
             'states_with_structural_original_exclusion':sum(r['finite_mse_structural_exclusion'] for r in rows),
             'full_training_runs':0,'passed':True}
    (OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
