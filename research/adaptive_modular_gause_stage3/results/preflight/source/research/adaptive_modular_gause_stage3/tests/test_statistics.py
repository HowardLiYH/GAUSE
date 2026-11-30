import numpy as np
from research.adaptive_modular_gause_stage3.analyze import contrasts,interval,PAIRS
from research.adaptive_modular_gause_stage3.study import PLAN,select_environments,e


def test_fresh_metadata_balance():
    selection=select_environments()
    assert len(selection['environments'])==12
    assert all(sum(v['group']==g for v in selection['environments'])==4 for g in ['0011','0101','0110'])


def test_locked_contrast_family_and_interaction_distinction():
    rows=[]
    for env in range(12):
        for condition in PLAN['conditions']:
            for system in e.POLICIES:
                for rule in e.RULES:
                    mse=.4 if system.startswith('gated') else .2
                    if system.endswith('persistent'):mse-=.05 if rule=='sgd' else .1
                    rows.append(dict(environment=env,group=['0011','0101','0110'][env//4],condition=condition,
                        system=system,rule=rule,mse_primary=mse,**{k:1. for k in PLAN['protected_metrics']}))
    comparisons,effects,guards,interactions=contrasts(rows)
    assert (len(comparisons),len(effects),len(guards),len(interactions))==(16,192,1152,4)
    assert all(r['mean']>0 for r in comparisons if r['contrast']=='C')
    np.testing.assert_allclose([r['mean'] for r in interactions],-.05)
    assert all(r['p_holm']<=1 for r in comparisons)
