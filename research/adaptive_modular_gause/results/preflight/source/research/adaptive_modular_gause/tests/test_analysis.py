import numpy as np
from research.adaptive_modular_gause.experiments.analyze import interval, holm, environment_summaries, contrasts
from research.adaptive_modular_gause.experiments.stage2_protection import PLAN, select_environments, e


def test_holm_monotone_and_n6_contract():
    values=[{'p':.03},{'p':.001},{'p':.02}]
    holm(values)
    np.testing.assert_allclose([v['p_holm'] for v in values],[.04,.003,.04])
    result=interval([-.1]*6)
    assert result['ci_high']<0 and abs(result['mean']+.1)<1e-12


def test_metadata_selection_is_balanced_and_fresh():
    selection=select_environments()
    assert len(selection['environments'])==6
    assert sorted(e['group'] for e in selection['environments'])==['0011','0011','0101','0101','0110','0110']
    assert all(26001<=e['seed']<=26100 for e in selection['inspected'])


def test_paired_units_and_interaction_not_overall_win():
    rows=[]
    for env in range(6):
        for condition in PLAN['conditions']:
            for system in e.SYSTEMS:
                for rule in e.RULES:
                    for init in (1,2):
                        mse=(.4 if rule=='sgd' else .3) if system=='original' else (.2 if rule=='sgd' else .15)
                        metrics=dict(mse_primary=mse,**{key:1. for key in PLAN['protected_metrics']})
                        rows.append(dict(identity=dict(condition=condition,environment=dict(seed=env,group=['0011','0101','0110'][env//2]),
                                                       system=system,rule=rule,initialization=init),metrics=metrics))
    envs=environment_summaries(rows)
    assert len(envs)==144
    comparisons,effects,guards,interactions=contrasts(envs)
    assert len(comparisons)==54 and len(effects)==324 and len(guards)==1944 and len(interactions)==8
    item=next(r for r in comparisons if r['comparison']=='original+replay vs matching+replay')
    assert item['mean']>0 and not item['strong_prediction_benefit']
    interaction=next(r for r in interactions if r['system']=='original')
    np.testing.assert_allclose(interaction['mean'],-.05)
