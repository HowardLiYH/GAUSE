"""Render already-computed summaries; no learner or new observation."""
import json
from .common import ROOT


def main():
    rows = json.loads((ROOT/'analysis/capability_summaries.json').read_text())
    names = ['A0', 'B', 'C', 'D', 'A1']
    phases = ['all', 'initial_BCD', 'A1_acquisition', 'A1_dormant', 'A1_return', 'late_A0_B']
    text = ['# Complete saved-state diagnostic tables', '',
        'Generated from [capability_summaries.json](analysis/capability_summaries.json). Rates are run-conditional fractions, averaged over available initializations within an environment and then environments. They are not pooled ratios. Each cancellation/mismatch value shows the contributing environment count **n**, which can be smaller than twelve. The JSON provides descriptive t intervals and all additional metrics; [environment rows](analysis/environment_capabilities.csv.gz) retain individual outcomes.', '',
        '**Eligible** means the selected expert has the inactive capability’s historical protection obligation. Replay count and cancellation condition on sampled capability states. **Mismatch** conditions on sample-compatible A-GEM directions and measures independent probe-gradient conflict. **Actual damage** measures selected-expert finite-step probe loss increase over all inactive observations, including non-holder updates; it is not population forgetting. For SGD source states, sampling and A-GEM/GEM projections are hypothetical diagnostics; actual damage still uses the recorded SGD direction.', '',
        'Capabilities are A0/B/C/D/A1. No inactive capability exists during common A0 acquisition, so it has no capability row. Its states remain in the geometric summaries. Phase definitions and limitations are in [OFFLINE_PROTOCOL.md](OFFLINE_PROTOCOL.md).', '']
    for policy in ['balanced', 'nonempty']:
        for rule in ['sgd', 'agem']:
            text += [f'## {policy} / {rule} source trajectories', '',
                '| Phase | Capability | Observations/run | Eligible | Replay count | Cancellation (n) | Mismatch (n) | Actual damage |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
            selected = [r for r in rows if r['policy']==policy and r['rule']==rule]
            for row in sorted(selected, key=lambda r:(phases.index(r['phase']),r['capability'])):
                m = row['metrics']
                def value(key, percent=False, show_n=False):
                    if key not in m: return '—'
                    val = m[key]['mean']*(100 if percent else 1)
                    result = f'{val:.2f}'+('%' if percent else '')
                    return result+(f" ({m[key]['n']})" if show_n else '')
                text.append('| '+' | '.join([row['phase'],names[int(row['capability'])], value('observations'),
                    value('eligibility_fraction',True),value('mean_sample_count'),
                    value('aggregate_cancellation',True,True),value('sample_compatible_probe_conflict',True,True),
                    value('actual_finite_probe_damage',True)])+' |')
            text += ['']
    text += ['## All-phase geometric summaries', '',
        'These average all saved states in each source arm, including states without eligible history. Retained energy is ||v||²/||g||²; by cone-projection geometry it also equals relative first-order current descent. A-GEM/GEM at SGD source states are hypothetical.', '',
        '| Source arm | A-GEM retained energy | GEM retained energy | Any individual A-GEM violation | GEM near-zero | Mean active constraints |',
        '|---|---:|---:|---:|---:|---:|']
    for row in json.loads((ROOT/'analysis/geometry_means.json').read_text()):
        if row['phase']=='all':
            text.append(f"| {row['policy']}/{row['rule']} | {100*row['agem_energy']:.2f}% | {100*row['gem_energy']:.2f}% | {100*row['cancellation_any']:.2f}% | {100*row['gem_near_zero']:.2f}% | {row['active_constraints']:.3f} |")
    (ROOT/'DETAILED_TABLES.md').write_text('\n'.join(text)+'\n')
    print(json.dumps(dict(rendered_capability_rows=len(rows))))


if __name__=='__main__':
    main()
