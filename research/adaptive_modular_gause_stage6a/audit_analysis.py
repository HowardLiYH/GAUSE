"""Independent summary/provenance audit: reads artifacts, never computes an update."""
import csv
import gzip
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np
from scipy.stats import t as student

from research.adaptive_modular_gause_stage5a.state import Evidence
from .common import ROOT, PRIOR, save

SCHEDULE = (0, 1, 2, 3, 4, 1, 0, 2, 3, 4, 0, 1)


def rows(path):
    with gzip.open(path, 'rt') as stream:
        for raw in csv.DictReader(stream):
            parsed = {}
            for key, value in raw.items():
                if value in ('True', 'False'):
                    parsed[key] = value == 'True'
                elif value == '':
                    parsed[key] = None
                else:
                    try:
                        parsed[key] = float(value)
                    except ValueError:
                        parsed[key] = value
            yield parsed


def main():
    estimates = defaultdict(lambda: defaultdict(list))
    magnitudes = defaultdict(lambda: defaultdict(list))
    activity = defaultdict(lambda: defaultdict(int))
    gradient_rows = defaultdict(list)
    version_examples = stored_examples = stored_a1 = 0
    acquisition_matches = defaultdict(int)
    for path in sorted((ROOT / 'results/offline').iterdir()):
        meta = json.loads((path / 'summary.json').read_text())
        identity = meta['identity']
        arm = (identity['policy'], identity['rule'])
        env = identity['environment']
        acquisition = meta['acquisition']
        acquisition_matches[arm] += acquisition['a1_last50_recipient'] == acquisition['a1_best_expert_end_acquisition']
        buckets = defaultdict(list)
        for row in rows(path / 'capabilities.csv.gz'):
            for phase in ('all', row['phase']):
                buckets[(phase, int(row['capability']))].append(row)
            if row['phase'] == 'A1_dormant' and row['capability'] == 4 and row['sampled']:
                gradient_rows[arm].append(row)
        for (phase, capability), group in buckets.items():
            sampled = [r for r in group if r['sampled']]
            eligible = [r for r in group if r['eligible']]
            compatible = [r for r in sampled if not r['sampled_conflict_agem']]
            metrics = {
                'eligibility_fraction': [r['eligible'] for r in group],
                'eligible_missing_sample_fraction': [not r['sampled'] for r in eligible],
                'mean_sample_count': [r['sample_count'] for r in sampled],
                'aggregate_cancellation': [r['sampled_conflict_agem'] for r in sampled],
                'ordinary_individual_conflict': [r['sampled_conflict_before'] for r in sampled],
                'probe_conflict_agem': [r['probe_conflict_agem'] for r in sampled],
                'probe_conflict_gem': [r['probe_conflict_gem'] for r in sampled],
                'sample_compatible_probe_conflict': [r['probe_conflict_agem'] for r in compatible],
                'actual_finite_probe_damage': [r['finite_probe_damage'] for r in group],
                'actual_positive_backward_transfer': [r['finite_probe_transfer'] for r in group],
            }
            for name, values in metrics.items():
                if values:
                    estimates[(*arm, phase, capability, name)][env].append(mean(values))
            if phase in ('all', 'A1_dormant') and sampled:
                a = [-.03 * r['q_dot_agem'] for r in sampled]
                g = [-.03 * r['q_dot_gem'] for r in sampled]
                for name, values in {
                    'paired_first_order_change': [y-x for x, y in zip(a, g)],
                    'paired_positive_harm_change': [max(y, 0)-max(x, 0) for x, y in zip(a, g)],
                }.items():
                    magnitudes[(*arm, phase, capability, name)][env].append(mean(values))
        source = PRIOR / 'results/reporting' / path.name
        with gzip.open(source / 'trace.jsonl.gz', 'rt') as stream:
            for t, line in enumerate(stream):
                record = json.loads(line)
                assert record['capability'] == SCHEDULE[t // 100]
                for ident, cap in zip(record['sample_ids'], record['sample_capabilities']):
                    assert ident // 64 < t and ident % 64 < 16
                    assert SCHEDULE[(ident // 64) // 100] == cap
                    assert cap != record['capability'] and record['protection'][cap] == record['winner']
                    version_examples += 1
                if 500 <= t < 900:
                    assert record['protection'][4] == acquisition['a1_last50_recipient']
                    key = (*arm, record['capability'])
                    activity[key]['total_steps'] += 1
                    activity[key]['a1_holder_updates'] += record['winner'] == record['protection'][4]
                    activity[key]['actual_a1_sampled_updates'] += 4 in record['sample_capabilities']
                    activity[key]['actual_a1_examples'] += record['sample_capabilities'].count(4)
        with np.load(source / 'checkpoints.npz') as checkpoints:
            for raw in checkpoints['evidence']:
                evidence = Evidence(raw)
                for cap in range(5):
                    retained = evidence.replay[cap, :int(evidence.cap[cap]['count'][0])]
                    for ident in retained['id']:
                        assert SCHEDULE[(int(ident)//64)//100] == cap
                        assert int(ident) % 64 < 16
                        stored_examples += 1
                    if 500 <= int(evidence.g['t']) <= 900 and cap == 4:
                        assert len(retained) == 7
                        assert np.all(retained['id']//64 == 499)
                        stored_a1 += len(retained)
    compared = 0
    for filename, calculated in [('capability_summaries.json', estimates), ('magnitude_summaries.json', magnitudes)]:
        for report in json.loads((ROOT / 'analysis' / filename).read_text()):
            for name, expected in report['metrics'].items():
                key = (report['policy'], report['rule'], report['phase'], int(report['capability']), name)
                if key not in calculated:
                    continue
                values = [mean(repeats) for repeats in calculated[key].values()]
                n = len(values)
                center = mean(values)
                half = student.ppf(.975, n-1)*stdev(values)/n**.5 if n > 1 else 0
                assert n == expected['n']
                for label, value in [('mean', center), ('lower', center-half), ('upper', center+half)]:
                    assert abs(value - expected[label]) < 1e-11, (key, label)
                if 'negative_environments' in expected:
                    assert sum(v < 0 for v in values) == expected['negative_environments']
                compared += 1
    gradient_summary = []
    for arm, group in sorted(gradient_rows.items()):
        gradient_summary.append(dict(policy=arm[0], rule=arm[1], observations=len(group),
            pooled_descriptive_quantiles={name: dict(zip(('p10', 'median', 'p90'), map(float, np.quantile([r[name] for r in group], [.1, .5, .9]))))
                for name in ('history_norm', 'probe_norm', 'h_dot_g', 'h_dot_agem', 'h_dot_gem')}))
    save(ROOT / 'analysis/a1_update_activity.json', [dict(policy=k[0], rule=k[1], current_capability=k[2], **v) for k, v in sorted(activity.items())])
    save(ROOT / 'analysis/a1_gradient_quantiles.json', gradient_summary)
    save(ROOT / 'verification/analysis_checks.json', dict(passed=True, independently_recomputed_estimates=compared,
        source_sample_versions_checked=version_examples, stored_replay_versions_checked=stored_examples,
        dormant_a1_stored_examples_checked=stored_a1, dormant_a1_all_from_original_version_batch_499=True,
        acquisition_recipient_matches_best={f'{p}/{r}': count for (p, r), count in sorted(acquisition_matches.items())},
        new_training_updates=0))
    print(json.dumps(dict(passed=True, estimates=compared, source_sample_versions_checked=version_examples,
        stored_replay_versions_checked=stored_examples)))


if __name__ == '__main__':
    main()
