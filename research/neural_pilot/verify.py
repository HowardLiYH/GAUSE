"""Read-only checks of the delivered study, locks and preservation of prior work."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'research/neural_pilot/results'
UPSTREAM = '68882617cebdcf480d1320eb6bc227961e9f2b9c'
PREVIOUS = '28b054dd4cf53bf11049a6a123f00b7a45c6d3c3'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_bytes(*args):
    return subprocess.check_output(['git', *args], cwd=ROOT)


def verify_tree(commit, prefix=''):
    count = 0
    for entry in git_bytes('ls-tree', '-rz', commit).split(b'\0'):
        if not entry:
            continue
        meta, name = entry.split(b'\t', 1)
        name = name.decode()
        if not name.startswith(prefix):
            continue
        mode, kind, oid = meta.split()
        assert kind == b'blob' and mode in (b'100644', b'100755'), name
        data = (ROOT / name).read_bytes()
        blob = b'blob ' + str(len(data)).encode() + b'\0' + data
        assert hashlib.sha1(blob).hexdigest() == oid.decode(), name
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--delivery', action='store_true', help='Also verify the final research delivery manifest.')
    args = parser.parse_args()
    lock = read(BASE / 'design_lock.json')
    for name, expected in lock['source_files'].items():
        assert sha(ROOT / name) == expected, name
        assert sha(BASE / 'source' / name) == expected, name
    digest = hashlib.sha256(json.dumps(lock['source_files'], sort_keys=True).encode()).hexdigest()
    assert digest == lock['source_hash']
    protocol = read(BASE / 'reporting/protocol_lock.json')
    assert protocol['design_lock'] == lock
    assert protocol['selection_file_sha256'] == sha(BASE / 'development/selections.json')
    assert protocol['selected_configs'] == read(BASE / 'development/selections.json')['selected']
    narrative = read(BASE / 'reporting/specification_lock.json')
    assert sha(BASE / 'reporting/pre_reporting_specification.md') == narrative['sha256']
    assert sha(ROOT / 'research/neural_pilot/SPECIFICATION.md') == narrative['sha256']
    assert read(BASE / 'preflight/results.json')['passed']

    phases = {}; total_events = 0; reporting = []
    for phase, expected_count in (('profile', 8), ('development', 144), ('reporting', 144)):
        rows = [json.loads(line) for line in (BASE / phase / 'runs.jsonl').read_text().splitlines()]
        assert len(rows) == expected_count == len({r['run_id'] for r in rows})
        assert len(list((BASE / phase / 'runs').glob('*/summary.json'))) == expected_count
        for row in rows:
            folder = BASE / phase / 'runs' / row['run_id']
            assert read(folder / 'summary.json') == row
            assert row['identity']['source_hash'] == digest
            for name, expected in row['file_hashes'].items():
                assert sha(folder / name) == expected, (folder, name)
            resources = row['resources']
            assert resources['trainable_parameters'] == 448
            assert resources['gradient_updates'] == 900
            assert resources['persistent_array_bytes'] <= 4000
            assert sum(map(sum, row['update_counts'])) == 900
            if phase == 'reporting':
                with np.load(folder / 'trace.npz', allow_pickle=False) as tr:
                    assert len(tr['loss']) == 900 and np.isfinite(tr['loss']).all()
                    assert float(tr['loss'].mean()) == row['metrics']['mse']
                    np.testing.assert_array_equal(tr['loss'], tr['all_loss'][np.arange(900), tr['server_id']])
                events = read(folder / 'events.json')
                assert len(events) == 54
                total_events += len(events)
        phases[phase] = len(rows)
        if phase == 'reporting':
            reporting = rows

    # Independently recompute the post-hoc serving decomposition from raw probes.
    with (BASE / 'reporting/serving_diagnostic.csv').open() as handle:
        serving = {r['run_id']: r for r in csv.DictReader(handle)}
    assert len(serving) == 144
    streams = {}
    for row in reporting:
        identity = row['identity']
        key = tuple(identity[k] for k in ('architecture', 'condition', 'environment_seed', 'initialization_seed'))
        streams.setdefault(key, set()).add(row['stream_hash'])
        events = read(BASE / 'reporting/runs' / row['run_id'] / 'events.json')
        event = next(e for e in events if e['block'] == 4 and e['updates'] == 100)
        matrix = np.asarray(event['matrix'])[:, event['targets']]
        best = sum(min(matrix[:, j]) for j in (1, 2, 3)) / 3
        actual = sum(event['served'][1:]) / 3
        saved = serving[row['run_id']]
        np.testing.assert_allclose([float(saved[k]) for k in ('served_dormant', 'best_available_dormant', 'serving_gap')],
                                   [actual, best, actual - best], rtol=1e-14, atol=1e-14)
    assert len(streams) == 24 and all(len(values) == 1 for values in streams.values())

    # Pre-report diagnostic correction must leave development training identical.
    def development_metrics(path):
        out = {}
        for line in path.read_text().splitlines():
            row = json.loads(line); identity = dict(row['identity']); identity.pop('source_hash')
            out[json.dumps(identity, sort_keys=True)] = row['metrics']
        return out
    assert development_metrics(BASE / 'development/runs.jsonl') == development_metrics(BASE / 'pre_report_v0/development/runs.jsonl')

    upstream_files = verify_tree(UPSTREAM)
    reviewer_files = (verify_tree(PREVIOUS, 'mechlab/')
                      + verify_tree(PREVIOUS, 'docs/mechanism_investigation/'))
    old = json.loads(git_bytes('show', PREVIOUS + ':research/delivery_manifest.json'))
    preserved = 0
    for name, expected in old['files'].items():
        if name == 'research/README.md':
            continue  # Current research index intentionally advances to the neural stage.
        assert sha(ROOT / name) == expected, name
        preserved += 1
    manifest = read(BASE / 'reporting/manifest.json')
    assert manifest['cumulative_study_cpu_seconds'] < 7200
    decisions = read(BASE / 'reporting/decisions.json')
    assert decisions['homogeneous']['classification'] == 'inconclusive'
    assert decisions['heterogeneous']['classification'] == 'negative screening evidence'
    result = dict(passed=True, source_hash=digest, phases=phases, reporting_events=total_events,
                  matched_stream_groups=len(streams), raw_file_hashes_verified=True,
                  serving_diagnostic_recomputed=True, development_correction_training_identical=True,
                  historical_files_preserved=upstream_files, reviewer_files_preserved=reviewer_files,
                  prior_research_files_preserved=preserved,
                  experimental_cpu_seconds=manifest['cumulative_study_cpu_seconds'])
    if args.delivery:
        delivery = read(ROOT / 'research/delivery_manifest.json')
        assert len(delivery['files']) == delivery['file_count']
        for name, expected in delivery['files'].items():
            assert sha(ROOT / name) == expected, name
        result['delivery_files_verified'] = delivery['file_count']
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
