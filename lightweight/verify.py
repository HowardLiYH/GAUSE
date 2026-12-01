#!/usr/bin/env python3
"""Verify saved-summary integrity and reproduce displayed arithmetic. No training."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def require(condition, message):
    if not condition:
        raise SystemExit('FAIL: ' + message)


def read_csv(name):
    with (ROOT / 'data' / name).open(newline='') as f:
        return list(csv.DictReader(f))


def main():
    manifest = json.loads((ROOT / 'MANIFEST.json').read_text())
    for name, expected in manifest['sha256'].items():
        path = (ROOT / name).resolve()
        require(path.is_relative_to(ROOT), 'manifest path outside package')
        require(path.is_file(), 'missing ' + name)
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, 'hash mismatch: ' + name)
    configurations = read_csv('clear_configuration_summary.csv')
    tests = read_csv('clear_tests.csv')
    require(len(configurations) == 17 and len(tests) == 16, 'complete comparison family')
    errors = {r['config']: float(r['primary_error_percent']) for r in configurations}
    for row in tests:
        difference = errors[row['candidate']] - errors[row['reference']]
        require(math.isclose(difference, float(row['mean_pp']), abs_tol=1e-10), row['comparison'])
        require(row['success'] == 'False' and row['prediction_pass'] == 'False', 'frozen decisions')
    require(sum(float(r['mean_pp']) < 0 for r in tests) == 4, 'four favorable means')
    require(all(float(r['holm_p']) < .05 for r in tests), 'sixteen Holm-detectable effects')
    allocation = json.loads((ROOT / 'data/clear_allocation.json').read_text())
    for row in allocation:
        if row['config'] in ('C_sgd', 'C_agem'):
            require(row['total_changed_batches_by_module'] == [47832, 47832, 0, 0], 'C changed-block counts')
    synthetic = json.loads((ROOT / 'data/synthetic_descriptives.json').read_text())
    diagnostic = next(r for r in synthetic['g_diagnostics'] if r['rule'] == 'agem')
    eligibility = 100 * diagnostic['mean_batch_union_opportunity_fraction']
    require(round(eligibility, 1) == 96.1, 'synthetic headline')
    print(f"PASS: {len(manifest['sha256'])} file hashes; 17 CLEAR arms; all 16 saved contrasts.")
    print(f'Synthetic G + A-GEM: {eligibility:.4f}% mean expert minibatch eligibility.')
    print('CLEAR C: modules 0/1 changed on every update; modules 2/3 never changed.')
    print('48 C trajectories = 12 orders x 2 initializations x 2 update rules.')
    for rule in ('sgd', 'agem'):
        print(f"CLEAR C/F ({rule}): {errors['C_'+rule]-errors['F_'+rule]:+.6f} percentage points.")
    print('All 16 prospective joint decisions failed. This is a saved-summary check, not an independent replication.')


if __name__ == '__main__':
    main()
