"""Read-only checks of source evidence and documentation; never imports learners.

Writes only this package's verification/checks.json. No training, statistical
reanalysis, external data access or model/evaluator execution is performed.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import subprocess

PKG = Path(__file__).resolve().parent
ROOT = PKG.parents[1]
BASE = '33bab60d718979f0643581278595d54e62d3e1d6'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    (PKG/'verification/checks.json').write_text(json.dumps({'status':'CHECKING','scope':'Documentation only'})+'\n')
    prior = json.loads((PKG / 'verification/prior_files_sha256.json').read_text())
    assert len(prior) == 19458
    preserved = 0
    for name, digest in prior.items():
        path = PKG / 'archive/README-at-33bab60.md' if name == 'README.md' else ROOT / name
        assert path.is_file(), name
        assert sha(path) == digest, f'Preservation failure: {name}'
        preserved += 1
    # Validate that the frozen manifest covers exactly the pinned Git baseline.
    tracked = subprocess.check_output(['git','ls-tree','-r','--name-only','-z',BASE], cwd=ROOT).decode().split('\0')
    assert set(filter(None, tracked)) == set(prior)
    changed = subprocess.check_output(['git','diff','--name-only',BASE], cwd=ROOT).decode().splitlines()
    assert all(n == 'README.md' or n.startswith('research/adaptive_modular_gause_stage8/') for n in changed), changed
    reports = json.loads((PKG / 'sources/local_reports.json').read_text())
    for item in reports:
        assert sha(ROOT / item['path']) == item['sha256'], item['id']
    rows = json.loads((PKG / 'EVIDENCE_MATRIX.json').read_text())
    with (PKG / 'EVIDENCE_MATRIX.csv').open() as f:
        assert list(csv.DictReader(f)) == rows
    assert len(rows) == 21 and len({r['id'] for r in rows}) == 21
    for row in rows:
        assert all(row.values()) and (PKG / row['source']).is_file()
        assert row['resources'] in (PKG / 'EVIDENCE_MATRIX.md').read_text()
    # Check package links, excluding the exact archive whose relative links
    # necessarily retain their original repository-root meaning.
    paths = [ROOT/'README.md'] + [p for p in PKG.rglob('*.md') if 'archive' not in p.parts]
    links = 0
    for p in paths:
        text = p.read_text()
        for target in re.findall(r'\]\(([^)]+)\)', text):
            target = target.split('#')[0].strip('<>')
            if not target or re.match(r'[a-z]+:', target):
                continue
            assert (p.parent / target).exists(), f'{p.name}: missing {target}'
            links += 1
    c = json.loads((PKG/'configs/validation_proposal.json').read_text())
    assert c['status'] == 'PROPOSED_NOT_AUTHORIZED_NOT_EXECUTED'
    per_unit = c['intake_expected_features']+c['observed_context_coordinates']+1+c['intake_expected_classes']
    assert per_unit == c['parameters_per_hidden_unit'] == 2070
    assert 32*per_unit == c['full_parameters'] == 66240
    assert 28*per_unit == c['H_parameters'] == 57960
    assert c['full_parameters']*4 == c['full_weight_bytes']
    assert c['H_parameters']*4 == c['H_weight_bytes']
    assert 2048*4+64 == c['record_bytes']
    assert 120*c['record_bytes'] == c['replay_payload_bytes']
    assert c['evidence_manager_ceiling_bytes']-c['replay_payload_bytes'] == c['remaining_manager_bytes']
    assert c['evidence_manager_ceiling_bytes']+c['full_weight_bytes'] == c['total_full_numeric_ceiling_bytes']
    assert len(c['core_architectures'])*len(c['rules'])+len(c['external_baselines']) == c['configurations'] == 16
    assert len(c['order_seeds'])*len(c['initialization_seeds'])*16 == c['reporting_trajectories'] == 384
    assert 16*3*2*2 == c['development_trajectories'] == 192
    assert 2*(3+4) == c['primary_holm_tests'] == 14
    assert 14*20*12 == c['retention_guard_rows'] == 3360
    assert len(c['schedule']) == 20 and len(set(c['schedule'])) == 20
    for k in range(1,11):
        assert c['schedule'].index(f'{k}a') < c['schedule'].index(f'{k}b')
    assert not c['new_training'] and not c['new_data_downloaded']
    # Existing descriptive numbers only: no model or evaluator is invoked.
    src = ROOT/'research/adaptive_modular_gause_stage7b_execution/analysis/report_descriptives.json'
    old = json.loads(src.read_text())
    g = next(r for r in old['g_diagnostics'] if r['rule']=='agem')
    assert math.isclose(g['final_dynamic_beats_fixed_fraction'],103/120,abs_tol=1e-14)
    assert math.isclose(g['final_multi_parent_useful_module_fraction'],78/96,abs_tol=1e-14)
    assert math.isclose(g['mean_batch_union_opportunity_fraction'],.9606912878787878,abs_tol=1e-14)
    arms = {(r['architecture'],r['rule']):r for r in old['arms']}
    G,H = arms['G','agem'],arms['H','agem']
    ratio_full = G['cpu_seconds']/H['cpu_seconds']
    ratio_learner = (G['prediction_cpu_seconds']+G['learning_cpu_seconds'])/(H['prediction_cpu_seconds']+H['learning_cpu_seconds'])
    assert round(ratio_full,2)==2.01 and round(ratio_learner,2)==1.58
    ledger = ROOT/'research/adaptive_modular_gause_stage5a1/results/resource_ledger.jsonl'
    cost=sum(json.loads(l)['charged_cpu_seconds'] for l in ledger.read_text().splitlines())
    assert math.isclose(cost,351.852721,abs_tol=1e-6)
    files = [p for p in PKG.rglob('*') if p.is_file()]
    py = [str(p.relative_to(PKG)) for p in files if p.suffix=='.py']
    assert py == ['verify_package.py'], py
    assert not any(p.suffix in {'.npz','.npy','.pt','.pth','.pkl'} for p in files)
    result = dict(status='PASS',scope='Documentation/preservation/design arithmetic only; no experiments',
        baseline_commit=BASE,prior_files_verified=preserved,prior_files_changed_except_archived_readme=0,
        local_reports_hashed=len(reports),evidence_rows=len(rows),local_links_checked=links,
        proposed_configurations=16,proposed_reporting_trajectories=384,proposed_development_trajectories=192,
        proposed_holm_tests=14,proposed_retention_guards=3360,new_training_runs=0,new_architectures=0,new_datasets_downloaded=0,
        historical_spot_checks=dict(g_dynamic_better_states=103,total_states=120,
        g_useful_module_instances=78,total_module_instances=96,
        g_mean_batch_opportunity=g['mean_batch_union_opportunity_fraction'],
        g_mean_batch_expert_union=4*g['mean_batch_union_opportunity_fraction'],
        g_h_full_pipeline_cpu_ratio=ratio_full,g_h_prediction_learning_cpu_ratio=ratio_learner,
        stage5a1_final_combined_charge=cost),
        checked_artifact_hashes={str(src.relative_to(ROOT)):sha(src),str(ledger.relative_to(ROOT)):sha(ledger)},
        limitations=['Not an independent rerun of prior studies','No empirical validation of the proposed resource gate','Future data/source intake and PVBF-D fidelity audit remain required','External URL reachability is documented by targeted browsing, not a full link crawler'])
    (PKG/'verification/checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__ == '__main__':
    main()
