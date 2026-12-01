"""Read-only scientific evidence audit; writes only Stage 9B verification records.

This checks published results, not a new experiment or a new hypothesis test.
"""
import csv
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
BASE = 'c030fd1febe69e87e31d3a85cf92a84981189884'
PREFIX = str(ROOT.relative_to(REPO)) + '/'
P9 = REPO / 'research/adaptive_modular_gause_stage9a_resolution'
checks = {}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(actual, expected, atol=1e-10):
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=atol), (actual, expected)


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


# Validate the saved inventory against the immutable Git commit, then hash every
# working file. Git blob IDs include the byte length and do not normalize text.
inventory = read(ROOT / 'verification/prior_tree.json')
assert inventory['commit'] == BASE
tree = {}
for entry in git('ls-tree', '-r', '-z', BASE).split(b'\0'):
    if not entry:
        continue
    header, path = entry.split(b'\t', 1)
    mode, kind, blob = header.decode().split()
    tree[path.decode()] = dict(mode=mode, type=kind, git_blob_sha1=blob)
assert tree == inventory['files']
byte_count = 0
for name, expected in tree.items():
    assert expected['type'] == 'blob' and expected['mode'] in ('100644', '100755')
    path = ROOT / 'archive/README-at-c030fd1.md' if name == 'README.md' else REPO / name
    data = path.read_bytes()
    actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    assert actual == expected['git_blob_sha1'], name
    byte_count += len(data)
checks['prior_evidence'] = dict(files=len(tree), bytes=byte_count, all_blobs_unchanged=True,
                              exception='Root README changed; its exact original is archived.')
changed = git('diff', '--name-only', BASE, '--').decode().splitlines()
untracked = git('ls-files', '--others', '--exclude-standard').decode().splitlines()
assert all(p == 'README.md' or p.startswith(PREFIX) for p in changed + untracked)
checks['scope'] = dict(only_root_readme_and_stage9b=True, new_training_runs=0,
                      new_model_evaluations=0, new_hypothesis_tests=0)

claims = read(ROOT / 'sources/claim_matrix.json')
assert {r['id'] for r in claims} == {f'E{i:02d}' for i in range(1, 23)}
source_paths = set()
for row in claims:
    for field in ('claim', 'conditions', 'comparison', 'uncertainty',
                  'resource_assumptions', 'limitations', 'evidence_type'):
        assert row[field], (row['id'], field)
    for source in row['sources']:
        assert source['commit'] == BASE
        assert source['path'] in tree
        assert sha(REPO / source['path']) == source['sha256'], source['path']
        assert f'/blob/{BASE}/{source["path"]}' in source['url']
        source_paths.add(source['path'])
for source in read(ROOT / 'sources/figure_sources.json')['sources']:
    assert source['commit'] == BASE and sha(REPO / source['path']) == source['sha256']
assert sha(ROOT / 'figures/clear_prediction_effects.png') == sha(P9 / 'figures/prediction_effects.png')
assert sha(ROOT / 'figures/clear_prediction_effects.svg') == sha(P9 / 'figures/prediction_effects.svg')
checks['source_integrity'] = dict(claim_groups=len(claims), unique_sources=len(source_paths),
                                immutable_commit=BASE, all_hashes_pass=True)

manuscript = (ROOT / 'MANUSCRIPT.md').read_text()
assert '<!--' not in manuscript
literature = read(ROOT / 'sources/literature.json')
assert {r['id'] for r in literature} == {f'L{i:02d}' for i in range(1, 17)}
bibkeys = set(re.findall(r'@\w+\{([^,]+),', (ROOT / 'sources/references.bib').read_text()))
cited = set(re.findall(r'@([a-zA-Z]+\d{4})', manuscript))
assert cited == bibkeys == {r['bibkey'] for r in literature}
known = {r['id'] for r in claims + literature}
used = set(re.findall(r'\b[EL]\d{2}\b', manuscript))
assert used <= known
for prefix, first, second in re.findall(r'\b([EL])(\d{2})-\1(\d{2})\b', manuscript):
    assert {f'{prefix}{i:02d}' for i in range(int(first), int(second)+1)} <= known
checks['claim_and_citation_tags'] = dict(valid=True, literature_sources=len(literature), bibliography_entries=len(bibkeys))

# Every displayed table row is matched to a frozen summary without refitting,
# recalculating a p value, or changing the original comparison family.
tests = read(P9 / 'analysis/statistics.json')
assert len(tests['tests']) == 16 and len(tests['guards']) == 3840
for row in tests['tests']:
    expected = (f"| {row['candidate'].split('_')[1]} / {row['reference'].replace('_sgd','').replace('_agem','')} | "
                f"{row['mean_pp']:+.3f} | [{row['lower']:+.3f}, {row['upper']:+.3f}] | "
                f"{row['holm_p']:.3g} | {row['failed_guards']}/240 |")
    assert expected in manuscript, row['comparison']
    assert row['holm_p'] < .05 and not row['prediction_pass'] and not row['success']
    guards = [g for g in tests['guards'] if g['comparison'] == row['comparison']]
    assert len(guards) == 240 and sum(not g['passed'] for g in guards) == row['failed_guards'] > 0
    if not row['reference'].startswith(('E_', 'F_')):
        assert row['improving_orders'] == 0 and row['mean_pp'] > 0
assert sum(t['mean_pp'] < 0 for t in tests['tests']) == 4
table_rows = list(csv.DictReader((P9 / 'analysis/configuration_summary.csv').open()))
assert len(table_rows) == 17
for row in table_rows:
    expected = (f"| {row['config'].replace('_',' ')} | {float(row['primary_error_percent']):.3f} | "
                f"{float(row['mean_20_endpoint_error_percent']):.3f} |")
    assert expected in manuscript, row['config']
synthetic_rows = 0
for stage, names in [('7a', ['C_vs_F_sgd', 'C_vs_F_agem', 'D_vs_C_agem']),
                     ('7b', ['G_vs_H_sgd', 'G_vs_H_agem', 'G_vs_C_agem'])]:
    rows = read(REPO / f'research/adaptive_modular_gause_stage{stage}_execution/analysis/statistics.json')['tests']
    for row in rows:
        if row['comparison'] not in names or row['endpoint'] != 'mse_primary':
            continue
        expected = (f"| {stage.upper()}: {row['comparison'].replace('_vs_','/').replace('_',' ')} | "
                    f"{100*row['mean']:+.2f}% | [{100*row['lower']:+.2f}%, {100*row['upper']:+.2f}%] | "
                    f"{row['holm_p']:.4g} |")
        assert expected in manuscript, row['comparison']
        synthetic_rows += 1
assert synthetic_rows == 6
checks['displayed_tables'] = dict(synthetic_effects=6, clear_arm_levels=17, clear_effects=16,
                                all_match_frozen_results=True, retention_guards_preserved=3840)

allocation = {r['config']: r for r in read(P9 / 'analysis/allocation.json')}
decomposition = read(P9 / 'analysis/saved_CF_comparison.json')['summary']
for rule in ['sgd', 'agem']:
    assert allocation[f'C_{rule}']['total_changed_batches_by_module'] == [47832,47832,0,0]
    assert allocation[f'F_{rule}']['total_changed_batches_by_module'] == [47832,0,0,0]
    part = decomposition[rule]
    total = part['first_observed_context_packet_contribution_pp'] + part['other_packet_contribution_pp']
    comparison = next(t for t in tests['tests'] if t['comparison'] == f'C_{rule}_vs_F_{rule}')
    close(total, comparison['mean_pp'])
    assert part['final_parameter_max_abs_difference'] > 0
    rendered = f"{part['first_observed_context_packet_contribution_pp']:.5f}"
    assert rendered in manuscript or rendered.replace('-0.', '-.') in manuscript
assert 1993 * 24 == 47832
gdiag = read(REPO / 'research/adaptive_modular_gause_stage7b_execution/analysis/report_descriptives.json')['g_diagnostics']
for row in gdiag:
    assert f"{100*row['mean_batch_union_opportunity_fraction']:.2f}%" in manuscript
close(gdiag[1]['final_dynamic_beats_fixed_fraction'], 103/120)
resource = read(P9 / 'results/resource_summary.json')
close(resource['total_cpu_seconds'], 7207.255262)
for actual, limit in [('total_cpu_seconds','ceiling_cpu_seconds'),
                      ('maximum_monitored_family_rss_bytes','rss_limit_bytes'),
                      ('maximum_reporting_scratch_bytes','scratch_limit_bytes'),
                      ('maximum_manager_bytes','manager_limit_bytes')]:
    assert resource[actual] < resource[limit]
    assert format(resource[actual], ',.2f' if actual == 'total_cpu_seconds' else ',d') in manuscript
checks['diagnostics_and_resources'] = dict(allocation_exact=True, descriptive_decomposition_sums=True,
                                        eligibility_matches=True, original_resource_limits_pass=True)

# Root README and current package links; the byte-preserved historical README
# intentionally retains links relative to its original root location.
link_count = 0
for path in [REPO / 'README.md'] + sorted(ROOT.rglob('*.md')):
    if 'archive' in path.relative_to(REPO).parts:
        continue
    for link in re.findall(r'!?\[[^\]]*\]\(([^\s)]+)(?:\s+[^)]*)?\)', path.read_text()):
        if link.startswith(('http:', 'https:', 'mailto:', '#')):
            continue
        target = unquote(urlparse(link.strip('<>')).path)
        if not target:
            continue
        dest = (path.parent / target).resolve()
        # This record is written below; it cannot validate its own existence yet.
        if dest != ROOT / 'verification/checks.json':
            assert dest.exists(), (str(path.relative_to(REPO)), link)
        link_count += 1
checks['local_links'] = dict(checked=link_count, broken=0)

pdf = ROOT / 'output/pdf/modular_continual_learning_manuscript.pdf'
pdf_text = read(ROOT / 'verification/pdf_text_checks.json')
visual = read(ROOT / 'verification/visual_review.json')
assert pdf_text['pdf_sha256'] == visual['pdf_sha256'] == sha(pdf)
assert len(pdf_text['pages']) == pdf_text['page_count']
assert all(not p['outside_page'] and p['characters'] for p in pdf_text['pages'])
assert visual['reviewed_pages'] == list(range(1, pdf_text['page_count'] + 1))
assert visual['unresolved_layout_defects'] == 0
log = (ROOT / 'verification/typesetting.log').read_text()
assert not re.search(r'Overfull|Underfull|Warning|Missing character|undefined', log)
checks['pdf'] = dict(pages=pdf_text['page_count'], text_bounds_pass=True,
                    all_pages_visually_reviewed=True, typesetting_warnings=0, sha256=sha(pdf))

excluded = {'verification/artifact_manifest.json', 'verification/checks.json', 'verification/publication.json'}
manifest = {}
for path in sorted(ROOT.rglob('*')):
    if not path.is_file() or '__pycache__' in path.parts:
        continue
    name = str(path.relative_to(ROOT))
    assert path.suffix not in {'.npy','.npz','.pt','.pth','.pkl'}, name
    if name not in excluded:
        manifest[name] = dict(bytes=path.stat().st_size, sha256=sha(path))
(ROOT / 'verification/artifact_manifest.json').write_text(json.dumps(dict(
    files=manifest, exclusions=sorted(excluded), note='Exclusions avoid self-referential hashes.'), indent=2) + '\n')
checks['package_manifest'] = dict(files=len(manifest), no_new_raw_data_or_checkpoints=True)
(ROOT / 'verification/checks.json').write_text(json.dumps(dict(passed=True, checks=checks), indent=2) + '\n')
print(json.dumps(dict(passed=True, prior_files=len(tree), prior_bytes=byte_count,
                     source_files=len(source_paths), checked_links=link_count, package_files=len(manifest))))
