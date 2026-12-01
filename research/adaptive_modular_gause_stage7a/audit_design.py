"""Static proposal checks only. No neural/environment imports or execution."""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path
import re
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(relative):
    return json.loads((HERE / relative).read_text())


def audit():
    proposal = read_json('configs/proposal.json')
    layout = read_json('configs/memory_layout.json')
    seeds = read_json('verification/seed_audit.json')
    prior = read_json('verification/prior_files_sha256.json')
    lock = read_json('verification/proposal_lock.json')
    assert proposal['status'] == 'proposed_requires_final_approval'
    assert proposal['base_commit'] == seeds['base_commit'] == lock['base_commit']
    assert len(proposal['environments']) == 12
    assert len(proposal['initializations']) == 2
    assert len(set(proposal['environments'] + proposal['initializations'])) == 14
    assert proposal['environments'] == seeds['reporting_environments']
    assert proposal['initializations'] == seeds['reporting_initializations']
    assert proposal['rules'] == ['sgd', 'agem']
    assert len(proposal['architectures']) * 2 * 12 * 2 == proposal['trajectories'] == 288
    assert proposal['preflight'] == {'environment': 51001, 'initialization': 51008, 'trajectories': 12}

    architectures = proposal['architectures']
    rows = []
    for name, arm in architectures.items():
        widths = arm['widths']
        assert sum(widths) * 14 == arm['expert_parameters'] == 448
        assert arm['router_parameters'] == arm['head_parameters'] == 0
        assert len(arm['routes']) == len({tuple(x) for x in arm['routes']})
        active = []
        for route in arm['routes']:
            assert route == sorted(set(route))
            assert all(0 <= i < len(widths) for i in route)
            h = sum(widths[i] for i in route)
            assert h == (32 if name == 'A' else 16)
            # Analytic H*c^2 and output-variance factors; no random initialization.
            gain_squared = .5 if name == 'A' else 1
            assert h * gain_squared == 16
            assert h * gain_squared / 16 == 1
            active.append(14 * h)
        rows.append(dict(architecture=name,parameters=448,active_parameters=active[0],routes=len(arm['routes'])))
    assert architectures['C']['routes'] == [list(x) for x in itertools.combinations(range(4), 2)]
    assert architectures['D']['routes'] == [[0, 1], [0, 2], [0, 3]]
    assert architectures['F']['selector'] == architectures['C']['selector'] == architectures['D']['selector']

    end = 0
    for block in layout['blocks']:
        assert block['offset'] == end
        end += block['bytes']
    assert end == layout['total_bytes'] == 14336
    for key, expected in [('capability_fields', 192), ('global_fields', 496)]:
        offset = 0
        for field in layout[key]:
            assert field['offset'] == offset
            assert field['bytes'] == int(field['type'][1:]) * field['count']
            offset += field['bytes']
        assert offset == expected
        assert len({x['name'] for x in layout[key]}) == len(layout[key])
    assert 5 * (7 + 8 + 8) == 115
    assert 115 * 112 + 5 * 192 + 496 == 14336
    assert len(set(layout['work_counter_names'])) == 24
    assert 5 * 16 + 56 + 30 < 5 * (6 - 2) * 8 + 2 * 8
    assert layout['model_bytes'] == 448 * 8 == 3584
    scratch = sum([3328, 1792, 14336, 16384, 8192, 1024, 768, 128, 384, 448, 4096])
    assert scratch == 50880 <= layout['explicit_temporary_array_ceiling_bytes'] == 65536

    assert proposal['contrasts'] == [['C', 'F'], ['D', 'C'], ['C', 'B'], ['D', 'B'], ['C', 'E'], ['D', 'E']]
    assert proposal['retention_led_contrast'] == ['D', 'E']
    assert len(proposal['contrasts']) * 2 + 3 * 2 == proposal['holm_tests'] == 18
    tree = ast.parse((ROOT / 'research/adaptive_modular_gause_stage5c/metrics.py').read_text())
    groups = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == 'CAL_GROUPS' for target in node.targets))
    assert list(groups) == proposal['retention_endpoint_groups']
    assert len(groups) * 2 == 20
    guards = len(proposal['contrasts']) * 2 * 12 * 20
    assert guards == 2880

    historical_cpu = []
    for path in (ROOT / 'research/adaptive_modular_gause_stage6b/results').rglob('summary.json'):
        historical_cpu.append(json.loads(path.read_text())['cpu_seconds'])
    settings = proposal['settings']
    assert len(historical_cpu) == 150
    assert max(historical_cpu) == settings['old_worst_trajectory_cpu_seconds']
    planning = (settings['design_routine_allowance_seconds'] + settings['preflight_planning_allowance_seconds']
                + settings['analysis_reserve_seconds'] + settings['resource_safety_factor'] * 288
                * settings['planning_modular_cost_multiplier'] * max(historical_cpu))
    assert planning < settings['cpu_ceiling_seconds'] == 7200

    # Verify prior artifacts and conservatively exclude seed literals in all prior text.
    candidates = proposal['environments'] + proposal['initializations']
    seed_pattern = re.compile(r'(?<![0-9])(?:' + '|'.join(map(str, candidates)) + r')(?![0-9])')
    changed = []
    collisions = []
    text_files = text_bytes = 0
    for relative, expected in prior.items():
        path = ROOT / relative
        data = path.read_bytes()
        if relative == 'README.md':
            data = (HERE / 'archive/README-at-4de5214.md').read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            changed.append(relative)
        if b'\0' in data:
            continue
        try:
            text = data.decode('utf8')
        except UnicodeDecodeError:
            continue
        text_files += 1
        text_bytes += len(data)
        if seed_pattern.search(text):
            collisions.append(relative)
    assert not changed, changed
    assert not collisions, collisions
    assert len(prior) == seeds['tracked_files'] == 12213
    assert text_files == seeds['utf8_text_files_scanned']
    assert text_bytes == seeds['text_bytes_scanned']
    assert seeds['neural_runs_executed'] == 0

    for relative, expected in lock['files'].items():
        assert digest(ROOT / relative) == expected, 'Proposal lock changed: ' + relative

    broken = []
    links = 0
    documents = list(HERE.glob('*.md')) + [ROOT / 'README.md']
    for path in documents:
        text = re.sub(r'\$\$[\s\S]*?\$\$', '', path.read_text())
        text = re.sub(r'\$[^$\n]*\$', '', text)
        for value in re.findall(r'\[[^\]]+\]\(([^)]+)\)', text):
            if value.startswith(('https://', 'http://', '#', 'mailto:')):
                continue
            target = unquote(value.split('#', 1)[0])
            destination = path.parent / target
            links += 1
            if destination.resolve() == (HERE / 'verification/design_audit.json').resolve():
                continue  # This audit's own deterministic output is written after checking.
            if not destination.exists():
                broken.append([str(path.relative_to(ROOT)), value])
    assert not broken, broken
    assert not (HERE / 'results').exists(), 'No Stage 7A experiment results are authorized.'
    py_files = [str(x.relative_to(HERE)) for x in HERE.rglob('*.py')]
    assert py_files == ['audit_design.py'], py_files
    return dict(status='passed_static_design_only',base_commit=proposal['base_commit'],
                neural_implementation_present=False,neural_training_runs_executed=0,
                architectures=rows,proposed_trajectories=288,proposed_preflight_trajectories=12,
                primary_tests=18,guard_endpoints=20,planned_guard_rows=guards,
                evidence_bytes=14336,model_bytes=3584,persistent_numerical_payload_bytes=17920,
                scratch_inventory_bytes=scratch,scratch_ceiling_bytes=65536,
                old_reserved_plus_padding_bytes=166,new_ema_plus_extra_module_counters_bytes=176,
                planning_cpu_seconds=planning,cpu_ceiling_seconds=7200,
                modular_runtime_measured=False,empirical_resource_gate_pending=True,
                reporting_environments=proposal['environments'],reporting_initializations=proposal['initializations'],
                prior_files_verified=len(prior),prior_files_modified_except_archived_readme=changed,
                seed_collision_files=collisions,relative_links_checked=links,broken_links=broken,
                locked_files_verified=len(lock['files']),approval_required=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='Save deterministic static audit JSON.')
    args = parser.parse_args()
    result = audit()
    output = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.write:
        (HERE / 'verification/design_audit.json').write_text(output)
    print(output, end='')
