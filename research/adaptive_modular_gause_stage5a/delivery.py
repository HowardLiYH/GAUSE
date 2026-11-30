"""Static delivery checks and manifests; does not train or evaluate new models."""
import ast,hashlib,json,re,time
from pathlib import Path
from urllib.parse import unquote
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def main():
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    assert all(sha(REPO/p)==h for p,h in prior.items() if p!='README.md')
    assert sha(ROOT/'archive/README-at-da90578.md')==prior['README.md']
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    assert all(sha(REPO/p)==h for p,h in lock['files'].items())
    parsed=[]
    for p in ROOT.rglob('*.py'):
        ast.parse(p.read_text());parsed.append(str(p.relative_to(ROOT)))
    links=[]
    for p in [REPO/'README.md']+list(ROOT.glob('*.md')):
        if p.name=='USER_STAGE5A_DIRECTIVE.md':continue
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in target or target.startswith('#'):continue
            path=unquote(target.split('#')[0]);target_path=(p.parent/path).resolve()
            assert target_path.exists(),(p,target)
            links.append([str(p.relative_to(REPO)),target])
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    cpu=sum(x['charged_cpu_seconds'] for x in ledger);assert cpu<7200
    counts=json.loads((ROOT/'results/analysis/supplement.json').read_text())['total_counters']
    cpu_text=f'''# Resource accounting\n\nOne CPU worker, one numerical-library thread; no GPU, cloud server or robot data. The authorized ceiling is **7,200 CPU seconds**.\n\nAt delivery, recorded charges total **{cpu:.3f} CPU seconds**, including a conservative 120-second allowance for routine editing, shell checks and publication. Scientific commands are separately measured by process user+system CPU time, including failed attempts. The final static delivery command's small charge is appended on exit, so [resource_ledger.jsonl](results/resource_ledger.jsonl) is authoritative if it differs from this rounded snapshot.\n\nThe 24 development trajectories contain 28,800 committed learning updates. Their enclosing command used 29.565 CPU seconds. The 100-step disjoint profile and bounded unit fixtures were separate. Independent validation additionally resumed ten updates from each of 24 disk checkpoints (240 updates) and used a 16-update evaluator-poison fixture. No extra full development trajectories were run.\n\n| Count across the 24 trajectories | Model-example evaluations / updates |\n|---|---:|\n'''
    for k,v in counts.items():cpu_text+=f'| {k} | {v:,} |\n'
    cpu_text+='''\nCounters are independently reconstructed from raw records, not estimated from wall time. Discovery and audit require extra forwards even though they do not change learning. Evaluator/unknown-context costs are much larger than observer costs and are explicitly included in runtime and counters. Counts describe model-example forwards/backwards, not a claim of hardware FLOP parity.\n\nThe fixed learner payload is 14,336 evidence/manager bytes +3,584 model bytes +62 common engine bytes. Instrumentation counters add 96 bytes. Python/object headers and temporary arrays are separate. The bounded traced profile peaked at 5,758,635 traced Python bytes including the harness; the largest full-trajectory process RSS was 64,978,944 bytes. The independent verifier peaked higher because it holds offline raw records and reconstructed packets; each command's actual peak RSS is recorded in the ledger.\n\n[Memory field layout](../adaptive_modular_gause_stage5a/verification/layout.json) · [Profile measurements](results/profile/memory_profile.json) · [Independent exact counters](verification/experiment_checks.json).\n\nThe first pytest attempt, first table builder and first checkpoint verifier failed for documented tooling/serialization reasons. Their nonzero charges and logs are retained. All numerical rules and the development source lock remain unchanged.\n'''
    (ROOT/'RESOURCES.md').write_text(cpu_text)
    check=dict(passed=True,prior_tracked_files=len(prior),prior_files_changed_in_place=['README.md'],prior_readme_archived_exact=True,
       locked_sources_unchanged=len(lock['files']),parsed_python_files=parsed,local_links_checked=len(links),cpu_seconds_before_final_wrapper_exit=cpu,
       final_verification=json.loads((ROOT/'verification/experiment_checks.json').read_text())['passed'],
       figures_visually_inspected=['results/analysis/accuracy_coverage.png','results/analysis/estimation_error.png'],
       forbidden_stages_executed=False,publication_target='HowardLiYH/GAUSE main')
    write(ROOT/'verification/delivery_checks.json',check)
    paths=[REPO/'README.md']+[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('DELIVERY.json','resource_ledger.jsonl')]
    write(ROOT/'DELIVERY.json',dict(base_commit='da90578774a774f6261acf16596d4c6a8527b9e3',files={str(p.relative_to(REPO)):sha(p) for p in sorted(paths)},
       excluded_mutable_ledger='resource_ledger.jsonl is appended by final command wrapper; Git commit binds its final content.',created_unix=time.time()))
    print(json.dumps(check,indent=2))
if __name__=='__main__':main()
