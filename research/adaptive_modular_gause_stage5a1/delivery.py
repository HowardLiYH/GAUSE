"""Preservation, static delivery and transparent resource accounting; no model run."""
import ast,hashlib,json,re,time
from pathlib import Path
from urllib.parse import unquote
import numpy as np
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    assert all(sha(REPO/p)==h for p,h in prior.items() if p!='README.md')
    assert sha(ROOT/'archive/README-at-27d5380.md')==prior['README.md']
    lock=json.loads((ROOT/'configs/analysis_lock.json').read_text())
    assert all(sha(REPO/p)==h for p,h in lock['files'].items())
    scan=json.loads((ROOT/'results/scan_checks.json').read_text());verified=json.loads((ROOT/'verification/checks.json').read_text());assert verified['passed']
    shapes=[]
    for p in (ROOT.parent/'adaptive_modular_gause_stage5a/results/development').glob('*/checkpoints.npz'):
        with np.load(p,allow_pickle=False) as saved:
            assert saved['evidence'].shape==(120,14336) and saved['evidence'].dtype==np.uint8
            assert saved['theta'].shape==(120,2,224)
        shapes.append(str(p.relative_to(REPO)))
    ledger=[json.loads(x) for x in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    total=sum(x['charged_cpu_seconds'] for x in ledger);carry=ledger[0]['charged_cpu_seconds'];assert total<7200
    text=f'''# Resource accounting\n\nOne worker and one numerical-library thread; CPU only. The new Stage 5A.1 charge at delivery is **{total-carry:.3f} CPU seconds**, including a conservative 120-second allowance for routine reads, editing and publication. The ledger also carries the prior Stage 5A charge of **{carry:.6f} seconds**, giving a combined **{total:.3f} seconds** before the final static wrapper exits. Both interpretations of the 7,200-second ceiling are comfortably satisfied. [The append-only ledger](results/resource_ledger.jsonl) is authoritative for its final small additional command charge.\n\nNo new training, counterfactual parameter updates, optimizer steps, audit queries or sample identities were used. The exact prior evaluator probes were regenerated to compute paired uncertainty, not replaced with newly sampled probes. Tests use numerical fixtures only.\n\n## Offline scan work\n\n| Item | Count |\n|---|---:|\n'''
    for k,v in scan['counters'].items():text+=f'| {k} | {v:,} |\n'
    text+=f'''\nThe scan process peaked at **{scan['peak_rss_bytes']:,} bytes RSS**. Verification/summarization process peaks and actual CPU time are logged per command. These include external checkpoint/probe arrays, output tables, Python/runtime overhead and temporary forward arrays. They are not represented as a 14 KB executable process.\n\n## Proposed estimator storage and work\n\nAll 24 archived arrays retain 120×14,336 evidence bytes and 120×2×224 model parameters; their contents and hashes remain unchanged. On-demand phase/blend estimates read existing EMA, discovery means, version identities and current capability. Additional persistent statistics/samples: **0 bytes**. The packed allowance remains **14,336 bytes**, with model parameters and existing common engine state separately counted as in Stage 5A. The four-candidate offline table is an external analysis artifact, not a deployed cache. Paired covariance is an offline diagnostic; no new covariance field is stored.\n\nPer 1,200-update trajectory, full discovery reassessment costs 8,000 model-example forwards; dormant-only phase/blend reassessment costs 6,080. Both use the existing eight-example discovery blocks at ten-update intervals, no new labels/backwards/updates. Pairwise loss-vector arithmetic uses up to 192 temporary bytes in addition to ordinary forward intermediates.\n\nThe largest prospective incremental forward fractions, relative to the **instrumented inherited learner**, are 9.26%/8.26% for discovery under SGD/A-GEM and 7.04%/6.27% for phase/blend. The denominator includes current prediction, pre/post scoring, current-gradient forwards and any replay forwards, but excludes evaluator/audit/discovery costs. It includes a nonserved-expert prediction and post-update score used for diagnostics. A minimal SGD learner dropping those diagnostic forwards would have 57,600 rather than 86,400 common forward examples; 6,080/57,600 = 10.56%. This secondary accounting qualification is not substituted into the locked gate and does not rescue its failed outcome.\n\n[Exact per-run resource table](results/tables/resources_by_run.csv) · [Packed layout inherited unchanged](../adaptive_modular_gause_stage5a/verification/layout.json).\n\nThe independent verifier recomputed numerical rows and cost formulas without a learner update. No failed scientific command or discarded analysis run occurred. The optional separate-output reconstruction utility is supplied for reproduction and was not executed as an extra analysis during delivery.\n'''
    (ROOT/'RESOURCES.md').write_text(text)
    parsed=[]
    for p in ROOT.rglob('*.py'):
        ast.parse(p.read_text());parsed.append(str(p.relative_to(ROOT)))
    links=[]
    for p in [REPO/'README.md']+list(ROOT.glob('*.md')):
        if p.name=='USER_STAGE5A1_DIRECTIVE.md':continue
        for target in re.findall(r'\]\(([^)]+)\)',p.read_text()):
            if '://' in target or target.startswith('#'):continue
            path=unquote(target.split('#')[0]);assert (p.parent/path).exists(),(p,target)
            links.append([str(p.relative_to(REPO)),target])
    checks=dict(passed=True,prior_files=len(prior),changed_prior_paths=['README.md'],exact_prior_readme_archive=True,
       locked_files_unchanged=len(lock['files']),saved_storage_shapes_checked=len(shapes),local_links_checked=len(links),
       python_files_parsed=parsed,figures_visually_inspected=['comparative_decisions.png','environment_assignment.png'],
       total_charge_before_wrapper_exit=total,new_stage_charge_before_wrapper_exit=total-carry,new_training_updates=0,
       future_policy_started=False,publication_target='HowardLiYH/GAUSE main')
    write(ROOT/'verification/delivery_checks.json',checks)
    paths=[REPO/'README.md']+[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('DELIVERY.json','resource_ledger.jsonl')]
    write(ROOT/'DELIVERY.json',dict(base_commit='27d5380b067f036f4e759c730bca10be646ce294',created_unix=time.time(),
        files={str(p.relative_to(REPO)):sha(p) for p in sorted(paths)},
        mutable_ledger='results/resource_ledger.jsonl is appended at final wrapper exit; its exact content is bound by the Git commit.'))
    print(json.dumps(checks,indent=2))
if __name__=='__main__':main()
