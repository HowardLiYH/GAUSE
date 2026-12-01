"""Finalize resource disclosure and content manifest; no scientific decisions."""
import json
from collections import defaultdict,Counter
from .common import ROOT,REPO,save
from .check_package import check_contract,digest


def main():
    ledger=[json.loads(line) for line in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    charged=sum(r['charged_cpu_seconds'] for r in ledger);assert charged<7200
    measured=sum(r['charged_cpu_seconds'] for r in ledger if 'started_unix' in r)
    peak=max(r.get('child_peak_rss_bytes',0) for r in ledger)
    groups=defaultdict(list);observer=Counter()
    for path in (ROOT/'results/reporting').iterdir():
        r=json.loads((path/'summary.json').read_text());groups[r['identity']['policy'],r['identity']['rule']].append(r)
        observer.update(r['observer_counts'])
    text=['# Stage 6B resource accounting','',
        f'**Charged total: {charged:.6f} CPU-seconds ({charged/60:.2f} CPU-minutes), below the approved 7200-second ceiling.** This includes {measured:.6f} measured scientific child CPU-seconds and a 180-second allowance for routine inspection, editing, metadata/preservation checks, documentation packaging and Git publication. That allowance is not a claim of measured routine CPU. [Complete ledger](results/resource_ledger.jsonl).','',
        f'One worker and one numerical thread were used. Peak recorded child RSS was **{peak:,} bytes ({peak/1024**2:.2f} MiB)** on the recorded macOS machine. No GPU or external data service was used. CPU is child user plus system time, not wall time. [Runtime](verification/runtime.json).','',
        '| Scientific command | CPU-seconds | Exit code |','|---|---:|---:|']
    for r in ledger:
        if 'started_unix' in r:text.append(f"| `{' '.join(r['command'])}` | {r['charged_cpu_seconds']:.6f} | {r['returncode']} |")
    text += ['', 'The first test attempt failed before reporting because checkpoint scalar fixtures needed zero-dimensional arrays and constant statistical vectors needed explicit zero-variance handling. Its cost and log remain included. The subsequent fourteen tests passed. Plot rendering initially built a temporary font cache; that measured cost is included. The later text-only render changed presentation without rerunning figures or experiments.', '',
        '## Learning and verification work', '',
        '| Category | Trajectories or continuations | Committed updates |', '|---|---:|---:|',
        '| Fresh reporting factorial | 144 × 1200 | 172800 |',
        '| Development preflight, fixed previously observed seed pair | 6 × 1200 | 7200 |',
        '| Preflight deterministic checkpoint verification | 6 × 100 | 600 |',
        '| Reporting deterministic checkpoint verification | 6 × 100 | 600 |',
        '| Successful neural unit fixtures | Two one-step pairs and one ten-step pair | 24 |',
        '| Total committed steps, including verification repeats | Not independent reporting samples | 181224 |', '',
        'The failed test attempt raised before its neural fixture commits. Pure QP/statistical tests and all post-analysis computations add CPU but no neural updates. No additional experimental variant was run. Source initialization/probe construction and all legacy evaluator work are charged in the command measurements.', '',
        '## Mean measured cost and learning work by arm', '',
        'Each row averages 24 reporting runs. CPU includes the complete runner and research observers; it is not isolated learner latency or an inference-speed benchmark. Historical example counts can differ across learned trajectories because recipients/eligibility can diverge; the contract and same-state sample selection are matched.', '',
        '| Arm | CPU/run | Historical gradient examples/run | History gradient calls/run | QP calls/run | QP subsets/run |', '|---|---:|---:|---:|---:|---:|']
    for (p,rule),rows in sorted(groups.items()):
        def average(key):return sum(r['resources'][key] for r in rows)/len(rows)
        text.append(f"| {p}/{rule} | {sum(r['cpu_seconds'] for r in rows)/len(rows):.4f} | {average('history_gradient_examples'):.2f} | {average('history_gradient_calls'):.2f} | {average('solver_calls'):.0f} | {average('solver_subsets'):.2f} |")
    text += ['', 'Each reporting trajectory has 1200 current-gradient calls on 16 current examples each. A-GEM computes a concatenated history gradient; GEM computes individual capability means on the same selected total history at identical states. The observer separately recomputes these quantities for diagnostic checks. Inherited scoring/discovery/audit/probe channels and their work remain in [per-run resources](analysis/resources.csv.gz). Equal examples do not imply equal computation.', '',
        '## Retrospective observer work', '', '| Operation | Across 144 reporting trajectories |','|---|---:|']
    for key,value in sorted(observer.items()):text.append(f'| `{key}` | {value:,} |')
    text += ['', 'The observer runs on 17,280 actual update events and calculates gradients only for retrospective interpretation. It never inserts evaluation data into memory. Gradient-example counts imply forward and backward calculations in the inherited NumPy routine; separate forward-only loss checks are listed separately. Full hardware FLOPs are not claimed. Independent verification additionally recomputes twenty endpoints and ten statistical tests, validates geometry at all 17,280 states, checks 57,600 recorded GEM step certificates and compares ten reporting QPs with independent SLSQP solutions; preflight adds ten such QP comparisons.', '',
        '## Persistent and temporary state', '',
        'The two experts retain 448 float64 parameters (3584 bytes), and the packed evidence/manager retains exactly 14,336 bytes. Existing history/owner/count metadata occupies 62 common-engine bytes plus 96 instrumentation-counter bytes; Python objects and external research records are additional process overhead. No persistent gradient/subspace/importance matrix or new learning-state field is added to snapshots. A selected-expert identifier exists only transiently during projection and is removed before the commit.', '',
        'At maximum, H has four rows and 224 columns (7168 bytes); its normalized copy adds another 7168 bytes, the 4×4 Gram is 128 bytes and four dual values are 32 bytes. Current/projected vectors, the active-set candidate list, least-squares workspace and observer copies add more temporary memory. `max_solver_known_array_bytes` is a lower-level array account, not total solver peak. Whole-process peak RSS includes Python, numerical libraries, loaded artifacts and observers.', '',
        'The scalar GEM projection enumerates at most sixteen active subsets, using the unchanged Stage 6A solver. No denominator epsilon, dual margin, Gram ridge, softened constraint or learning-rate change was introduced. A zero direction is counted as an update and as lost progress. Detailed retained energy and zero-direction rates are preserved.', '',
        '## Gate and stopping boundary', '',
        'The prospective estimate used twice the slowest of six complete preflight run costs for all 144 runs, plus 1200 CPU-seconds for analysis/verification and costs already charged: about 2011 seconds, below the 7200-second ceiling. The actual total above includes failures and later exploratory descriptive/packaging work. Stage 6A costs are not relabeled as new Stage 6B spending.', '',
        'Stage 6B is closed. This budget does not authorize more protection experiments or Stage 7A implementation. Stage 7A will require its own approved design, complete parameter/compute/state accounting and resource gate.']
    (ROOT/'RESOURCES.md').write_text('\n'.join(text)+'\n')
    excluded={'verification/artifact_manifest.json','verification/package_checks.json'}
    files=[REPO/'README.md']+[p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix!='.pyc' and p.name!='.DS_Store' and p.relative_to(ROOT).as_posix() not in excluded]
    manifest={p.relative_to(REPO).as_posix():digest(p) for p in sorted(files)}
    save(ROOT/'verification/artifact_manifest.json',dict(algorithm='sha256',excluded=['manifest itself','package status record','bytecode/caches'],files=manifest))
    save(ROOT/'verification/package_checks.json',dict(passed=False,status='Final verification in progress'))
    checks=check_contract()
    save(ROOT/'verification/package_checks.json',dict(passed=True,**checks,artifact_files=len(files),artifact_bytes=sum(p.stat().st_size for p in files),
        charged_cpu_seconds=charged,cpu_ceiling=7200,reporting_trajectories=144,protection_branch_closed=True,stage7a_implemented=False))
    print(json.dumps(dict(passed=True,artifact_files=len(files),charged_cpu_seconds=charged,prior_files=checks['prior_files_preserved'])),flush=True)


if __name__=='__main__':main()
