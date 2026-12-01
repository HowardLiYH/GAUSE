"""Finalize resource disclosure and publication manifest; metadata only."""
import json
import platform
import sys
from collections import Counter

from .common import ROOT, REPO, save
from .check_package import check_contract, digest


def main():
    import numpy, scipy, pytest
    save(ROOT/'verification/runtime.json',dict(python=sys.version,platform=platform.platform(),
        machine=platform.machine(),numpy=numpy.__version__,scipy=scipy.__version__,pytest=pytest.__version__,
        numerical_threads=1,workers=1,gpu_used=False))
    ledger=[json.loads(line) for line in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    total=sum(row['charged_cpu_seconds'] for row in ledger)
    assert total<7200
    measured=sum(row['charged_cpu_seconds'] for row in ledger if 'started_unix' in row)
    peak=max(row.get('child_peak_rss_bytes',0) for row in ledger)
    observer=json.loads((ROOT/'analysis/summary.json').read_text())['observer_counts']
    profile=Counter()
    for path in (ROOT/'results/profile').iterdir():
        profile.update(json.loads((path/'summary.json').read_text())['observer_counts'])
    text=['# Stage 6A resource accounting','',
        f'**Charged total: {total:.6f} CPU-seconds ({total/60:.2f} CPU-minutes), below the 7200-second ceiling.** This comprises {measured:.6f} measured scientific child CPU-seconds plus a declared 180-second allowance for routine reading, editing, provenance/package checks and Git publication. The allowance is accounting reserve, not a measured claim about those routine operations. All scientific commands, including tests, profiling, analysis and verification, are in the [ledger](results/resource_ledger.jsonl).', '',
        f'One CPU worker and one numerical thread were used. Maximum recorded child peak RSS was **{peak:,} bytes ({peak/1024**2:.2f} MiB)** on the recorded macOS platform. GPU use, new neural training updates and new training trajectories were all **zero**. CPU time is user plus system child time; it is not wall-clock elapsed time or an estimate of training cost.', '',
        '| Scientific command | CPU-seconds | Exit code |', '|---|---:|---:|']
    for row in ledger:
        if 'started_unix' in row:
            text.append(f"| `{' '.join(row['command'])}` | {row['charged_cpu_seconds']:.6f} | {row['returncode']} |")
    text += ['', 'The four profile runs read already-existing Stage 5C preflight checkpoints. The full diagnostic reads 96 already-existing reporting runs. No failed scientific command is omitted. The original conservative projection was 1578.43 CPU-seconds including reserve, well below the ceiling. [Profile gate](verification/profile.json).', '',
        '## Observer work, separate from learner computation', '',
        'The offline observer deliberately calculates both separate and aggregate historical gradients at identical states. Their example counts are equal within each route; calculating both for comparison doubles that historical work in the observer. It does not give a proposed learner extra replay examples. The probe observer is much more expensive in examples than the small mathematical projection. The table counts work by operation; repeated references are not new training observations.', '',
        '| Counted operation | Four existing-run profiles | 96-run offline diagnostic |', '|---|---:|---:|']
    for key in sorted(set(observer)|set(profile)):
        text.append(f'| `{key}` | {profile[key]:,} | {observer.get(key,0):,} |')
    text += ['', 'Current-gradient and history-gradient example counts each imply their corresponding forward/backward evaluation in the inherited NumPy differentiation routine. Additional selected-expert training-loss checks evaluate 32 examples per saved state (two experts × 16); recorded postscore checks evaluate eight. Probe forward-only calls and probe-gradient example counts are listed separately. Array loading, evidence validation, sampling, QP verification and linear algebra are included in measured CPU/RSS, not represented as a claim of exact hardware FLOPs.', '',
        'The diagnostic QP enumerates at most sixteen subsets per state. The offline count records the number actually considered. The independent verification additionally checks all 11,424 KKT certificates and compares 24 fixed real-state solutions with SciPy SLSQP; the eight numerical tests include further synthetic vector problems. These are mathematical tests, not neural experiments.', '',
        '## Stored model, evidence and temporary work', '',
        'The preserved architecture has 448 float64 expert parameters (3584 bytes). Its packed evidence/manager allocation is 14,336 bytes, with seven replay observations per capability and separate assessment channels. Learner history/counters, Python objects, copies and diagnostic outputs are not silently included in either figure; process RSS and source checkpoints retain their actual overhead.', '',
        'For one selected expert, a maximum four-row × 224-coordinate float64 historical-gradient matrix occupies 7168 bytes. A 4×4 Gram matrix occupies 128 bytes and four dual values occupy 32 bytes. Current/aggregate/projected vectors, normalized copies, active-set candidate arrays, restored model/state copies, probes and numerical-library temporaries add more memory. These lower-level array sizes are not a total peak-memory claim. No gradient/subspace state is installed persistently in a learning policy.', '',
        'A future A-GEM/GEM comparison must match historical observations while separately charging multiple gradient calls, QP work and temporary memory. The Stage 7A designs match 448 expert parameters initially; router parameters, composition heads, activation work, training allocation and protection overhead remain explicit additional resources. Sparse activation alone is not proof of equal or smaller learning computation.', '',
        '## Scope and budget boundary', '',
        'This account covers Stage 6A only; it does not relabel prior Stage 5C training as new expenditure or new evidence. The proposed Stage 6B 144 trajectories are unexecuted and have no measured runtime here. Any approved new stage must profile and pass its own complete budget gate before reporting.']
    (ROOT/'RESOURCES.md').write_text('\n'.join(text)+'\n')
    excluded={'verification/artifact_manifest.json','verification/package_checks.json'}
    files=[REPO/'README.md']+[p for p in ROOT.rglob('*') if p.is_file() and
        '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.suffix!='.pyc' and
        p.name!='.DS_Store' and p.relative_to(ROOT).as_posix() not in excluded]
    manifest={p.relative_to(REPO).as_posix():digest(p) for p in sorted(files)}
    save(ROOT/'verification/artifact_manifest.json',dict(algorithm='sha256',
        excluded=['manifest itself','package status record','bytecode/caches'],files=manifest))
    save(ROOT/'verification/package_checks.json',dict(passed=False,status='Final verification in progress'))
    checks=check_contract()
    save(ROOT/'verification/package_checks.json',dict(passed=True,**checks,artifact_files=len(files),
        artifact_bytes=sum(p.stat().st_size for p in files), charged_cpu_seconds=total,
        cpu_ceiling_seconds=7200, new_training_updates=0, new_learning_policies=0,
        stage6b_executed=False,stage7a_implemented=False))
    print(json.dumps(dict(passed=True,artifact_files=len(files),charged_cpu_seconds=total)))


if __name__=='__main__':
    main()
