# mechlab: mechanism-level experiments for GAUSE

> **Historical material — research closed on 30 November 2026.** This is the preserved tabular framework description. Its old branch, commands, test counts and “not done yet” list describe that checkpoint. Later neural studies were completed; the broader M1–M6 program ended before comprehensive coverage. Commands below are historical reproduction references, not scheduled work.
>
> Read the [final reassessment](../research/final_reassessment/REPORT.md), [mathematical counterexamples](../research/final_reassessment/MATHEMATICS.md) and [current documentation index](../docs/README.md). The historical text below is preserved; its claims and next steps are not current endorsements.

An isolated research workspace on branch `research/mechanism-investigation`.
Upstream code under `src/` and `experiments/` is not modified; the reference commit
is `68882617cebdcf480d1320eb6bc227961e9f2b9c`.

The protocol is in [`docs/mechanism_investigation/PROTOCOL.md`](../docs/mechanism_investigation/PROTOCOL.md).

## Layout

| File | Purpose |
| --- | --- |
| `envs.py` | Synthetic streams E1 to E12: recurrence, drift, imbalance, heterogeneity, transfer, label noise |
| `learner.py` | Capacity-bounded slot learner (M0) and method-selection policies (M1) |
| `engine.py` | GAUSE with swappable M2 to M5 and serving rule, plus the matched baselines; metrics and resource accounting |
| `suites.py` | Named grids: `smoke`, `pilot`; development and held-out environment definitions |
| `run.py` | Resumable parallel runner; writes `runs.jsonl`, `configs.json`, `manifest.json` |
| `report.py` | Bootstrap intervals and paired differences |
| `reproduce_upstream.py` | Checks the reference port against the upstream script on its own stream |
| `audit/` | Scripts behind every number in the mathematical and implementation audit |
| `tests/` | 44 tests: affinity mathematics, memory, policies, budgets, determinism, reproduction |

## Run

Requires Python 3.9+, numpy, scipy, pytest. No GPU.

```bash
python -m pytest mechlab/tests -q                 # 44 tests, about 20 s
python -m pytest mechlab/tests -q -m "not slow"   # skip the upstream reproduction
python -m mechlab.reproduce_upstream              # upstream vs port, side by side
python -m mechlab.run --suite smoke --seeds 3
python -m mechlab.run --suite pilot --seeds 20 --workers 2 --out mechlab/results/pilot
python -m mechlab.report --in mechlab/results/pilot --ref gause_ref
python mechlab/audit/audit1.py .                  # audit scripts take the repo root
```

Re-running a `mechlab.run` command resumes: finished runs are skipped. Filters:
`--only-env E6`, `--only-algo m4_`.

## Traceability

Each line of `runs.jsonl` carries a run id, the environment and algorithm ids, the
seed, the commit, the runtime and the resource counters (`updates`, `evals`,
`slots`, `evictions`). `configs.json` maps ids to full configurations.
`manifest.json` records the command, commit, dirty flag, library versions and
hardware for every invocation. The run id is a hash of protocol version,
environment configuration, algorithm configuration and seed.

Environment and algorithm randomness come from separate seed streams. For a given
seed index every algorithm sees the identical stream.

## Measured cost

Two cores (Intel Xeon 2.1 GHz), 7 GB RAM: 0.23 s per 1,920-step GAUSE run, 0.13 to
0.16 s per baseline run; the 14,560 pilot runs took 27 minutes wall time.

## Not done yet

- M6.4 neural learners (MLP on CPU, CNN on Colab). They follow algorithm selection.
  PyTorch is not a dependency of this package.
- Candidates listed as "not yet implemented" in the protocol.
- Hyperparameter tuning. The pilot uses one untuned default per candidate.
