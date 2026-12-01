# Repository guide

The repository has three reading layers: **current manuscript**, **experimental evidence**, and **historical implementations**. The root README introduces the study; this guide explains where its supporting material lives.

## Current research

| Location | Role |
|---|---|
| [Stage 9B manuscript package](../research/adaptive_modular_gause_stage9b/README.md) | Current PDF, editable manuscript, figures, claim audit and internal critical assessment |
| [Stage 9A final validation](../research/adaptive_modular_gause_stage9a_resolution/README.md) | Completed CLEAR study, data/feature remedy, all reporting artifacts, statistics and resource ledger |
| [Research index](../research/README.md) | Organized entry points to the complete investigation |
| [Reproduction guide](../REPRODUCIBILITY.md) | Correct source snapshot and environment for each study |
| [Visual identity](../assets/learning-allocation/README.md) | New cover and mark, with editable vector sources |

## Experimental packages

Most later packages under `research/` contain their own `README.md`, protocol, implementation, `REPORT.md`, `analysis/`, `results/`, `verification/` and reproduction guide. Names are historical stage identifiers, not separate current products. Exact contents vary by stage; follow the study index rather than assuming one universal runner.

The `*_execution` and `*_resolution` directories hold executed work; their corresponding design packages preserve what was proposed before reporting. Earlier stopped CLEAR packages record data or feature gates, not failed model comparisons. They remain part of the provenance.

## Historical code and supporting files

| Location | Scope |
|---|---|
| [src](../src), [experiments](../experiments/README.md), [scripts](../scripts), [tests](../tests) | Original GAUSE models, historical pipelines and checks |
| [mechlab](../mechlab/README.md) | Initial tabular mechanism audit and pilot |
| [data](../data/README.md), [results](../results/README.md) | Historical dataset descriptions and outputs, separate from later study-local results |
| [paper](../paper/README.md) | Guide to the current paper and the byte-preserved original GAUSE manuscripts |
| [docs/archive](archive/README.md) | Versioned public-document snapshots |
| [CHANGELOG.md](../CHANGELOG.md) | Historical release and investigation notes, not the current conclusion |
| Root `pyproject.toml`, `setup.py`, `requirements.txt`, `Makefile`, `Dockerfile` | Legacy package/build environment; not a universal environment for Stage 7–9 |

The legacy package metadata still describes its original finance-oriented implementation. Its names, dependencies and commands are preserved as historical source. The current public project name is **Learning Allocation**. Use stage-specific environments for reproduction; the new name does not introduce a new package release or algorithm version.

## Why evidence files keep their paths

Imports, replay manifests, source locks and prior verification records refer to these paths. Moving or renaming the study directories would obscure reproduction. This refresh organizes their entry points and archives the previous navigation documents while leaving all experimental implementations, data, results, manuscript contents and resource ledgers unchanged.

The former repository name `GAUSE` also occurs inside historical reports and immutable source URLs. Those strings are retained as part of the original record. Current navigation and clone instructions use `HowardLiYH/learning-allocation`.

## Verify the presentation refresh

The [preservation record](presentation/preservation.json) maps every revised existing document to an exact archived copy at commit `c0b89ad685f168218290ad292a7917e042325b90`. The [read-only verifier](presentation/verify.py) checks all other previously tracked files against that Git snapshot, checks current navigation and confirms that the artwork parses as SVG. It runs no learner and does not change old verification records.

```sh
python3 docs/presentation/verify.py
```

Its output is printed to the terminal. The delivered [verification result](presentation/verification.json) records the publication-time check. Older full-snapshot verifiers should be run in their pinned worktrees, not repaired by changing their expected hashes.
