# Reproducing this offline analysis

Use the whole repository checkout and the delivered Stage 5A files. Python 3.12, NumPy 2.3.5, pytest 9.2.0 and matplotlib 3.11.2 were used. No GPU is needed. The [analysis lock](configs/analysis_lock.json) records exact sources, inputs, protocol and timestamp. All six environments and both initializations are inherited; no seeds are selected or generated for a new study.

Run from the repository root. Each command uses one numerical-library thread and one worker. The wrapper charges CPU time and failures against 7,200 seconds; its ledger conservatively carries Stage 5A charges as well. Do not erase historical resource charges or overwrite input artifacts.

Verify the delivered analysis, without training, gradients, new sample identities or audit use:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a1.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a1.verify
```

Run only the seven new offline tests (do not invoke Stage 5A's trajectory/reproduction tests):

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a1.budget .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage5a1/tests
```

Rebuild the descriptive summaries from delivered raw offline comparisons:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a1.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a1.summarize
.venv/bin/python -m research.adaptive_modular_gause_stage5a1.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a1.secondary
```

The secondary scope/decomposition check was added after inspecting the primary outcome. It is labeled descriptive and does not affect candidates, weights or gates. The primary specification and sources remain unchanged.

For an explicit full offline reconstruction into a separate directory, use the provided read-only reconstruction entry point:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage5a1.budget .venv/bin/python -m research.adaptive_modular_gause_stage5a1.reproduce --output-name reproduction_check
```

That optional extra reconstruction was **not executed** during this delivery. It reconstructs the same old evidence/evaluator identities and compares decompressed outputs, not new trajectories. Do not rerun `prepare` over published locks or run the one-time acquisition `scan` over its original output. No command in this guide invokes a learner update.

## Artifacts and meanings

- [Raw competence comparisons](results/raw/competence.jsonl.gz): 14,400 version-specific saved states with four candidates, signed/absolute gap errors, selected expert, reference regret, paired loss statistics, ages, phases and fallback flags.
- [Raw matching comparisons](results/raw/matching.jsonl.gz): all 2,880 states, all six estimated/reference map costs for each candidate, exact incumbent/pointers, primary-subset flag and historical timing check.
- [Competence by environment](results/tables/competence_by_environment.csv) and [matching by environment](results/tables/matching_by_environment.csv): equal-initialization summaries; all six environments remain visible.
- [Paired environment differences](results/tables/paired_environment_differences.csv), [practical gates](results/tables/practical_gates.csv), [strata](results/tables/strata_by_environment.csv), [expert strata](results/tables/expert_strata.csv), [paired variance](results/tables/paired_variance.csv), [age correlations](results/tables/age_correlations_by_environment.csv), [fallbacks](results/tables/fallbacks.csv), and [resource counters](results/tables/resources_by_run.csv).
- [Independent verification](verification/checks.json), [settings audit](verification/settings_audit.json) and [prior-file inventory](verification/prior_files.json).

For subgroup tables, `initializations` states how many initializations actually supplied observations for that subgroup; undefined/missing groups are not converted into perfect performance. Primary overall/matching comparisons have both initializations in every environment. Wrong-gap means are undefined when no wrong selections occur. Stream age is not wall-clock age. Audit bytes remain preserved but are never used as fresh data.

Frozen model weights and discovery examples are read-only. The exact original evaluator probes are reconstructed only for paired reference SE, checked against stored losses, and never supplied to candidate functions. External analysis arrays and outputs consume memory beyond the deployable packed-state payload and are reported separately.
