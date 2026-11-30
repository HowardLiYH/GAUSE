# Historical GAUSE experiment catalog

> **Historical implementations; investigation closed.** These scripts and their recorded results are preserved for provenance and independent reproduction. Their older headline interpretations—including universal reward-independent retention, SI as proof of useful specialization and broad superiority—are qualified by the [final reassessment](../research/final_reassessment/REPORT.md). No new experiments are scheduled.

The controlled follow-ups are indexed under [research](../research/README.md). Begin with the current [reproduction guide](../REPRODUCIBILITY.md); the [previous experiment README](../docs/archive/pre-closure-4f1874a/experiments/README.md) preserves its historical findings verbatim.

## Script families and interpretation

| Scripts | Historical purpose | Interpretation now |
|---|---|---|
| [Unified pipeline](exp_unified_pipeline.py), [lambda ablation](exp_lambda_ablation.py), [lambda zero](exp_lambda_zero_real.py) | Affinity concentration across domain configurations | SI describes concentration; the null model and audit prevent treating it as evidence of useful specialization or independent predictive gains. |
| [Capacity division](exp_capacity_division.py), [nonstationary capacity](exp_nonstationary_capacity.py), [oracle assignment](exp_oracle_fixed.py) | Coverage and retention under prescribed memory models | Match total resources and feasible capabilities. Per-learner capacity matching is insufficient; static privileged assignment is not a general performance ceiling. |
| [Function approximation](exp_function_approx_cl.py), [hybrid router](exp_hybrid_router.py), [intra-regime drift](exp_intra_regime_drift.py), [population sizing](exp_population_sizing.py) | Neural or capacity-model follow-ups | Their recorded outcomes do not establish architecture-independent forgetting, universal retention or competition-specific adaptation gains. |
| [Method specialization](exp_method_specialization.py), [MARL comparison](exp_marl_comparison.py) | Method preferences and comparisons in their specified environments | Use each script's feedback, budget and prediction semantics. SI gaps are not equivalent to task-performance superiority. |
| [Latent regime](exp_latent_regime.py), [real gas](exp_real_data_gas.py), [robustness](exp_robustness_sweep.py), [Split-CIFAR](exp_split_cifar_cl.py) | Synthetic latent-regime tests and reported real-dataset studies | Distinguish surrogate runs from real-data runs. These historical results are not the later controlled synthetic neural benchmark, and were not all independently rerun during reassessment. |
| [V3 versus V4](exp_v4_v3_comparison.py), [shared affinity helper](_affinity_update.py) | Historical update-rule comparisons | Component identities and numerical improvements do not establish end-to-end predictive guarantees. |
| [Task performance illustration](exp_task_performance.py) | Synthetic illustrative calculations | This script does not exercise the GAUSE algorithm; its numbers are not algorithm-performance evidence. |

Configuration is **script- and version-specific**. The audit found multiple materially different update loops, so the former claim of one common algorithm/configuration across all experiments should not be used. No implementation has been changed by documentation closure.

## Results and later evidence

Original outputs remain under [results](../results/README.md), with their original numeric values and figures. The later [linear](../research/linear_pilot/RESULTS.md), [neural](../research/neural_pilot/REPORT.md), [quality-gate](../research/quality_gate/REPORT.md), [interference](../research/interference_allocation/REPORT.md) and [privileged](../research/privileged_rollout/REPORT.md) reports explain why the investigated modifications did not establish reliable overall superiority over ordinary matching.

No single command in this directory reproduces the entire investigation. Follow the pinned, stage-specific instructions in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). Existing scripts, raw outputs and historical configuration files are retained unchanged.
