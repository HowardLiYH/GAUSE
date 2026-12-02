# Visual explanations

Four original SVGs support the README and academic page. They use the project's navy/teal/amber palette and retain the root MIT license. The first three are conceptual illustrations; the fourth renders existing experimental evidence.

| Visual | Meaning and source |
|---|---|
| [Architecture comparison](architectures.svg) | A, F, C and D from the [synthetic architecture contract](../../../research/adaptive_modular_gause_stage7a/ARCHITECTURE.md) and [executed study](../../../research/adaptive_modular_gause_stage7a_execution/REPORT.md). Each has 448 stored expert parameters. A has 448 active; the selected F/C/D paths have 224 active. This is not the CLEAR head-width specification, and no router parameters are omitted from a learned-router comparison: G is not depicted. |
| [One learning round](learning-round.svg) | Conceptual causal ordering. Prediction precedes current feedback. C/F choose learning paths using permitted EMA feedback; G retains pre-feedback top-2 sets and uses their batch union. A-GEM replay/protection remains study-specific. Independent evaluation does not feed the learner. |
| [Batch union](batch-union.svg) | A two-example illustration: routes {0,1} and {2,3} expose all four experts. It is not observed data or a probability model fitted to 96.1%. The measurement comes from the [learned-routing report](../../../research/adaptive_modular_gause_stage7b_execution/REPORT.md). |
| [CLEAR update heatmap](clear-updates.svg) | Fraction of actual nonzero changes in each module per recorded episode, split by SGD/A-GEM. The builder checks all 95,664 saved update records in all 48 C reporting trajectories and matches their original summaries and hashes. Includes the prefix. No model is fitted or evaluated. |

The heatmap's [counts and source manifest](clear-update-counts.json) records every source file and SHA-256, denominators and episode counts. It uses the scientific snapshot `c030fd1febe69e87e31d3a85cf92a84981189884`; those source bytes remain unchanged.

Teal indicates a selected contribution in the conceptual architecture diagram and a 100% actual-change fraction in the explicitly labeled heatmap. It does not represent semantic specialization, positive transfer or retained competence. The synthetic and CLEAR observations are separate settings, not a matched causal contrast. D/C changes both sharing and route count; the causes of CLEAR's single-path training remain unresolved.

Rebuild from the repository root with Python, NumPy and Matplotlib:

```sh
python3 tools/publication/build_explainers.py
```

The builder reads the saved JSON/GZIP traces, writes only presentation assets and copies the SVGs into `site/static/images/explainers/`. It never imports a learner or invokes an experiment. Original statistical figures, manuscript, video and inspection release remain unchanged.
