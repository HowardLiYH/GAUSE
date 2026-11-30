# GAUSE data scope and historical sources

> **The repository contains both real-data materials and synthetic experiments.** The original blanket statement that all research used “100% real-world data” is superseded. The experimental investigation is closed; see the [final reassessment](../research/final_reassessment/REPORT.md).

## Historical domain inventory

The earlier documentation identifies Bybit financial data, FRED commodity prices, Open-Meteo weather/solar/air-quality data and NYC TLC traffic data. Files and collection scripts are preserved. The [original data README](../docs/archive/pre-closure-4f1874a/data/README.md) retains the reported counts, filenames, dates and download commands; the [historical data manifest](REAL_DATA_MANIFEST.md) retains an earlier four-domain inventory.

Those inventories describe their own snapshots and contain differing counts and dates. Documentation closure did not re-download or reauthenticate these sources. Availability of real datasets does not demonstrate that every associated pipeline used them to measure predictive performance: the audit identified synthetic or illustrative performance calculations in some historical scripts. See the [implementation audit](../research/initial_review/audit/02_math_and_implementation_audit.md).

Historical gas-sensor and image-benchmark scripts are cataloged in [experiments](../experiments/README.md). Their data requirements and surrogate/real-data modes belong to those experiments, not to the final neural mechanism benchmark.

## Controlled synthetic research

The later tabular, linear and neural studies use generated task streams. The final neural experiment uses labeled regression tasks with related task families, recurring blocks and a specified drift intervention. It does not use real robots, physical world-model transitions or the six-domain dataset collection. Its assessment and evaluation data are separately generated as described in the [privileged diagnostic protocol](../research/privileged_rollout/PROTOCOL.md).

For the correct study version and data contract, use the [research index](../research/README.md) and [reproduction guide](../REPRODUCIBILITY.md). All previous dataset files and experimental data artifacts remain unchanged.
