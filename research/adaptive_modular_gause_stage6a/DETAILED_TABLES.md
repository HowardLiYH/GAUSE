# Complete saved-state diagnostic tables

Generated from [capability_summaries.json](analysis/capability_summaries.json). Rates are run-conditional fractions, averaged over available initializations within an environment and then environments. They are not pooled ratios. Each cancellation/mismatch value shows the contributing environment count **n**, which can be smaller than twelve. The JSON provides descriptive t intervals and all additional metrics; [environment rows](analysis/environment_capabilities.csv.gz) retain individual outcomes.

**Eligible** means the selected expert has the inactive capability’s historical protection obligation. Replay count and cancellation condition on sampled capability states. **Mismatch** conditions on sample-compatible A-GEM directions and measures independent probe-gradient conflict. **Actual damage** measures selected-expert finite-step probe loss increase over all inactive observations, including non-holder updates; it is not population forgetting. For SGD source states, sampling and A-GEM/GEM projections are hypothetical diagnostics; actual damage still uses the recorded SGD direction.

Capabilities are A0/B/C/D/A1. No inactive capability exists during common A0 acquisition, so it has no capability row. Its states remain in the geometric summaries. Phase definitions and limitations are in [OFFLINE_PROTOCOL.md](OFFLINE_PROTOCOL.md).

## balanced / sgd source trajectories

| Phase | Capability | Observations/run | Eligible | Replay count | Cancellation (n) | Mismatch (n) | Actual damage |
|---|---|---:|---:|---:|---:|---:|---:|
| all | A0 | 90.00 | 54.68% | 7.00 | 31.10% (12) | 34.61% (12) | 52.73% |
| all | B | 80.00 | 49.43% | 7.00 | 35.09% (12) | 35.72% (12) | 51.82% |
| all | C | 80.00 | 25.05% | 7.00 | 1.19% (12) | 58.26% (12) | 54.17% |
| all | D | 70.00 | 16.01% | 7.00 | 1.07% (12) | 64.80% (12) | 56.79% |
| all | A1 | 60.00 | 65.97% | 7.00 | 40.31% (12) | 37.34% (12) | 59.17% |
| initial_BCD | A0 | 30.00 | 31.94% | 7.00 | 0.00% (12) | 47.87% (12) | 52.22% |
| initial_BCD | B | 20.00 | 2.08% | 7.00 | 0.00% (1) | 90.00% (1) | 49.79% |
| initial_BCD | C | 10.00 | 95.83% | 7.00 | 0.00% (12) | 57.08% (12) | 70.00% |
| A1_acquisition | A0 | 10.00 | 96.25% | 7.00 | 34.58% (12) | 27.39% (12) | 51.25% |
| A1_acquisition | B | 10.00 | 99.58% | 7.00 | 35.65% (12) | 36.28% (12) | 55.83% |
| A1_acquisition | C | 10.00 | 0.42% | 7.00 | 0.00% (1) | 100.00% (1) | 50.00% |
| A1_acquisition | D | 10.00 | 3.75% | 7.00 | 0.00% (1) | 66.67% (1) | 41.25% |
| A1_dormant | A0 | 30.00 | 34.72% | 7.00 | 33.13% (12) | 16.12% (12) | 46.11% |
| A1_dormant | B | 30.00 | 33.33% | 7.00 | 47.92% (12) | 40.95% (12) | 53.47% |
| A1_dormant | C | 30.00 | 33.33% | 7.00 | 2.50% (12) | 59.79% (12) | 50.97% |
| A1_dormant | D | 30.00 | 33.33% | 7.00 | 2.50% (12) | 64.58% (12) | 62.50% |
| A1_dormant | A1 | 40.00 | 50.00% | 7.00 | 38.96% (12) | 39.99% (12) | 57.50% |
| A1_return | A0 | 10.00 | 100.00% | 7.00 | 42.50% (12) | 33.07% (12) | 65.42% |
| A1_return | B | 10.00 | 95.83% | 7.00 | 28.33% (12) | 40.52% (12) | 62.08% |
| A1_return | C | 10.00 | 0.00% | — | — | — | 58.75% |
| A1_return | D | 10.00 | 4.17% | 7.00 | 20.00% (1) | 25.00% (1) | 47.92% |
| late_A0_B | A0 | 10.00 | 95.83% | 7.00 | 45.83% (12) | 43.80% (12) | 62.92% |
| late_A0_B | B | 10.00 | 95.83% | 7.00 | 30.42% (12) | 17.94% (12) | 36.67% |
| late_A0_B | C | 20.00 | 2.08% | 7.00 | 0.00% (1) | 70.00% (1) | 50.83% |
| late_A0_B | D | 20.00 | 2.08% | 7.00 | 20.00% (1) | 75.00% (1) | 60.42% |
| late_A0_B | A1 | 20.00 | 97.92% | 7.00 | 42.08% (12) | 35.09% (12) | 62.50% |

## balanced / agem source trajectories

| Phase | Capability | Observations/run | Eligible | Replay count | Cancellation (n) | Mismatch (n) | Actual damage |
|---|---|---:|---:|---:|---:|---:|---:|
| all | A0 | 90.00 | 54.58% | 7.00 | 34.61% (12) | 39.43% (12) | 50.56% |
| all | B | 80.00 | 49.32% | 7.00 | 40.62% (12) | 44.41% (12) | 51.30% |
| all | C | 80.00 | 25.16% | 7.00 | 1.19% (12) | 65.67% (12) | 54.84% |
| all | D | 70.00 | 16.13% | 7.00 | 2.16% (12) | 65.53% (12) | 55.65% |
| all | A1 | 60.00 | 64.58% | 7.00 | 47.92% (12) | 49.10% (12) | 59.10% |
| initial_BCD | A0 | 30.00 | 31.94% | 7.00 | 0.00% (12) | 50.14% (12) | 49.17% |
| initial_BCD | B | 20.00 | 2.08% | 7.00 | 0.00% (1) | 100.00% (1) | 48.96% |
| initial_BCD | C | 10.00 | 95.83% | 7.00 | 0.00% (12) | 63.33% (12) | 72.08% |
| A1_acquisition | A0 | 10.00 | 96.25% | 7.00 | 48.33% (12) | 25.92% (12) | 42.92% |
| A1_acquisition | B | 10.00 | 99.58% | 7.00 | 41.53% (12) | 51.76% (12) | 53.75% |
| A1_acquisition | C | 10.00 | 0.42% | 7.00 | 0.00% (1) | 0.00% (1) | 48.75% |
| A1_acquisition | D | 10.00 | 3.75% | 7.00 | 22.22% (1) | 57.14% (1) | 37.08% |
| A1_dormant | A0 | 30.00 | 34.72% | 7.00 | 41.46% (12) | 23.82% (12) | 47.22% |
| A1_dormant | B | 30.00 | 33.33% | 7.00 | 47.08% (12) | 46.59% (12) | 54.17% |
| A1_dormant | C | 30.00 | 33.33% | 7.00 | 2.50% (12) | 67.08% (12) | 52.36% |
| A1_dormant | D | 30.00 | 33.33% | 7.00 | 2.50% (12) | 65.42% (12) | 62.36% |
| A1_dormant | A1 | 40.00 | 50.00% | 7.00 | 45.21% (12) | 49.92% (12) | 57.50% |
| A1_return | A0 | 10.00 | 99.17% | 7.00 | 49.27% (12) | 42.60% (12) | 62.92% |
| A1_return | B | 10.00 | 95.00% | 7.00 | 37.71% (12) | 49.67% (12) | 57.08% |
| A1_return | C | 10.00 | 0.83% | 7.00 | 0.00% (1) | 0.00% (1) | 54.17% |
| A1_return | D | 10.00 | 5.00% | 7.00 | 50.00% (2) | 60.00% (2) | 45.42% |
| late_A0_B | A0 | 10.00 | 95.83% | 7.00 | 35.42% (12) | 46.56% (12) | 60.00% |
| late_A0_B | B | 10.00 | 95.83% | 7.00 | 38.75% (12) | 21.89% (12) | 39.17% |
| late_A0_B | C | 20.00 | 2.08% | 7.00 | 0.00% (1) | 90.00% (1) | 53.33% |
| late_A0_B | D | 20.00 | 2.08% | 7.00 | 40.00% (1) | 66.67% (1) | 60.00% |
| late_A0_B | A1 | 20.00 | 93.75% | 7.00 | 51.46% (12) | 49.02% (12) | 62.29% |

## nonempty / sgd source trajectories

| Phase | Capability | Observations/run | Eligible | Replay count | Cancellation (n) | Mismatch (n) | Actual damage |
|---|---|---:|---:|---:|---:|---:|---:|
| all | A0 | 90.00 | 75.42% | 5.90 | 34.48% (12) | 32.91% (12) | 54.58% |
| all | B | 80.00 | 72.81% | 5.67 | 38.97% (12) | 32.00% (12) | 54.74% |
| all | C | 80.00 | 72.86% | 5.49 | 38.77% (12) | 31.84% (12) | 53.02% |
| all | D | 70.00 | 2.44% | 7.00 | 0.00% (4) | 49.14% (4) | 52.98% |
| all | A1 | 60.00 | 77.78% | 5.51 | 37.42% (12) | 38.73% (12) | 58.54% |
| initial_BCD | A0 | 30.00 | 65.28% | 7.00 | 15.39% (12) | 37.92% (12) | 51.67% |
| initial_BCD | B | 20.00 | 49.79% | 7.00 | 41.02% (12) | 33.00% (12) | 56.67% |
| initial_BCD | C | 10.00 | 0.00% | — | — | — | 53.33% |
| A1_acquisition | A0 | 10.00 | 91.25% | 5.28 | 36.53% (12) | 31.14% (12) | 48.33% |
| A1_acquisition | B | 10.00 | 91.25% | 5.27 | 32.36% (12) | 28.25% (12) | 47.92% |
| A1_acquisition | C | 10.00 | 91.25% | 5.45 | 42.87% (12) | 36.95% (12) | 57.08% |
| A1_acquisition | D | 10.00 | 8.75% | 7.00 | 0.00% (4) | 48.06% (4) | 42.50% |
| A1_dormant | A0 | 30.00 | 66.67% | 5.49 | 40.42% (12) | 21.96% (12) | 55.28% |
| A1_dormant | B | 30.00 | 66.67% | 5.38 | 47.29% (12) | 38.38% (12) | 60.83% |
| A1_dormant | C | 30.00 | 66.67% | 5.52 | 33.54% (12) | 26.82% (12) | 49.44% |
| A1_dormant | D | 30.00 | 0.00% | — | — | — | 55.42% |
| A1_dormant | A1 | 40.00 | 70.83% | 5.49 | 34.58% (12) | 40.78% (12) | 57.81% |
| A1_return | A0 | 10.00 | 91.67% | 5.44 | 43.75% (12) | 31.73% (12) | 58.75% |
| A1_return | B | 10.00 | 91.67% | 5.26 | 34.58% (12) | 38.70% (12) | 55.83% |
| A1_return | C | 10.00 | 91.67% | 5.30 | 42.50% (12) | 45.04% (12) | 60.42% |
| A1_return | D | 10.00 | 8.33% | 7.00 | 0.00% (2) | 50.00% (2) | 43.75% |
| late_A0_B | A0 | 10.00 | 100.00% | 5.39 | 49.17% (12) | 47.79% (12) | 63.33% |
| late_A0_B | B | 10.00 | 100.00% | 5.48 | 30.42% (12) | 20.02% (12) | 38.33% |
| late_A0_B | C | 20.00 | 100.00% | 5.44 | 40.83% (12) | 28.87% (12) | 52.50% |
| late_A0_B | D | 20.00 | 0.00% | — | — | — | 59.17% |
| late_A0_B | A1 | 20.00 | 91.67% | 5.42 | 44.79% (12) | 33.30% (12) | 60.00% |

## nonempty / agem source trajectories

| Phase | Capability | Observations/run | Eligible | Replay count | Cancellation (n) | Mismatch (n) | Actual damage |
|---|---|---:|---:|---:|---:|---:|---:|
| all | A0 | 90.00 | 76.34% | 5.86 | 38.12% (12) | 37.20% (12) | 52.36% |
| all | B | 80.00 | 73.85% | 5.61 | 44.16% (12) | 40.31% (12) | 55.26% |
| all | C | 80.00 | 73.85% | 5.42 | 42.17% (12) | 40.32% (12) | 53.70% |
| all | D | 70.00 | 1.31% | 7.00 | 0.00% (3) | 82.46% (3) | 53.93% |
| all | A1 | 60.00 | 80.56% | 5.44 | 43.75% (12) | 46.84% (12) | 59.17% |
| initial_BCD | A0 | 30.00 | 65.42% | 7.00 | 21.26% (12) | 40.59% (12) | 48.33% |
| initial_BCD | B | 20.00 | 50.00% | 7.00 | 44.58% (12) | 49.07% (12) | 57.29% |
| initial_BCD | C | 10.00 | 0.00% | — | — | — | 53.33% |
| A1_acquisition | A0 | 10.00 | 95.00% | 5.29 | 43.00% (12) | 35.02% (12) | 44.58% |
| A1_acquisition | B | 10.00 | 95.00% | 5.27 | 38.73% (12) | 42.81% (12) | 45.00% |
| A1_acquisition | C | 10.00 | 95.00% | 5.44 | 44.83% (12) | 44.24% (12) | 55.42% |
| A1_acquisition | D | 10.00 | 5.00% | 7.00 | 0.00% (3) | 85.19% (3) | 44.58% |
| A1_dormant | A0 | 30.00 | 66.67% | 5.42 | 43.96% (12) | 29.73% (12) | 54.72% |
| A1_dormant | B | 30.00 | 66.67% | 5.30 | 49.38% (12) | 42.66% (12) | 63.33% |
| A1_dormant | C | 30.00 | 66.67% | 5.46 | 37.71% (12) | 32.68% (12) | 49.72% |
| A1_dormant | D | 30.00 | 0.00% | — | — | — | 55.83% |
| A1_dormant | A1 | 40.00 | 72.92% | 5.42 | 44.03% (12) | 46.03% (12) | 57.71% |
| A1_return | A0 | 10.00 | 95.83% | 5.45 | 45.83% (12) | 41.58% (12) | 56.67% |
| A1_return | B | 10.00 | 95.83% | 5.25 | 40.42% (12) | 44.86% (12) | 51.25% |
| A1_return | C | 10.00 | 95.83% | 5.30 | 48.75% (12) | 56.32% (12) | 65.00% |
| A1_return | D | 10.00 | 4.17% | 7.00 | 0.00% (1) | 40.00% (1) | 46.25% |
| late_A0_B | A0 | 10.00 | 100.00% | 5.32 | 45.00% (12) | 46.28% (12) | 60.83% |
| late_A0_B | B | 10.00 | 100.00% | 5.42 | 40.83% (12) | 19.94% (12) | 41.25% |
| late_A0_B | C | 20.00 | 100.00% | 5.37 | 43.96% (12) | 38.01% (12) | 53.33% |
| late_A0_B | D | 20.00 | 0.00% | — | — | — | 59.58% |
| late_A0_B | A1 | 20.00 | 95.83% | 5.41 | 44.58% (12) | 47.20% (12) | 62.08% |

## All-phase geometric summaries

These average all saved states in each source arm, including states without eligible history. Retained energy is ||v||²/||g||²; by cone-projection geometry it also equals relative first-order current descent. A-GEM/GEM at SGD source states are hypothetical.

| Source arm | A-GEM retained energy | GEM retained energy | Any individual A-GEM violation | GEM near-zero | Mean active constraints |
|---|---:|---:|---:|---:|---:|
| balanced/agem | 87.93% | 85.29% | 44.36% | 0.00% | 0.963 |
| balanced/sgd | 94.68% | 92.41% | 38.55% | 0.00% | 0.725 |
| nonempty/agem | 93.10% | 87.42% | 60.75% | 0.00% | 1.189 |
| nonempty/sgd | 96.26% | 91.57% | 54.83% | 0.00% | 0.964 |
