# Stage 6A: capability-specific protection diagnosis

**Complete — offline analysis and design only, 30 November 2026.** Aggregate protection does conceal individual sampled-capability conflicts. However, separate constraints do not remove the mismatch between small replay samples and independent evaluation. The evidence motivates **one optional, separately approved GEM experiment**, not a claim that GEM repairs retention. Fine-grained and shared-module architecture development is the next major milestone and does not depend on that experiment succeeding or being run.

No new neural training, trajectory continuation, GEM learning policy, learned router or shared expert was implemented. The numerical projection helper operates on saved-state gradient vectors only. [Recommendation](RECOMMENDATION.md), [design review](DESIGN_REVIEW.md), [conditional Stage 6B protocol](STAGE6B_PROPOSED_PROTOCOL.md), [Stage 7A roadmap](ROADMAP.md).

## Evidence and observation contract

The source is Stage 5C at `ca57925f81a889651db2c3d71b4bc889e4eaf4c6`. Its calibration prediction improvements remain **14.63% with SGD and 19.49% with A-GEM**, with all twelve environments improving under each rule. Its complete prediction/retention criterion still fails: principally, both served and population-best A1 retention before recurrence. Balanced matching remains the working reference; nonempty matching remains a promising comparator. This diagnosis does not reclassify any completed result. [Preserved Stage 5C report](../adaptive_modular_gause_stage5c/REPORT.md).

We inspected all **96 saved calibration trajectories** for balanced/nonempty allocation × SGD/A-GEM × twelve environments × two initializations. There are **11,424 usable state/update observations** and **36,480 previously observed inactive-capability observations**. All 115,200 original update records support membership/count analysis. The primary window is A1 dormancy, after its first acquisition and before its first recurrence: next-update indices 500–899, forty saved states per trajectory. Other capabilities and phases are included in the [complete tables](DETAILED_TABLES.md).

At each saved state, the diagnostic reconstructs the exact already-used minibatch and existing replay selection, checks them against the trace, and computes current, historical and independent probe gradients. The actual recorded SGD/A-GEM update is evaluated through a temporary parameter expression for one-step losses. Those parameters are never committed or reused as a subsequent state. The individual-constraint GEM direction is a vector calculation only: **no GEM finite-step losses or GEM trajectories are generated**.

Checkpoints occur every ten updates. The nine intervening parameter states and their exact gradients are unavailable; we did not regenerate them. The terminal checkpoint has no next recorded update. The same fixed 2048-example-per-capability probes as Stage 5C are retrospective observers, never learning inputs. [Fixed offline protocol](OFFLINE_PROTOCOL.md), [source lock](configs/source_lock.json).

Unless labeled as exact pooled counts or pooled quantiles, percentages below are computed within each run's stated condition, averaged over its two initializations, then over the twelve independent environments. They are **not ratios of pooled checkpoint counts**. Conditional metrics omit empty run conditions; the detailed tables state the number of contributing environments. Descriptive t intervals use environment means, not checkpoints as independent replications. These adaptively investigated calibration data are not a fresh confirmatory test.

## A1 membership, exposure and version consistency

At the end of initial A1 acquisition, the last-fifty-update historical recipient agrees with the evaluator-best expert in **24/24 runs in every arm**. In nonempty A-GEM, expert 0 is that recipient in 23/24 runs. Its A1 protection obligation persists throughout the dormant interval. At saved dormant states, the historical recipient agrees with the independently best A1 expert **99.58%** of the time under nonempty A-GEM, versus **84.58%** under balanced A-GEM. This supports the proxy in the focal case; it does not prove a general ownership theorem.

The holder receives more competing work under nonempty allocation. The following are exact full-trace counts, over 24 A-GEM trajectories and 2400 updates per current capability during dormancy:

| Current capability | Balanced: updates to A1 holder | Nonempty: updates to A1 holder | Nonempty: updates actually sampling A1 |
|---|---:|---:|---:|
| B | 2300 | 2300 | 2300 |
| A0 | 2400 | 2300 | 2300 |
| C | 0 | 2300 | 2300 |
| D | 100 | 100 | 100 |
| Total | 4800 / 9600 | 7000 / 9600 | 7000 / 9600 |

Thus A1 is actually represented whenever its holder is updated in these A-GEM traces. The analogous holder-update totals are 4800 for balanced SGD and 6800 for nonempty SGD; SGD uses no replay. Hypothetical replay/projection diagnostics at SGD states must not be mistaken for SGD's executed behavior. [All arms and activity counts](analysis/a1_update_activity.json), [membership totals](analysis/full_A1_membership.json).

At saved eligible dormant states, nonempty A-GEM samples a mean **5.42 A1 examples**, compared with **7.00** for balanced A-GEM. No eligible A1 state omits its sample. Seven examples are retained, all from the last A1 training minibatch, indexed 499; the later A0 visit does not overwrite A1's versioned evidence. Mean sampled age is 154.33 updates for nonempty A-GEM and 102.25 for balanced A-GEM, conditional on the holder being selected. This difference reflects the timing of holder updates, not different A1 storage rules.

The generator draws independent examples within a minibatch: sharing a source batch is not itself evidence of correlated examples. Nevertheless, five to seven fixed observations give limited distribution coverage. Version consistency and presence do not establish representativeness. The audit checks **584,072 actually sampled example references** and **336,000 stored replay references** against the original capability schedule; no A0/A1 contamination or assessment-channel training samples were found. [Version and aggregation checks](verification/analysis_checks.json).

## Aggregate compatibility conceals individual conflicts

Let g denote the current gradient, h the sampled A1 gradient, and v_A the A-GEM direction at a saved state. The update is theta−.03v, so hᵀv<0 predicts increasing sampled A1 loss. A-GEM constrains the sample-count-weighted aggregate historical gradient; an individual negative inner product can be offset by positive inner products for other capabilities.

| A1 dormant diagnostic | Balanced A-GEM | Nonempty A-GEM | Denominator |
|---|---:|---:|---|
| A1 eligible | 50.00% | 72.92% | All dormant saved states |
| A1 missing from eligible sample | 0.00% | 0.00% | Eligible states |
| Ordinary gradient conflicts with sampled A1 | 70.83% | 65.00% | Sampled A1 states |
| A-GEM aggregate feasible, sampled A1 still conflicts | 45.21% | 44.03% | Sampled A1 states |
| Probe gradient corroborates that conflict | 58.83% | 61.48% | The preceding conflict cases |
| Sample-compatible A-GEM direction conflicts on probes | 49.92% | 46.03% | Sample-compatible A1 states |

Cancellation is therefore a meaningful observed mechanism, not an explanation inferred solely from endpoint forgetting. It is also common under balanced allocation. The per-exposure frequency alone does not explain the difference between allocators; nonempty allocation exposes the A1 holder to additional C updates and different learned states.

For magnitude context, the 700 eligible nonempty-A-GEM A1 snapshots have a pooled median sampled-gradient norm of **1.975** and probe-gradient norm of **1.421**. The 10th percentile / median / 90th percentile of hᵀv_A are **−.397 / .024 / .592**; those of hᵀg are **−.873 / −.145 / .460**. These are descriptive snapshot quantiles, not independent statistical samples. All raw inner products and other-arm quantiles are preserved. [Quantiles](analysis/a1_gradient_quantiles.json), [raw diagnostic records](results/offline).

## What individual constraints change—and what they do not

The offline GEM-style projection minimizes half the squared distance to g subject to h_sᵀv≥0 for every sampled eligible capability. At identical states it uses exactly the same historical observations and sample-count contract as A-GEM. The solver satisfies all individual sampled constraints to numerical tolerance; the largest normalized violation in 11,424 checks is **4.39×10⁻¹⁵**. This verifies the mathematical calculation, not continual-learning performance. [Derivation and counterexamples](MATHEMATICS.md), [verification](verification/checks.json).

Over all dormant saved states on nonempty A-GEM trajectories, mean retained squared gradient norm is **94.37% for A-GEM versus 87.51% for individual projection**. For this cone projection, the same ratio measures first-order current descent relative to ordinary SGD. No near-zero individual projected direction occurs in these observations. Balanced A-GEM states give 84.76% versus 81.93%. The individual projection costs some current progress but does not collapse it here; counterexamples show it can collapse progress elsewhere.

The independent A1 probe-conflict frequency does **not** improve: **53.75% for A-GEM versus 54.03% for individual projection**, conditional on sampled A1 states in the nonempty A-GEM source arm. The corresponding balanced figures are 53.96% and 54.38%. Protecting each small replay gradient is insufficient to protect the full probe distribution.

An explicitly exploratory magnitude summary, added after inspecting the first rate summaries, offers a limited positive signal. Using the already recorded probe dot products, the predicted first-order loss change is −.03qᵀv, where q is the independent probe gradient. For eligible dormant A1 states in the nonempty A-GEM source arm:

| First-order probe quantity | A-GEM vector | Individual-projection vector | Paired difference, GEM−A-GEM |
|---|---:|---:|---:|
| Mean signed predicted loss change | .000504 | .000155 | −.000349; descriptive 95% CI [−.000679, −.000019] |
| Mean positive predicted damage, max(0, −.03qᵀv) | .004562 | .004090 | −.000472; descriptive 95% CI [−.000728, −.000217] |

Both paired quantities improve in **10/12 environments**. The positive-damage group mean is about **10.36% smaller**; this is a ratio of descriptive means, **not** a passed 10% prediction-benefit criterion. Probe conflicts remain similarly frequent and average signed predicted damage remains positive. No multiplicity-adjusted confirmatory claim is made from this post-summary analysis. Other source arms and all-capability magnitudes are included in [magnitude summaries](analysis/magnitude_summaries.json); projections on SGD trajectories remain hypothetical.

## Finite-step and distribution limitations remain

For the actually recorded nonempty A-GEM direction during A1 dormancy:

| Observation | Fraction | Conditioning |
|---|---:|---|
| Sampled finite-step A1 damage despite sampled first-order compatibility | 8.17% | Sample-compatible A1 states |
| Probe finite-step A1 damage despite sampled first-order compatibility | 48.15% | Sample-compatible A1 states |
| Probe finite-step damage despite probe first-order compatibility | 6.06% | Probe-compatible inactive A1 states |
| Actual finite-step probe damage | 57.71% | All inactive A1 saved states, including updates to the other expert |
| Positive backward transfer on the selected expert's A1 loss | 42.29% | Same all-state denominator |

The first and third rows demonstrate limitations of a local linear approximation. The second includes both replay/probe mismatch and finite-step effects; these overlapping observations are not mutually exclusive causal attributions. The selected expert need not be the population-best expert, so its damage fraction is not a population-forgetting fraction. Mean actual selected-expert probe loss change is +.001776, while mean population-minimum change is +.001056 across these observations.

These are isolated effects of recorded updates at sparsely saved states. Summing or multiplying them to estimate cumulative forgetting would be invalid: intervening states are missing, learning is nonlinear, and beneficial updates coexist with damaging ones. GEM's actual retention, serving trajectory and prediction trade-off remain untested.

## Coverage beyond A1

Across all observed inactive phases on nonempty A-GEM trajectories, sampled individual cancellation is **38.12% for A0, 44.16% for B, 42.17% for C and 43.75% for A1**. D is only rarely eligible in this selected-expert diagnosis (1.31% of its inactive observations); it shows no sampled cancellation in that small conditional subset. D's low exposure reflects the learned division of work and must not be interpreted as a universal protection result.

The complete table reports every available phase/capability in all four source arms, with contributing-environment counts and separate eligibility, replay counts, cancellation, probe mismatch and finite damage. There are no previously observed inactive capabilities in the initial common A0 acquisition phase; its geometric states are nevertheless included. [Detailed tables](DETAILED_TABLES.md), [per-run estimates](analysis/run_capabilities.csv.gz), [environment estimates](analysis/environment_capabilities.csv.gz), [full uncertainty](analysis/capability_summaries.json), [geometry](analysis/geometry_means.json).

## Decision and limits

1. **Membership is not the leading explanation in the focal observations.** A1's historical recipient usually remains its best expert, and A1 is sampled when that recipient receives an update. This does not establish ideal membership for every capability.
2. **Replay is present and version-consistent, but limited.** Individual replay/probe disagreements are common; no claim that five to seven points adequately represent an entire capability is justified.
3. **Aggregate cancellation is observed and locally repairable.** Individual projection removes those sampled violations while leaving substantial current descent, with a modest exploratory reduction in probe damage magnitude.
4. **Neither dominant causation nor a retention repair is established.** Probe-conflict frequency and finite-step limitations remain. A full learning trajectory can improve or worsen after changing the update rule.

These findings justify preparing one bounded GEM-versus-A-GEM experiment as a discriminator, with fresh seeds, unchanged resource/observation contracts and all Stage 5C retention guards. It remains **a proposal requiring approval**. A separate, substantive Stage 7A architecture investigation should address fine-grained reusable modules, dedicated shared computation, sparse activation and selective training/protection. It may proceed without Stage 6B and must not await protection superiority. [Final recommendation](RECOMMENDATION.md), [prospective protocol](STAGE6B_PROPOSED_PROTOCOL.md), [architecture roadmap](ROADMAP.md), [literature](LITERATURE.md).

The package includes eight pure numerical tests, independent KKT/solver checks, independently recomputed summary estimates and prior-artifact hashes. Exact costs and reproduction instructions are in [RESOURCES.md](RESOURCES.md) and [REPRODUCE.md](REPRODUCE.md). This is controlled synthetic supervised research, not real-data validation, a world-model/control demonstration, established architectural novelty or a GAUSE v5 release.
