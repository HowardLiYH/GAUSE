# Stage 6B: final standalone gradient-protection experiment

**Complete — 30 November 2026.** The approved nonempty protection-repair criterion did not pass. All 144 approved reporting trajectories are included. Stage 6B is concluded; there will be no further standalone GEM/protection, replay-weight, EMA or affinity sweep. Stage 7A modular architecture is the next major milestone, independent of this outcome, and requires its separately approved experimental protocol.

The study replaces only the selected expert’s aggregate A-GEM constraint with individual capability constraints. All original source implementations and results remain preserved. [Approved contract](PROTOCOL.md), [user approval](USER_APPROVAL.md), [source lock](configs/source_lock.json), [recommendation](RECOMMENDATION.md).

## Design, parity and resource boundary

Twelve fresh environments × two initializations × balanced/nonempty allocation × SGD/A-GEM/GEM = **144 trajectories**, each with 1200 updates. The environment, schedule, EMA .2, historical-recipient protection, versioned replay, learning rate .03, switch penalty .1, norm-10 clipping, 448 parameters and 14,336-byte evidence allocation are unchanged. The sampler uses the same rule and time-indexed random tapes; GEM receives no additional examples. Exact sample IDs match at identical states, but eligibility and IDs can differ after trajectories diverge.

Four full SGD/A-GEM preflight arms match preserved Stage 5C traces, checkpoints, assessments and boundaries exactly. All six arms share an exact first 100-update prefix. Fourteen tests and independent numerical-solver checks passed. Preflight and tests used only the previously observed development environment/initialization, apart from pure vector/statistical fixtures. A conservative approximately 2011-CPU-second full-run projection passed the 7200-second gate before fresh reporting. [Preflight](verification/preflight.json), [verification](verification/final_checks.json), [resources](RESOURCES.md).

Two implementation-check issues were corrected before reporting: scalar checkpoint values needed restoration as zero-dimensional mutable arrays, and exactly constant inference vectors needed explicit zero-variance handling to avoid floating-point residual variance. The failed test log, original helper/test versions and CPU charge remain archived. No reporting outcome informed those corrections. No locked scientific source or protocol changed during reporting.

Initializations are averaged within each environment before relative effects are computed. Twelve environments are the inference units. The approved combined family contains four prediction-reduction tests, four direct A1 served/best reduction tests, and two prediction-noninferiority tests. Holm correction covers all ten. All twenty retention endpoints must pass in every environment, with tolerance max(.01, .1 × reference loss). A smaller sampled-gradient violation is not a success criterion.

## Absolute outcomes for every arm

These are means of environment means. A1 acquisition is measured at the end of its first visit; A1 retained loss is immediately before its first recurrence. The causal server and the best expert under independent evaluation are reported separately.

| Allocation / update | Causal prediction MSE | A1 acquisition, best | A1 before return, served | A1 before return, best | A1 dormant forgetting, best |
|---|---:|---:|---:|---:|---:|
| balanced / AGEM | 0.380780 | 0.361882 | 0.641481 | 0.629608 | +0.267726 |
| balanced / GEM | 0.384636 | 0.381117 | 0.638584 | 0.627462 | +0.246345 |
| balanced / SGD | 0.357980 | 0.348112 | 0.626380 | 0.626380 | +0.278268 |
| nonempty / AGEM | 0.302912 | 0.332948 | 0.745116 | 0.726893 | +0.393945 |
| nonempty / GEM | 0.306857 | 0.348387 | 0.742601 | 0.723092 | +0.374705 |
| nonempty / SGD | 0.306586 | 0.341928 | 0.751712 | 0.722199 | +0.380271 |

SGD supplies descriptive controls. Its contrasts are not substituted for the approved primary family. Full environment values, recovery curves, individual B/C/D losses, A0/A1 guards, acquisition and coverage remain in the [analysis directory](analysis).

Smaller acquisition-to-return forgetting is not sufficient evidence of better retained competence. Nonempty GEM acquires A1 less well than nonempty A-GEM before reaching a similar pre-recurrence loss, so part of its smaller forgetting increment reflects a worse starting point. The absolute acquisition and retained losses above must be read together.

## Four principal prediction comparisons

Negative relative effects favor the candidate. Intervals below are ordinary environment-level 95% intervals; decisions also require Holm p<.05, at least 10% improvement, at least 8/12 improving environments, and every retention guard.

| Candidate / reference | Relative prediction effect [95% CI] | Holm p | Improving environments | Environments failing any retention guard | Joint prediction/retention result |
|---|---:|---:|---:|---:|---|
| Nonempty GEM / nonempty A-GEM | +1.33% [+0.86, +1.80] | 0.00038398 | 1/12 | 3/12 | FAIL |
| Balanced GEM / balanced A-GEM | +1.01% [+0.60, +1.42] | 0.001088 | 1/12 | 1/12 | FAIL |
| Nonempty GEM / balanced GEM | -20.19% [-22.03, -18.35] | 7.1257e-10 | 12/12 | 10/12 | FAIL |
| Nonempty GEM / balanced A-GEM | -19.39% [-21.26, -17.51] | 1.205e-09 | 12/12 | 10/12 | FAIL |

## Prospective retention-led decision

A protection repair requires both A1 served and best losses to improve by at least 10%, each with favorable 95% interval, Holm p<.05 and at least 8/12 favorable environments. Prediction must be noninferior within the approved 5% margin, and all twenty guards must pass. This criterion is prospective; it does not reclassify Stage 5C or Stage 6A.

| Direct comparison | A1 served reduction gate | A1 best reduction gate | Prediction 5% noninferiority gate | All retention guards | Protection repair |
|---|---|---|---|---|---|
| Nonempty GEM / nonempty A-GEM | FAIL | FAIL | PASS | FAIL | FAIL |
| Balanced GEM / balanced A-GEM | FAIL | FAIL | PASS | FAIL | FAIL |

### Complete ten-test family

Reduction rows report relative mean effects and ordinary two-sided 95% intervals. Noninferiority rows report the same mean effect with an ordinary one-sided 95% upper bound; the approved margin is +5%. Simultaneous Bonferroni 99.5% intervals/bounds and raw p-values are preserved in [tests.json](analysis/tests.json); Holm, not those descriptive ordinary intervals alone, controls decisions.

| Comparison | Endpoint / test | Mean effect | Ordinary interval or upper bound | Raw p | Holm p |
|---|---|---:|---:|---:|---:|
| Nonempty GEM / nonempty A-GEM | mse_primary / reduction | +1.33% | [+0.86%, +1.80%] | 6.3996e-05 | 0.00038398 |
| Nonempty GEM / nonempty A-GEM | A1_before_return / reduction | -0.62% | [-3.81%, +2.58%] | 0.67821 | 1 |
| Nonempty GEM / nonempty A-GEM | A1_before_return_best / reduction | -0.79% | [-3.98%, +2.41%] | 0.59738 | 1 |
| Nonempty GEM / nonempty A-GEM | mse_primary / noninferiority | +1.33% | upper +1.72% | 1.3961e-09 | 9.7727e-09 |
| Balanced GEM / balanced A-GEM | mse_primary / reduction | +1.01% | [+0.60%, +1.42%] | 0.0002176 | 0.001088 |
| Balanced GEM / balanced A-GEM | A1_before_return / reduction | -0.65% | [-2.42%, +1.11%] | 0.43212 | 1 |
| Balanced GEM / balanced A-GEM | A1_before_return_best / reduction | -0.52% | [-2.02%, +0.99%] | 0.4653 | 1 |
| Balanced GEM / balanced A-GEM | mse_primary / noninferiority | +1.01% | upper +1.35% | 1.3512e-10 | 1.205e-09 |
| Nonempty GEM / balanced GEM | mse_primary / reduction | -20.19% | [-22.03%, -18.35%] | 7.1257e-11 | 7.1257e-10 |
| Nonempty GEM / balanced A-GEM | mse_primary / reduction | -19.39% | [-21.26%, -17.51%] | 1.3389e-10 | 1.205e-09 |

![Prediction and retained A1 outcomes](figures/prediction_and_retention.png)

Red prediction markers indicate failure of the complete joint criterion, including retention; a negative prediction effect can still be a real prediction benefit. The right panel uses blue for balanced allocation and orange for nonempty allocation.

## Protection geometry versus retained knowledge

The observer measures the actual update ending every tenth round, independently of learning. It covers all previously observed inactive capabilities. Rates are computed within each run’s stated condition, averaged over initializations and then environments; checkpoints are not independent replications. A-GEM and GEM rows now describe their own learned trajectories, not an identical-state counterfactual. SGD’s replay gradients are hypothetical observer quantities; SGD itself reads no history.

The focal table conditions on A1 being sampled during its dormant interval. Sample-compatible probe conflict measures disagreement on independent evaluation gradients. Sample-compatible finite probe damage includes mismatch and finite-step effects; these mechanisms overlap.

| Source arm | Sampled A1 conflict after update direction | Probe conflict on sampled A1 | Probe conflict despite sampled compatibility | Finite probe damage despite sampled compatibility |
|---|---:|---:|---:|---:|
| balanced / SGD | 58.96% | 62.71% | 34.00% | 34.42% |
| balanced / AGEM | 48.96% | 60.62% | 45.26% | 48.13% |
| balanced / GEM | 0.00% | 59.79% | 59.79% | 62.08% |
| nonempty / SGD | 53.06% | 59.17% | 37.78% | 39.57% |
| nonempty / AGEM | 39.03% | 60.69% | 49.82% | 52.79% |
| nonempty / GEM | 0.00% | 60.00% | 60.00% | 62.08% |

The sample-compatible subsets differ: GEM makes all sampled directions compatible, while the A-GEM subset excludes its violating directions. An increase in a conditional damage rate is therefore not a matched-state causal effect. Overall sampled-state probe-conflict rates provide a clearer descriptive comparison, and the retained-loss endpoints decide the actual repair claim.

Actual selected-expert damage is distinct from population-best damage. First-order compatibility is distinct from finite-step retention. Solver feasibility and descent diagnostics cannot override the endpoint and guard results. All capability/phase rows, conditioning counts, energy retained, zero directions, replay counts and positive backward transfer are in the [diagnostic appendix](DIAGNOSTICS.md).

A post-primary-analysis magnitude disclosure uses only the already-recorded finite-step loss differences. It adds no new gradients, training or success tests. Small positive changes can produce high damage frequencies when constraints place a direction on a first-order boundary; frequency should be read alongside magnitude. [Exploratory finite-step magnitudes](analysis/exploratory_finite_magnitudes.json).

For sampled dormant A1 observations, nonempty A-GEM's mean positive finite-step replay-loss change is 0.003004, versus 0.000418 for nonempty GEM. Mean signed replay-loss changes are -0.001324 and -0.002015. This is a positive descriptive local replay-protection result on the methods' own trajectories. It does not override the uncertain A1 retained-loss effect or failed complete repair gate.

## Retention failures and limitations

Every endpoint is retained, including old A0 after A1, both A0 recurrences, A1 recurrence, B/C/D return averages and final losses. The following table counts failed environments for each endpoint and principal comparison. A B/C/D macro guard is not a guarantee that every constituent is unharmed; individual task/visit curves are retained separately.

| Endpoint | Nonempty GEM / nonempty A-GEM | Balanced GEM / balanced A-GEM | Nonempty GEM / balanced GEM | Nonempty GEM / balanced A-GEM |
|---|---:|---:|---:|---:|
| A0_after_A1 | 0/12 | 0/12 | 0/12 | 0/12 |
| A0_after_A1_best | 0/12 | 0/12 | 0/12 | 0/12 |
| A0_after_B | 0/12 | 0/12 | 0/12 | 0/12 |
| A0_after_B_best | 0/12 | 0/12 | 0/12 | 0/12 |
| A0_before_return1 | 0/12 | 0/12 | 0/12 | 0/12 |
| A0_before_return1_best | 0/12 | 0/12 | 0/12 | 0/12 |
| A0_before_return2 | 0/12 | 0/12 | 1/12 | 1/12 |
| A0_before_return2_best | 0/12 | 0/12 | 1/12 | 1/12 |
| A1_before_return | 1/12 | 0/12 | 9/12 | 7/12 |
| A1_before_return_best | 1/12 | 0/12 | 8/12 | 8/12 |
| BCD_after_A1 | 0/12 | 0/12 | 0/12 | 0/12 |
| BCD_after_A1_best | 0/12 | 0/12 | 0/12 | 0/12 |
| BCD_before_returns | 0/12 | 0/12 | 0/12 | 0/12 |
| BCD_before_returns_best | 0/12 | 0/12 | 0/12 | 0/12 |
| final_A0 | 1/12 | 0/12 | 0/12 | 0/12 |
| final_A0_best | 1/12 | 0/12 | 0/12 | 0/12 |
| final_A1 | 1/12 | 0/12 | 1/12 | 1/12 |
| final_A1_best | 1/12 | 0/12 | 1/12 | 1/12 |
| final_BCD | 0/12 | 1/12 | 0/12 | 0/12 |
| final_BCD_best | 0/12 | 0/12 | 0/12 | 0/12 |

These are fresh seeds within a small, previously developed synthetic supervised benchmark. They are not independent task-distribution validation, real-data evidence or a world-model/control result. Statistical non-significance does not establish equivalence; failing a conjunctive guard does not erase a positive effect on another endpoint. Equal expert capacity and replay rules do not imply equal computation or identical sampled IDs along diverged trajectories.

**Stopping decision:** publish the complete positive and negative evidence and conclude this final standalone protection experiment. Stage 7A is the next substantive architecture investigation; no additional protection variant is launched. Its four required designs, causal activation, output composition, block-update selection, shared-dependency protection and full resource accounting must be fixed in a separately approved protocol. [Next milestone](STAGE7A_NEXT_MILESTONE.md), [reproduction](REPRODUCE.md), [resources](RESOURCES.md).
