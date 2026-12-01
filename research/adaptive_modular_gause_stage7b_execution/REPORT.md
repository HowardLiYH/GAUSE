# Stage 7B — completed learned sparse routing study

**1 December 2026.** The approved experiment implemented and evaluated conventional learned per-input top-2 routing in G. All 384 reporting trajectories completed once, after 23 tests, exact A–F parity, all sixteen full preflight configurations and the measured CPU/memory gates passed.

**No prespecified overall-benefit criterion passed.** G's mean prediction error is higher than H, C, E and F under both update rules. None of those eight differences survives Holm correction; the evidence does not establish an adjusted significant prediction disadvantage either. Every primary comparison fails retention guards in all twelve environments. The result does not support promoting G as a superior continual-learning architecture on this benchmark.

The saved-state oracle diagnosis remains a motivation, not an achieved result. Implementing a causal learned gate did not turn that oracle opportunity into an overall advantage under this specific model, feedback, replay and resource contract. This is not an impossibility result for learned routing or modular continual learning.

## Fixed design and verification

[Approval](USER_APPROVAL.md) covers A–F, H and G × SGD/A-GEM × twelve fresh environments × two paired initializations: **384 trajectories, 460,800 joint updates**. The development preflight adds sixteen separately identified trajectories. Seeds, composition, initialization, routing, training permissions, evidence capacities, observations, learning rate and criteria are unchanged from [v1](../adaptive_modular_gause_stage7b/PROTOCOL.md).

G has four width-seven modules and a 52-parameter linear gate: **444 trainable parameters**. Its causal output is twice the selected-softmax weighted sum of two experts. Complete loss gradients update the selected minibatch expert union and gate jointly, with historical current-function A-GEM when applicable. The fixed-pair EMA control H has the identical 392 expert parameters; A–F retain their original 448-parameter architectures and exact baseline behavior. Every manager is **14,336 bytes**. [Implementation and architectural references](IMPLEMENTATION.md).

The 65-file source/specification/check lock preceded all reporting environments. All twelve A–F parity comparisons match 1,200 historical updates each, including weights and audit consumption. All sixteen t=550 checkpoint continuations reproduce the next 100 updates exactly. All 444 G derivatives, normalization, routing discontinuities, inactive blocks, replay gate gradients, metadata and NumPy tracing are covered by numerical/contract tests. The maximum measured conservative temporary bound was **53,308 bytes**, below 65,536. [Verification details](VERIFICATION.md), [raw preflight](results/preflight), [source lock](configs/source_lock.json).

## All eight primary comparisons

Prediction is pre-feedback served MSE over updates 101–1200. Average the two initializations within each environment first; relative effects and paired t intervals then use **twelve independent environments**, not 384 independent replicates. Positive percentages mean G is worse. Intervals below are ordinary paired 95% intervals; conservative simultaneous intervals and all raw p values remain in the [complete statistics](analysis/statistics.json).

| Rule | Contrast | Mean prediction change | Ordinary 95% interval | Holm p | Improving environments | Failed guard rows / 240 | Failed environments / 12 |
|---|---|---:|---|---:|---:|---:|---:|
| SGD | G/H | +3.34% | −0.48% to +7.17% | .40324 | 3 | 175 | 12 |
| SGD | G/C | +4.47% | +0.99% to +7.96% | .13236 | 3 | 165 | 12 |
| SGD | G/E | +2.49% | −1.82% to +6.80% | .91670 | 5 | 138 | 12 |
| SGD | G/F | +1.97% | −2.70% to +6.65% | 1.00000 | 5 | 138 | 12 |
| A-GEM | G/H | +3.99% | +0.45% to +7.53% | .21339 | 2 | 168 | 12 |
| A-GEM | G/C | +3.96% | +0.24% to +7.69% | .23374 | 4 | 171 | 12 |
| A-GEM | G/E | +1.46% | −3.31% to +6.23% | 1.00000 | 3 | 137 | 12 |
| A-GEM | G/F | +0.90% | −3.77% to +5.56% | 1.00000 | 4 | 127 | 12 |

The approved criterion requires at least 10% mean prediction improvement, a negative ordinary upper bound, Holm p<.05, at least 8/12 improving environments and **every one of twenty retention guards in every environment**. None passes. A narrower favorable endpoint or an evaluator oracle cannot substitute for this criterion. Failure is not equivalence and does not establish a universal ranking of algorithms.

![Primary prediction effects](figures/prediction_effects.png)

## Retention and acquired levels

All 1,920 environment-endpoint guards are published, including their losses, differences, tolerances and failures. Each guard uses initialization-averaged losses and `G − reference ≤ max(.01, .10 × reference)`. These are operational harm guards, not a simultaneous population noninferiority theorem. Served and weighted fixed-path failures are retained separately in [the complete guard table](analysis/guards.csv).

The endpoint locations cover old A0, new A1 and recurring B/C/D, both before return and at the final checkpoint. First-acquisition levels, changes since acquisition and the recovery grid are published alongside retained levels so weak initial learning cannot appear to be successful retention. [All trajectories](analysis/runs.csv), [environment means](analysis/environments.csv), [version/recovery curves](analysis/version_curves.csv).

![All retention guards](figures/retention_guards.png)

| Arm | Rule | Primary MSE | All-1,200 MSE | First A0 acquired | First A1 acquired | A1 before return, served | A1 before return, fixed best |
|---|---|---:|---:|---:|---:|---:|---:|
| A | SGD | 0.32716 | 0.34429 | 0.42364 | 0.30331 | 0.79456 | 0.79456 |
| B | SGD | 0.35301 | 0.37007 | 0.40941 | 0.35424 | 0.66635 | 0.65258 |
| C | SGD | 0.29564 | 0.31647 | 0.40941 | 0.28874 | 0.50077 | 0.49296 |
| D | SGD | 0.31202 | 0.33183 | 0.40941 | 0.30547 | 0.62939 | 0.60537 |
| E | SGD | 0.30170 | 0.32303 | 0.40941 | 0.33766 | 0.73891 | 0.70471 |
| F | SGD | 0.30334 | 0.32454 | 0.40941 | 0.34019 | 0.78531 | 0.75234 |
| H | SGD | 0.29892 | 0.31948 | 0.40166 | 0.30531 | 0.52711 | 0.50388 |
| G | SGD | 0.30836 | 0.32183 | 0.30190 | 0.29082 | 0.51590 | 0.60260 |
| A | AGEM | 0.33519 | 0.35165 | 0.42364 | 0.29594 | 0.65493 | 0.65493 |
| B | AGEM | 0.37093 | 0.38649 | 0.40941 | 0.37357 | 0.62541 | 0.61363 |
| C | AGEM | 0.29284 | 0.31390 | 0.40941 | 0.29065 | 0.45694 | 0.45694 |
| D | AGEM | 0.31247 | 0.33225 | 0.40941 | 0.30243 | 0.54814 | 0.52799 |
| E | AGEM | 0.30074 | 0.32215 | 0.40941 | 0.33389 | 0.66864 | 0.66864 |
| F | AGEM | 0.30229 | 0.32358 | 0.40941 | 0.32751 | 0.68246 | 0.68246 |
| H | AGEM | 0.29273 | 0.31381 | 0.40166 | 0.28524 | 0.44765 | 0.44519 |
| G | AGEM | 0.30378 | 0.31764 | 0.30190 | 0.29372 | 0.47451 | 0.66040 |

These are descriptive environment-averaged levels. G acquires A0 more strongly initially (.30190 versus H's .40166), but the cold-start training contracts differ. G/A-GEM's A1 retained served loss (.47451) is lower than E's .66864 and F's .68246, while higher than C's .45694 and H's .44765. These endpoint-specific positives do not replace the complete primary criterion.

The guard failures are not solely an artifact of weighted best-path definitions: under A-GEM, G/H fails **60/120 served** and **108/120 fixed-best** rows, and G/C fails **62/120 served** and **109/120 fixed-best** rows. Served-only guards fail in all twelve environments versus H, C and E and in eleven versus F under both rules. The full mixed family fails in all twelve for every contrast.

## Routing, useful contribution and protection

The frozen analysis publishes actual per-example pair usage, selected probability mass/entropy, expert-example opportunities, idle periods, starvation, sign-bin behavior, logit margins, membership flips, coefficient drift and router gradient norms. A change in a route-vector between different minibatches is not fixed-input router instability; the independent same-input before/after probe is used for that question.

G's deployed function selects a pair separately for each input. Its six clamped weighted pair functions are a different family. Therefore dynamic served loss can be **lower** than the best fixed-pair mean loss, and their difference is signed. The full weighted and unweighted matrices are preserved; the test suite contains a concrete dynamic-better-than-every-fixed-pair example. This is not a negative retrieval error.

![Weighted and unweighted fixed-path diagnostics](figures/weighted_and_unweighted_paths.png)

The positive within-model finding is substantial: at the final checkpoint, G's dynamic served loss is below its best weighted fixed-pair mean loss in **95/120 capability-probe states under SGD (79.2%)** and **103/120 under A-GEM (85.8%)**. These are descriptive states from 24 trajectories × five capabilities, not 120 independent statistical replicates. Mean final probe losses across these states are:

| G rule | Causal dynamic served | Best weighted fixed pair | Best unweighted fixed pair | Conditional-mean dynamic | Conditional-mean per-input oracle |
|---|---:|---:|---:|---:|---:|
| SGD | .46619 | .68598 | .53609 | .45608 | .12948 |
| A-GEM | .40091 | .64842 | .51691 | .39078 | .11059 |

The oracle column chooses pairs using the true conditional mean and is evaluator-only. It has not been achieved by causal routing. Dynamic routing helps navigate **G's own learned functions**; that does not mean the resulting functions and training history are better than H/C's.

No G module has zero post-prefix batch opportunities or fewer than 5% of post-prefix training examples over a whole trajectory. At final per-capability probes, G uses an average **4.48 of six pairs under SGD and 4.77 under A-GEM**. Selected-pair entropy is .645/.643 nats. Thus this outcome is not explained by simple global starvation. These aggregate measures do not certify each module's competence for each capability.

The average per-module batch update opportunity is **95.2% under SGD and 96.1% under A-GEM**: the minibatch union commonly spans almost all four experts despite two active experts per input. Final serving-removal tests classify **72.9%/81.3%** of G module instances as useful for multiple distinct parents under SGD/A-GEM. This is a positive contribution/reuse diagnostic; it is not independent redundancy or isolated evidence that routing causes better retention.

The gate-only and expert-only hybrids describe the same committed update. Sampled aggregate gradient compatibility, individual sampled signs, independent distribution-level gradient signs, discrete route changes and actual finite-step loss are all separate. A-GEM can satisfy its sampled half-space while a finite gate step changes membership or harms an independently evaluated capability. No freezing intervention or new projection mechanism was added.

Under G/A-GEM, the verified aggregate reference constraint is satisfied within tolerance, but individual sampled old-capability gradient conflicts still occur in **42.3%** of sampled records and independent-probe conflicts in **52.9%**. Mean sampled finite-step change is −.001538, while mean independent old-function change is +.000748. These descriptive means are computed within trajectories before averaging; sampled and independent protection are not interchangeable.

On independent old-capability probes, mean per-update pair-flip fractions are **.769% (SGD)** and **.790% (A-GEM)**. Current versus originally recorded replay pairs disagree in **18.7%/19.7%** of rows on average. Among same-pair rows, the mean absolute coefficient drift is about .052. Small average stepwise flip rates therefore coexist with material historical route drift.

For A-GEM, the mean finite old-function change decomposes into **+.000522 expert-only**, **+.0000816 gate-only** and **+.000144 interaction**, summing to +.000748. The corresponding SGD total is +.000945. Harm and positive transfer both occur. This read-only decomposition identifies contributions to these observed updates; it does not isolate the cause of G's between-system prediction disadvantage or authorize another intervention. [Presentation averages of the prospectively exported diagnostics](analysis/report_descriptives.json).

Module-removal diagnostics hold the original selected route and weights fixed without rerouting or renormalizing. They describe useful contribution at the specified threshold. They do not establish semantic specialization or independent backup capability. Recorded-replay removal uses the tiny saved historical rows and is explicitly distinct from independent-probe serving removal. [Utilization](analysis/utilization.csv), [routing probes](analysis/routing_probes.csv), [router drift](analysis/router_drift.csv), [gradient norms](analysis/router_gradients.csv), [interference](analysis/interference.csv), [removal/reuse](analysis/reuse.csv).

## Resources and limitations

The complete preflight measured a slowest run of **5.489349 CPU seconds** and yielded the prospective bound **5,687.329475 < 7,200 CPU seconds**. Reporting consumed **1,004.840433 CPU seconds**. Prior design/diagnosis charges remain in the same ledger; failed import/setup checks, analysis and final verification are charged too. [Full accounting](RESOURCES.md), [ledger](results/resource_ledger.jsonl).

![Measured full-pipeline resources](figures/measured_resources.png)

Sparse prediction does not imply cheap total learning. G rescored all gate rows and complete quality paths, formed joint expert/gate and historical gradients, and ran all prescribed observers. Full-pipeline timing includes these diagnostics and serialization; nested quality-scoring time must not be added twice. Explicit work counters and model/evidence payloads are separate from process RSS and evaluator storage.

The [prospective limitations](../adaptive_modular_gause_stage7b/DESIGN_REVIEW.md) remain binding:

- **Cold start:** G routes and learns immediately; H and historical controls retain a forced first-100 learning path. The later reporting window does not erase their different training histories.
- **Capacity:** G/H matches expert width but adds 52 gate parameters; G/C shares a ceiling while reducing expert width. No one contrast isolates every architectural change.
- **Replay exposure:** G's shared gate makes every old completed capability eligible; controls retain historical-path overlap. Equal maximum rows does not give identical replay exposure.
- **Weighted path metric:** G's clamped functions have input-dependent weights. A failed best-path guard and a failed dynamic served guard have different meanings; both approved families remain reported.
- **Descriptive D/C control:** mandatory sharing and route count both change. No matched-route-count ablation was added.
- **Benchmark scope:** fresh seeds use the same adaptively developed small supervised calibration generator, fixed task order and observed context/version labels. No hidden latent component or evaluator oracle informs routing. This is not task-free learning, independent real-data validation, an LLM reproduction or a world-model/control result.

## Decision and publication status

Close this focused learned-routing experiment and stop for review. The implemented modular systems, exact contracts, transparent negative results and diagnostic separation are useful research artifacts. This study does not establish an innovative superior algorithm, a general retention theorem or an achieved oracle benefit. Modern MoE mechanisms are architectural inspirations and conventional components, not evidence of novelty by themselves.

The next decision is consolidation of supported evidence and formulation of a defensible scientific contribution, followed by separately designed independent validation. It is not an automatic Stage 7C or another calibration optimization sweep. No new router, balancing loss, freezing, GEM variant, EMA/affinity optimization, shared-expert refinement or benchmark is initiated. [Recommendation](RECOMMENDATION.md), [reproduction](REPRODUCE.md), [final verification](verification/final_checks.json).
