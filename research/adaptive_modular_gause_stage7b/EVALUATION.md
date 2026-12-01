# Prospective inference, retention and routing diagnostics

No Stage 7B training has occurred. These definitions are fixed for review, before opening any proposed reporting environment. The saved-state diagnosis does not change Stage 7A's tests, failures or thresholds.

## Primary outcome and independent units

Primary prediction MSE is the actual pre-feedback served loss over updates 101–1200. Retain all-1,200 loss, first-acquisition level, recurrence recovery at offsets 0,1,5,20,50,100, A0/A1 separation, and final B/C/D individual values. G begins learned routing immediately; the inherited common reporting window does not erase its cold-start difference.

For each metric, average the two paired initializations within each environment first. For candidate G and reference R, compute $d_e=(\bar L_{G,e}-\bar L_{R,e})/\bar L_{R,e}$ over twelve independent environments. Report mean relative effect, absolute difference, standard error, ordinary paired 95% t interval (df=11), individual effects and count of improving environments. No initialization/checkpoint/example pseudoreplication. Nonfinite observations, nonpositive denominators or a missing arm invalidate primary analysis; do not discard or floor them.

## One eight-test family

| Contrast, separately under SGD and A-GEM | Question |
|---|---|
| G/H | Learned input-dependent routing/allocation versus EMA at identical expert width and initialization |
| G/C | Does allocating capacity to a router improve over the original fine-grained candidate under the same total ceiling? |
| G/E | Does the complete system improve over strong nonempty whole-expert matching? |
| G/F | Does the complete system improve over whole experts using the common EMA selector? |

Use two-sided one-sample t tests on the twelve relative paired effects against zero. For constant effects, p=1 if the mean is zero, otherwise p=0, with the direction/effect-size requirements still enforced. Stable-sort the eight raw p values and apply Holm step-down at .05 to the complete family. Report all p values and Holm-adjusted p values; also display conservative simultaneous intervals using $t_{1-.05/(2\cdot8),11}$. A/B/D and H/C are descriptive controls. No favorable unplanned comparison substitutes for a primary failure.

A contrast passes the **prediction-led benefit criterion** only when mean effect ≤−.10, ordinary 95% upper bound <0, Holm p<.05, at least 8/12 environments improve and **all twenty retention guards pass in every environment**. This protocol introduces no retention-led or resource-only alternate success route. A claim that learned routing improves on the fixed-budget modular baseline requires both G/H and G/C to pass under the named update rule. A further claim against the strong whole-expert references requires G/E and G/F too. Results under one rule are rule-specific.

## Complete functions and the meaning of best-path loss

For A–F/H preserve the Stage 7A complete-path family. For G, for each of the six pairs r, define the **clamped-pair function**

$$F_r(x)=2\sum_{i\in r}\operatorname{softmax}_{r}(W_gx+b_g)_i f_i(x).$$

This forces only membership; weights still depend on x. G's served function instead uses its causal top-2 pair separately for each input. Define the `*_best` endpoint as the minimum **mean** probe MSE across the six clamped-pair functions, never the mean of per-example minima. This explicitly extends the old fixed-complete-path definition to the weighted architecture while retaining all endpoint locations and guard tolerances. It is not a claim of identical function classes or guaranteed comparability of their oracle minima.

**G's served loss can be below its best fixed-pair loss.** Its deployed function need not be one of the six functions with a single pair fixed across the probe. Therefore `served − best_fixed_pair` is a signed dynamic-versus-fixed diagnostic, not a necessarily nonnegative retrieval error. Do not clamp it to zero or add the deployed function to the best-path family after seeing results. Report the full six-path matrix and this distinction prominently.

Also report the six unweighted additive pair losses for G as a common expert-only diagnostic against C/H, and the per-example clamped-path oracle on noisy targets and conditional means. These supplementary diagnostics do not replace a failed guard or establish deployable performance. A G/H difference combines learned weights, membership, learning allocation and cold-start behavior; no pure routing-at-fixed-experts causal attribution is made.

## All twenty retained endpoints

Each row below has a served and best-fixed-complete-path version, using the same observed probe inputs/targets and Stage 7A evaluator clock conventions. Visits are zero-indexed; u is the number of completed updates in the visit.

| Endpoint base name | Point(s) and capability |
|---|---|
| A0_after_B | (1,100), A0 |
| A0_after_A1 | (4,100), A0 |
| BCD_after_A1 | (4,100), mean B,C,D |
| A0_before_return1 | (6,0), A0 |
| A0_before_return2 | (10,0), A0 |
| A1_before_return | (9,0), A1 |
| BCD_before_returns | Mean B(5,0), C(7,0), D(8,0), B(11,0) |
| final_A0 | (11,100), A0 |
| final_A1 | (11,100), A1 |
| final_BCD | (11,100), mean B,C,D |

Within each environment, average initializations before applying `candidate − reference ≤ max(.01, .10 × reference)`. Publish all **8×12×20 = 1,920** guard rows and failure magnitudes. These operational harm guards are not a simultaneous population-level noninferiority theorem. Show acquisition levels alongside forgetting changes so weak initial acquisition cannot masquerade as retention. Failures are not equivalence or proof that learned routing can never help.

## Fixed diagnostic schedule and interpretation

Keep Stage 7A's 144 regular/recovery snapshots, twelve pre-visit snapshots, 72 recovery evaluations, 120 sampled update-geometry records and independent probes per trajectory. New router records are attached to these same observation points; there is no extra trained trajectory or diagnostic-thinning rule.

- **Prediction and allocation:** per-example serving/training IDs and probabilities, batch-union mask, actual changed blocks, expert-example opportunities, longest idle period, zero-use and <5%-opportunity fractions, per-pair counts, probability mass and entropy. Two active modules per input can mean all four updated in a batch. High utilization is not useful contribution or semantic specialization.
- **Within-capability adaptation:** dynamic versus best clamped-pair risk, fixed sign-bin routing distributions, per-example oracle opportunities and their noise-selection excess. Use conditional means only in evaluators. A fixed pair reweighted by x can help without membership diversity; report these mechanisms separately.
- **Historical stability:** recorded/current replay routes, coefficient drift, top-2 membership flips, logit margins, router-gradient norms, gate-only/expert-only hybrid changes, and full finite-step retention from [PROTECTION.md](PROTECTION.md). No router convergence theorem is assumed.
- **Contribution:** remove a selected module's output while holding the original routing and weights fixed, without re-normalizing or rerouting. Retain the max(.01,.10×full-loss) descriptive usefulness threshold and count distinct parents separately from versions. Useful shared dependence is not an independent backup.
- **Sampling and protection:** all actual replay IDs, eligible masks, sampled individual/aggregate compatibility, independent gradient signs, raw applied updates and complete-function damage. Use the established scale-aware sign tolerance `1e-10*max(1,||m||*||d||)` and separate zero-gradient cases. Historical route flips and sampled feasibility are different outcomes.
- **Resources:** record full-pipeline and instrumented learner/scoring/observer time separately without treating nested timers as additive; explicit work counters are required even if wall time is noisy. Scientific interpretation depends on actual complete work, not sparse inference alone.

For G's useful-decision description, report whether the causal dynamic predictor actually beats its best clamped-pair predictor on the same independent probes. No target-informed path is served to obtain this number. This is descriptive mechanism evidence; it cannot turn a failed primary criterion into a validated algorithm. No novel statistical family or success threshold may be introduced after reporting.
