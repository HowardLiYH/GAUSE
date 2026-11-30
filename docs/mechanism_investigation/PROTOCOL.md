# GAUSE mechanism investigation: experimental protocol (D3)

Protocol version `0.1-pilot`. Reference implementation: upstream `main` at
`68882617cebdcf480d1320eb6bc227961e9f2b9c`, untouched. All new code lives in
`mechlab/` on branch `research/mechanism-investigation`.

This file fixes what will be run and how it will be judged **before** the sweeps.
Anything changed after results are seen must be recorded in the change log at the
end, with the reason.

## 1. Question

How should a population of capacity-bounded learners allocate a fixed learning and
memory budget so that it acquires, keeps and revises complementary capabilities
when the environment is non-stationary?

GAUSE is one answer. The investigation asks which of its mechanisms earn their
place, measured against the simplest alternatives that use the same resources.

## 2. Resource model

Every comparison holds these equal unless the row says otherwise.

| Resource | Definition | Matched value |
| --- | --- | --- |
| Memory | Slots per learner K, learners N; a slot stores one label's statistics | N x K total slots |
| Learning budget | Learner updates per step | 1 |
| Feedback | What an updated learner observes | Bandit track: own method's reward. Full-information track: all methods' rewards |
| Evaluations | Learners that act on a step to produce scores | Reported, not matched: competition needs N, the baselines need 1 |
| Information | Context label | Same label stream for every algorithm, including its noise |

`ref_independent_Nx` (every learner updates every step) deliberately breaks the
learning budget and is reported only as an unconstrained reference.

## 3. Reference algorithm (`gause_ref`)

The configuration behind the upstream retention result, ported and checked
(`python -m mechlab.reproduce_upstream`).

| Mechanism | Setting |
| --- | --- |
| M0 memory | K slots, least-recently-used eviction |
| M1 method selection | Beta-Bernoulli Thompson Sampling, success iff reward >= 0.5, Beta(1, 1) prior, uniform guess outside held slots |
| M2 who learns | S = q + lam * a_r - lam * (max_s a_s - a_r), lam = 1.5 |
| M3 how much | winner-take-all, 1 update per step |
| M4 affinity | quality-weighted EG: a_r <- a_r * exp(eta * q), eta = 0.1 (R^2 - R + 1) / (R - 1), stored in the log domain |
| M5 adaptation | none |
| MS who acts | highest affinity among learners holding the label |
| Initialisation | a = 1/R + 0.05 U(0, 1), renormalised |

Published variants kept as named configurations: `gause_paper` (paper Algorithm 1:
lam = 0.3, bonus only, binary EG, exact uniform start) and `gause_lam0.5`.

## 4. Candidate mechanisms

One factor changes at a time in M1 to M5; everything else stays at the reference.

| ID | Candidates | Hypothesis | Expected failure condition |
| --- | --- | --- | --- |
| M1 | threshold TS (ref), randomized-binarization TS, fractional TS, Gaussian TS, UCB1, sliding-window UCB, eps-greedy, greedy, EXP3, discounted TS (slot clock), random, oracle; full-information: threshold TS, Hedge | Continuous-reward models beat thresholding when method means do not straddle 0.5; discounting helps only under drift | Thresholding wins where the best method alone clears 0.5; discounting costs regret when stationary |
| M2 | A random, B competence, C bonus only, D penalty only, E reference, F separate coefficients, learning utility (beta G - gamma D) | The commitment term, not the bonus, prevents hoarding; an explicit interference cost does the same job without freezing | Competence-only thrashes under K = 1; large lam freezes a poor early assignment when learners differ |
| M3 | winner-take-all (ref), top-2 sampled, soft sampled, soft annealed, top-2 split | Sharing helps only with transfer or spare slots | With K = 1 a second recipient evicts its own niche |
| M4 | quality EG (ref), binary EG, fixed share 0.01 / 0.05 on own updates, decaying eta, none | Fixed share bounds lock-in at small cost in stable settings | Too much sharing lets a dormant specialist drift off its niche |
| M5 | none (ref), staleness rule, Page-Hinkley detector, global clock on affinity, global clock on beliefs, random reopening | Performance-triggered adaptation recovers from drift without paying in dormancy; clock-triggered adaptation pays in dormancy | Detectors fire on noise; clocks forget unchanged dormant regimes |
| MS | affinity owner (ref), best own estimate | Serving by estimate removes the stale-owner problem | Estimates are overconfident after eviction |
| M0 | LRU (ref), evict lowest affinity | Protecting high-affinity slots reduces thrash when N < R | Protects stale niches under drift |

Mathematically equivalent settings are not separate levels: the paper's centred
bonus equals version C; a global-clock affinity discount equals fixed share on
global time; a global-clock belief discount equals discounted TS on global time.

Not yet implemented and therefore not yet candidates: mixing past posteriors (M4),
AdaHedge-style learning rates (M4), similarity-aware sharing (M3), a Musical-Chairs
assignment baseline, soft-interference memory (M0).

## 5. Baselines

All use N x K slots and one update per step, and receive the same M1 options that a
GAUSE variant is credited with (`*_dts0.98`, `*_staleness`, `*_gauss`).

| Name | Rule | Why it is here |
| --- | --- | --- |
| `base_monolith` | One learner holding all N x K slots | Tests whether a population is needed at all |
| `base_first_fit` | A new label goes to the learner with the most free slots; the owner learns and serves | The trivial assignment when labels are given |
| `base_random_alloc` | A random learner updates | Floor |
| `base_router_eps0.1`, `base_router_anneal` | Reward-trained gate, constant or annealed exploration | The upstream MoE arm, and the same arm without the exploration handicap |
| `sky_oracle_assign` | Optimal assignment from true skills (Hungarian), then learn | Skyline when learners differ |
| `ref_independent_Nx` | Every learner updates every step | Unconstrained-budget reference |

## 6. Environments

Development set (`mechlab.suites.dev_envs`). R = M = N = 6, 1,920 steps, one slot
per learner unless stated. Rewards: best method 0.8, others 0.3, Gaussian noise 0.1,
clipped to [0, 1], noise shared by learners using the same method.

| ID | Setting | What it can show |
| --- | --- | --- |
| E1 | Stationary, i.i.d. regimes | Harm only: fixed assignment is optimal |
| E1b | E1 with rewards 0.9 vs 0.7 | Information loss of thresholding |
| E2 | Recurring dormancy: 3 of 6 regimes active per 80-step epoch | Retention; harm only for assignment |
| E2b | E2 with K = 2 | Capacity axis |
| E3 | Abrupt change of a regime's best method every 150 steps | Adaptation |
| E4 | Same, interpolated over 100 steps | Continuous adaptation |
| E5 | Zipf regime frequencies | Rare-regime protection |
| E6 | Learner skill per method in [0.5, 1] | **Benefit possible:** who owns what matters |
| E7 | Two families share a best method; learners can transfer | Whether specialization wastes capacity |
| E8 | 3 learners, 2 slots each, 6 regimes | **Benefit possible:** multi-niche learners needed |
| E9 | Noise 0.3 | Robustness of competition outcomes |
| E10 | 10% wrong labels | Robustness of the affinity table |
| E11 | Recurrence; a returning regime has changed with probability 0.5 | **Benefit possible:** retain versus revise |
| E12 | 3 learners, 1 slot each, 6 regimes in 3 families, transfer | **Benefit possible:** specialize versus generalize |

Environments marked "harm only" cannot provide evidence for competition, because a
fixed regime-to-learner map is optimal there. They are kept to detect damage.

Held-out set (`mechlab.suites.heldout_envs`, frozen now, not run until M6.3): 12
regimes, dormancy of 500 steps, Zipf frequencies over 12 regimes, gradual drift with
recurrence, heterogeneous learners with drift, scarce capacity with partial transfer.

Environments are never edited to improve an algorithm's result. A new environment
may be added only with a stated purpose and applies to all algorithms.

## 7. Metrics

Scored on the learner that serves the task. Regret is measured against the best
learner and method for the true regime.

| Role | Metric | Definition |
| --- | --- | --- |
| Primary | `regret_rate` | Mean expected regret per step |
| Primary | `zero_shot_regret` | Greedy population regret on a regime at the first step of its return, before any relearning |
| Primary | `forgetting` | For regimes that return unchanged: regret at return minus regret at the last step before dormancy |
| Primary | `post_drift_regret`, `stale_regret` | Regret in the 15 occurrences after a change; greedy regret at the first step after a change |
| Primary | `worst_regime_regret`, `macro_regret` | Maximum and mean over regimes of the time-averaged greedy regret, second half of the run |
| Primary | `updates`, `evals`, `slots`, `evictions`, `runtime_s` | Resource use |
| Secondary | `coverage` | Fraction of regimes whose greedy regret is within 10% of the guess-to-best gap |
| Diagnostic | `si_mean`, `aff_max_mean`, `switch_rate`, `redundancy` | Specialization Index, affinity concentration, serving changes, duplicate slots |

Transfer is read from E7 and E12 as the gap to the same algorithm with transfer
switched off (to be added to the sweep).

## 8. Statistics

- Environment seed and algorithm seed are independent streams. For a given seed
  index every algorithm sees the identical stream, so comparisons are paired.
- Pilot: 20 seeds. Sweeps: 30 seeds for M1 to M5, 50 for the M6 factorial.
- Report the mean with a 95% bootstrap interval, the paired difference to the
  reference with its interval, the standardized effect d_z and the share of seeds
  improved. No p-values without the interval beside them.
- Hyperparameters: each candidate gets the same budget (8 configurations drawn from
  a stated range) tuned on seeds 1000 to 1009, which are never used for reporting.
- Holm correction within each mechanism family when declaring a difference.

## 9. Selection criteria (fixed before the sweeps)

A candidate replaces the reference mechanism only if all hold:

1. **Benefit.** Paired improvement in `regret_rate` with a 95% interval excluding
   zero on at least two "benefit possible" environments.
2. **No harm.** On no development environment is `regret_rate` or
   `zero_shot_regret` worse than the reference by more than max(10% relative, 0.005
   absolute) with an interval excluding zero.
3. **Retention versus adaptation.** A candidate that lowers `post_drift_regret` must
   not raise `forgetting` on unchanged regimes beyond the same margin.
4. **Cost.** No more than one new hyperparameter, and runtime overhead below 10%,
   unless the regret reduction exceeds 25%.
5. **Simplicity.** Among candidates that pass, prefer the one that removes a
   mechanism over one that adds one.

A complete architecture is recommended as GAUSE v5 only if, after M6.3, it beats the
best of `base_first_fit`, `base_monolith` and `base_router_anneal` (each with the
same M1 and M5 options) on the "benefit possible" group with an interval excluding
zero, and is not worse on the "harm only" group beyond the margin above. If no
configuration meets this, the recommendation is to retain v4 as a descriptive model
and report the simpler algorithm that won.

## 10. Sequence and compute

| Step | Content | Runs | CPU time at 0.23 s per run |
| --- | --- | --- | --- |
| Done | Audit, framework, pilot (14 envs x 52 algos x 20 seeds) | 14,560 | 0.9 h |
| M1 to M5 | Tuned candidates, 14 envs, 30 seeds, about 60 configurations | 25,000 | 1.6 h |
| M6.1 / M6.2 | 32 configurations x 8 tuning draws x 10 tuning seeds, then 32 x 50 seeds, 14 envs | 58,000 | 3.7 h |
| M6.3 | Shortlist of 3 plus 5 baselines on 5 held-out envs, 50 seeds | 2,000 | 0.2 h (0.4 s per run measured) |
| M6.4 | MLP on permuted digits and Split-MNIST, CPU; CNN on Colab | see `mechlab/README.md` | hours, GPU optional |

Everything through M6.3 fits on two CPU cores in one day.

## 11. Change log

- 0.1-pilot: initial protocol. Added E1b and E2b and the `*_dts0.98` / `*_gauss`
  baselines after a two-seed trial run showed (a) the default reward means straddle
  the success threshold and (b) drift gains could be credited to competition when
  they come from discounting. Both changes apply to every algorithm.
- 0.1-pilot, after the 20-seed pilot: added `base_monolith_staleness` and
  `base_first_fit_staleness` (the staleness reset without any affinity), because the
  pilot showed the staleness rule beating the discounting baselines under drift and
  no baseline had the same trigger. 560 additional runs; no existing run changed.
