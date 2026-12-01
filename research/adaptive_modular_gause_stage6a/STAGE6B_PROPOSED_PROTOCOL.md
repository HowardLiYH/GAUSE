# Stage 6B proposal v1: one capability-specific protection experiment

**Prepared for review; not authorized to execute.** The Stage 6A offline findings motivate one focused test, not a sequence of protection refinements. A separate approval is required before implementing a GEM learning policy or conducting any new training. Stage 7A remains the next major architecture milestone regardless of this experiment's result; it may proceed without Stage 6B.

## Question and intervention

Does replacing the one aggregate historical-gradient constraint with separate capability constraints repair nonempty matching's A1 retention weakness without losing its prediction benefit? Change only the projection inside the selected expert. Keep historical-recipient membership, causal EMA serving, latest-observed-version parent ownership, and the existing sampler. No verified-recipient reassignment, transfer, uniform protection, soft penalty, capacity score, shared expert or router change.

Six arms: balanced/nonempty ownership crossed with SGD, existing A-GEM, and capability-indexed GEM-style projection. Two independent width-16 tanh experts, 448 parameters, one conceptual committed vector per round. Zero directions still count as commits and must be reported as lost progress.

Use the frozen Stage 5C calibration generator and schedule A0,B,C,D,A1,B,A0,C,D,A1,A0,B; 100 updates per visit, 1200 total; learning rate .03, switch cost .1, EMA .2, clip norm 10. Preserve training batch 16, separate quality channels 8 scoring/4 discovery/4 audit, seven replay examples per capability, 14,336 packed evidence/manager bytes, and inherited legacy observation bookkeeping. No audit or evaluator example enters training memory. No additional feedback is acquired relative to the paired benchmark arms; the new prospective environments use their ordinary prescribed stream, not extra samples for GEM.

At an identical state, use exactly the sampler's same selected historical examples. A-GEM uses their concatenated mean gradient, equivalently the sample-count-weighted individual means. GEM keeps those means as separate constraints. Its exact mathematical target is the homogeneous primal/dual in [MATHEMATICS.md](MATHEMATICS.md), with no dual margin, ridge, softened constraint or denominator epsilon. The offline solver is a tested design aid, not an already-integrated learning policy. Actual implementation and memory profiling require approval.

After trajectories diverge, expert recipients and eligibility can differ as a consequence of changed learning; do not claim identical replay IDs along entire different trajectories. Match the rule, observations and random tapes, and prove identical selection at identical states.

## Sample, seeds and resource gate

Proposed reporting: twelve fresh independent environments × two fresh initializations × six arms = **144 trajectories**, without artificial strata. The concrete IDs and exclusion audit are in [stage6b_seed_proposal.json](configs/stage6b_seed_proposal.json). They were selected by unused identifiers only, without generating their environments or inspecting outcomes. Existing Stage 5C seeds remain diagnostic/development evidence, never relabeled as fresh evaluation.

After approval, implementation tests and bounded preflight use only previously observed environment 51001/initialization 51008. Verify exact preserved balanced/nonempty SGD/A-GEM parity, exact shared 100-step prefix, one commit, memory/version isolation, sample-count weighting, QP KKT certificates, clipping, expert identity behavior and checkpoint continuation. No reporting starts until a conservative complete-run projection plus tests/analysis/verification reserve fits **7200 CPU-seconds**. At most two CPU workers and one numerical thread each; prefer one sequential worker. No tuning or alternative-constraint sweep. Stop on an unresolved numerical/methodological failure rather than alter the question.

## Locked outcomes and comparisons

Prediction is causal served MSE over rounds indexed 100–1199. Average both initializations within an environment before computing relative effects (candidate−reference)/reference. The independent unit is the environment, n=12. Report absolute outcomes, paired differences, ordinary two-sided t 95% intervals (df=11), environment results, multiplicity, resources and all harms. No checkpoint pseudo-replication.

Four principal comparisons:

1. Nonempty GEM versus nonempty A-GEM.
2. Balanced GEM versus balanced A-GEM.
3. Nonempty GEM versus balanced GEM.
4. Nonempty GEM versus the established balanced A-GEM reference.

For each prediction-benefit claim retain mean relative improvement ≥10%, ordinary 95% upper confidence bound below zero, multiplicity-adjusted p<.05, at least 8/12 environments improving, and every retention guard passing. Calibration has no pairing-stratum requirement. SGD arms provide context and honest absolute outcomes; they are not a source of post-hoc replacement primary comparisons.

### One combined statistical family

To avoid declaring success by searching several unrelated test families, apply **Holm correction across ten prospectively listed tests**:

- Four prediction reductions, one for each comparison above (two-sided tests of mean relative effect zero, interpreted only in the beneficial direction).
- Four A1-before-recurrence reductions: served and population-best for each direct GEM-versus-A-GEM comparison (two-sided tests of zero, interpreted only in the beneficial direction).
- Two prediction-noninferiority tests for the direct comparisons, H0: mean paired relative prediction degradation ≥.05, against <.05. Use the one-sided t statistic (mean−.05)/SE and lower-tail probability.

Report the unadjusted intervals as descriptive estimates, Holm-adjusted p-values for decisions, and Bonferroni simultaneous two-sided 99.5% intervals for the eight reduction estimands. For the two noninferiority estimands also report one-sided 99.5% upper bounds. Success tests are the stated Holm procedure; the conservative simultaneous intervals are supplied for transparency. Zero-variance cases must be handled analytically rather than emitting NaNs.

### Prospective retention-led criterion

For each direct GEM-versus-A-GEM comparison, label a **protection repair** only if all conditions hold:

1. Both served and population-best A1-before-recurrence loss improve by at least 10% in mean paired relative terms, their ordinary 95% upper bounds are below zero, their Holm-adjusted p-values are below .05, and each improves in at least 8/12 environments.
2. Prediction is noninferior within a **5% relative margin**: ordinary one-sided 95% upper bound <.05 and the corresponding Holm-adjusted noninferiority p<.05. This proposed margin is half the established 10% benefit target; it permits only a bounded loss of prediction and is subject to user review before execution.
3. Every one of the twenty retention endpoints passes in every environment against the corresponding A-GEM comparator.

This new criterion is prospective and does not reclassify Stage 5C or any earlier study. A direct protection repair alone is not the overall architecture claim. To claim that nonempty GEM preserves the demonstrated advantage over the working reference, comparison 4 must additionally pass its 10% prediction-benefit and complete retention criterion against balanced A-GEM on these fresh environments. Report a partial trade-off honestly if only one of those claims passes.

## The twenty unchanged retention guards

For each group below, measure both causal served and population-best probe MSE, with exactly the Stage 5C endpoint definitions:

| Group | Boundary (zero-based visits) |
|---|---|
| A0 after B | End visit 1 |
| A0 after first A1 | End visit 4 |
| B/C/D macro after first A1 | End visit 4 |
| A0 before first recurrence | Start visit 6 |
| A0 before second recurrence | Start visit 10 |
| A1 before recurrence | Start visit 9 |
| B/C/D mean zero-shot recurrence | Starts (5,B), (7,C), (8,D), (11,B), visit-weighted |
| Final A0 | End visit 11 |
| Final A1 | End visit 11 |
| Final B/C/D macro | End visit 11 |

After averaging initializations, each candidate−reference endpoint must be ≤max(.01,.1×reference endpoint) in every environment. A0 is never retired; a B/C/D macro pass is not a claim that every individual task is unharmed. Report first A1 acquisition, each individual task/visit loss, recovery curves and absolute forgetting in addition to guards.

## Protection and resource diagnostics

Record eligible capability membership, actual replay sample IDs and per-capability counts, individual constraints before/after projection, active constraints, aggregate cancellation, retained gradient energy, g^T v, zero/near-zero directions, clipping, and actual finite-step historical loss change/positive backward transfer on independent evaluation. Independent probes and gradients remain retrospective observers only.

Count current and historical examples separately from gradient-calculation counts. A-GEM computes one aggregate gradient; GEM computes up to four smaller capability gradients from the same total history. At maximum, four float64 gradient rows of width 224 occupy 7168 bytes; a 4×4 Gram matrix is 128 bytes and a four-entry dual is 32 bytes. Normalized copies, current/reference/projected vectors, solver candidates and temporaries add further runtime memory. The offline prototype retains candidate arrays during enumeration; a future implementation must report its actual peak, not claim the minimal matrix sizes are its whole footprint.

Keep persistent expert/evidence state unchanged and count optimizer/metadata changes if implementation introduces any. Track forward/backward examples, solver subset/system operations, observer work, CPU and RSS. Equal history examples do not imply equal computation or a GEM efficiency advantage.

## Completion and stop

Complete the approved 144 trajectories once, verify and report every arm, update the checklist, publish, and stop. No automatic softening, reweighting, uniform-protection change or second sweep follows a negative result. A negative or mixed Stage 6B result does not block Stage 7A architecture design and its separate approval.
