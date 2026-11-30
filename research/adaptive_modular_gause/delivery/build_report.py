"""Assemble report prose and tables from the already-locked analysis outputs."""
import csv
import json
from pathlib import Path
from research.adaptive_modular_gause.experiments.stage2_protection import HERE, BASE, PLAN, charged, save


def read_csv(name):
    return list(csv.DictReader((BASE/'analysis'/name).open()))


def main():
    aggregate=read_csv('aggregate_metrics.csv');comparisons=read_csv('comparisons.csv')
    effects=read_csv('paired_effects.csv');costs=read_csv('resources.csv')
    lookup={(r['condition'],r['system'],r['rule']):r for r in aggregate}
    table='| System | Update | Unchanged MSE | Changed-A condition MSE |\n|---|---|---:|---:|\n'
    for system in PLAN['systems']:
        for rule in PLAN['rules']:
            table+=f"| {system} | {rule} | {float(lookup['unchanged',system,rule]['mse_primary']):.5f} | {float(lookup['changed',system,rule]['mse_primary']):.5f} |\n"
    paired='| Condition | System | A-GEM versus SGD, paired relative effect | Unadjusted 95% CI | Holm p | Retention guard |\n|---|---|---:|---:|---:|---|\n'
    for row in comparisons:
        if row['candidate_rule']=='agem' and row['reference_rule']=='sgd' and row['candidate_system']==row['reference_system']:
            paired+=f"| {row['condition']} | {row['candidate_system']} | {100*float(row['mean']):+.2f}% | [{100*float(row['ci_low']):+.2f}%, {100*float(row['ci_high']):+.2f}%] | {float(row['p_holm']):.3f} | {'Pass' if row['retention_guard_passed']=='True' else 'Fail'} |\n"
    envs=sorted({int(r['environment']) for r in effects})
    envtable='| Environment | Pairing | Matching A-GEM versus SGD: unchanged | Matching A-GEM versus SGD: changed | Gated A-GEM versus matching A-GEM: unchanged | Gated A-GEM versus matching A-GEM: changed |\n|---|---|---:|---:|---:|---:|\n'
    for env in envs:
        def value(condition,name):
            return next(r for r in effects if int(r['environment'])==env and r['condition']==condition and r['comparison']==name)
        records=[value(c,name) for name in ['matching+agem vs matching+sgd','gated+agem vs matching+agem'] for c in PLAN['conditions']]
        envtable+=f"| {env} | {records[0]['group']} | "+' | '.join(f"{100*float(r['relative_effect']):+.2f}%" for r in records)+' |\n'
    retention='| Condition | System / update | Original A after B | Zero-shot unchanged return | Dormant B/C/D after A return |\n|---|---|---:|---:|---:|\n'
    for condition in PLAN['conditions']:
        for system in ('matching','monolith'):
            for rule in PLAN['rules']:
                row=lookup[condition,system,rule]
                retention+=f"| {condition} | {system} / {rule} | "+' | '.join(f"{float(row[k]):.4f}" for k in ['A_after_B','zero_shot_unchanged','dormant_after_A'])+' |\n'
    resource_table='| System | Rule | Current gradient examples | Mean additional history gradient examples | Mean amortized simulation CPU s |\n|---|---|---:|---:|---:|\n'
    for system in PLAN['systems']:
        for rule in PLAN['rules']:
            sub=[r for r in costs if r['system']==system and r['rule']==rule]
            mean=lambda key:sum(float(r[key]) for r in sub)/len(sub)
            resource_table+=f"| {system} | {rule} | 14,400 | {mean('history_gradient_examples'):,.1f} | {mean('amortized_simulation_cpu_seconds'):.3f} |\n"
    ledger=json.loads((BASE/'budget_ledger.json').read_text())
    cpu=charged();assert all(r['status']=='complete' for r in ledger['attempts'])
    save(HERE/'BUDGET_SUMMARY.json',dict(measured_cpu_seconds=cpu,ceiling_cpu_seconds=7200,
         unresolved_reservations_seconds=0,failed_experimental_attempts=0,all_attempts_complete=True,
         reporting_worker_cpu_seconds=json.loads((BASE/'reporting/manifest.json').read_text())['phase_worker_cpu_seconds'],
         definition='Tests, profile, preflight, reporting, charged artifact verification/analysis and saved-result arithmetic audit. Documentation editing and Git transfer are not experimental computation.'))
    report='''# Stage 2 report — knowledge protection in Adaptive Modular GAUSE

## Decision and scope

**The authorized M3 study is complete. Knowledge protection changes the retention/adaptation trade-off, but this experiment does not establish a reliably superior Adaptive Modular GAUSE algorithm. No planned comparison passed the full prereport success criterion.** Replay substantially improves several retention measures while worsening average online prediction. A-GEM has smaller, often favorable effects, but neither original nor quality-gated GAUSE establishes a reliable overall advantage over protected matching. The next research stage is not started.

This is a new investigation following the closed historical GAUSE sequence. All prior implementations/results remain intact. The verbatim [user directive](USER_RESEARCH_PLAN.md), [design review](DESIGN_REVIEW.md), [protocol](PROTOCOL.md), [mathematics](MATHEMATICS.md), [architecture](ARCHITECTURE.md), [literature map](LITERATURE.md) and [roadmap](ROADMAP.md) define its scope. The prior source commit is `414b6dd330ba88cf34ea287bce260d07f66ba69c`; the new scientific source hash is `689804300550801e30dfc92b328bccf93cd8441a15256997771c5550bc32e777`.

## What changed and what the experiment isolates

The new framework separates prediction serving, training allocation, historical protection, update direction, memory and observers. It preserves the original neural GAUSE score, quality gate, balanced matching objective, tie rules, model initialization and causal EMA server. A genuinely shared width-32 monolith controls total model capacity against two width-16 experts; both have 448 parameters.

Only the update intervention is new within each system: ordinary SGD; a fixed half-current/half-history replay gradient; or the established A-GEM projection. All systems receive the same training stream and 128-example memory allowance. A causal map assigns each inactive task to its dominant recipient from the last completed visit. That is a historical proxy, not a claim that the recorded expert still retains the capability. The current active task is excluded from protection; FIFO memory refreshes through observations, without an oracle drift reset.

The factorial contains 12 arms, six fresh metadata-balanced environments, two initializations and two return conditions: **288 reporting trajectories**, each with 900 conceptual committed updates. A shared 100-update A prefix controls initial acquisition within compatible architectures. Consequently, the primary result is about continuation after that acquisition, not unrestricted discovery from scratch. Different allocators can induce different protection sets, so between-system contrasts measure total system effects, not projection under artificially identical obligations.

No dynamic responsibility transfer, new allocator, reset mechanism, router, growing expert bank, shared backbone, world-model/control experiment or GAUSE v5 release is included.

## Validation before and after reporting

The prereport suite passed **96 tests**, including exact SGD parity with the preserved implementations, common-prefix equality, replay chronology, stable ties, persistent-identity permutation, seed-zero behavior, evaluator noninterference, exact checkpoint continuation, resource counts and mathematical projection properties. The implementation computes A-GEM by stable normalization; it does not relax the constraint with an epsilon denominator.

One 12-trajectory profile and a separate 72-trajectory development preflight passed. No performance-based tuning occurred. Projection was active on the development tasks; the study was not testing an unused mechanism. The conservative projected total was 1,236.03 CPU-seconds, below the 7,200-second ceiling. Sources, protocol and reporting environments were locked before any reporting model fit.

Artifact verification passed for all 288 runs, 259,200 conceptual commits and 16,128 finite trace arrays. It verified all 4,596 prior tracked-file hashes, with the user-authorized root README revision checked against its exact archived predecessor. A second saved-result arithmetic audit checked all **54 primary contrasts, 324 individual environment effects, 1,944 retention guards and eight interactions** without training new models or changing criteria.

Evidence: [test output/status](results/verification/test_status.json), [preflight](results/preflight/preflight_checks.json), [scientific lock](configs/protocol_lock.json), [reporting verification](results/verification/reporting_verification.json), [arithmetic audit](results/verification/arithmetic_audit.json), [reproduction instructions](REPRODUCIBILITY.md).

## Prediction performance

Values below are mean causal pre-update MSE over rounds 100–899, averaging the two initializations within each environment and then the six environments. Lower is better. They are descriptive means, not independently validated rankings of selected winners.

'''+table+'''
The lowest observed unchanged-condition mean is gated A-GEM (.22179), very close to matching A-GEM (.22267). Under changed A, matching A-GEM has the lowest observed mean (.33696), close to matching SGD (.33819). This does not justify declaring either a universal or statistically established winner.

All four replay systems have higher aggregate online MSE than their own SGD version in both conditions. For matching, the mean **paired relative** disadvantage is 18.34% unchanged and 30.74% changed; both contrasts remain statistically unfavorable after the locked Holm adjustment. Replay is therefore not a free retention improvement under this online objective.

![Prediction and acquisition](figures/01_prediction_and_acquisition.png)

The acquisition panels show that replay already slows B/C/D acquisition before drift. For matching, mean acquisition MSE is .39259 with SGD, .44812 with replay and .39005 with A-GEM. During changed-A visits, its online MSE is .45774, .73528 and .46651 respectively. That last comparison distinguishes an almost unchanged aggregate primary score from a modest deterioration specifically during A adaptation.

## Paired effects and the success gate

Negative percentages favor the candidate. These are means of six within-environment relative differences, **not** ratios of the aggregate means above. Intervals are unadjusted paired Student-t 95% intervals; the p column applies Holm across all 54 planned primary comparisons. The independent unit remains n=6, not 288.

'''+paired+'''
None reaches the full conjunction of at least 10% mean paired prediction improvement, an interval favoring the candidate, Holm p below .05, at least four improved environments, improving means in all three strata and all retention guards passing. The optional retention-led criterion was deliberately not enabled before reporting; it cannot be introduced now to turn the result into a success.

In particular, matching A-GEM's unchanged gain is only 1.95%, despite improving all six environments. The changed-condition gain is 0.28%, with an interval crossing zero. Original GAUSE's larger average response is uncertain and concentrated in some environments. A nonsignificant comparison is not evidence of equivalence, and failure of a strict compound success gate does not mean every component effect is zero.

'''+envtable+'''
Pairings: 0011=AB/CD, 0101=AC/BD, 0110=AD/BC. All 324 individual contrast effects and all stratum-identifying records are available in [paired_effects.csv](results/analysis/paired_effects.csv). The table shows why an overall mean can conceal differing environment responses.

![Individual paired effects](figures/06_paired_environment_effects.png)

## Knowledge retention: a real improvement with costs

The following are served probe losses, again lower is better. The full six-endpoint table includes both served and best-available task-average capability; [aggregate_metrics.csv](results/analysis/aggregate_metrics.csv) and the retention figure preserve both.

'''+retention+'''
For example, matching replay reduces mean zero-shot unchanged-return error from .44891 to .26798 in the unchanged condition, and from .89860 to .41015 after A drift. The monolith's corresponding reduction is even larger in absolute terms. These are substantial descriptive retention gains. However, average improvements do not imply that every environment/endpoint passes the guard, and they do not erase the online-prediction cost.

A-GEM usually retains less than replay, while sacrificing less current learning. Its mean retention improvements support studying protected updates as a mechanism; they do not establish the whole proposed architecture. All original-GAUSE A-after-B values are identical across update rules because the recorded A obligation does not create eligible A replay for the B recipient in those runs. Protection cannot affect a learner whose eligible set is empty.

![Retention and capability](figures/02_retention_and_capability.png)

## Why capability and causal serving both matter

For every probe task we compute each expert's whole-task mean loss, then take the minimum. This is an observer capability measure, not a prediction oracle. The causal server retains its inherited historical EMA. Holding the pre-update server fixed also separates parameter-update interference from a changed serving decision in the diagnostic probes.

Environment 26005 illustrates a practical limitation. In the unchanged condition, matching A-GEM improves dormant B/C/D best-capability error after A from .38552 to .37991, but its **served** error worsens from .61639 to .70379. The serving gap grows from .23087 to .32388. This is the failed guard: the increase .08741 exceeds its .06164 allowance. Under changed A, the same served endpoint increases by .08250 against an allowance of .07880. The guard is not removed just because the global mean improves.

This supports keeping capability preservation and retrieval separate. It does not by itself prove that a new learned router or responsibility handover would solve the problem. A future obligation-transfer mechanism would have to preserve retrievability as well as at least one capable expert.

## Does competition remain useful under protection?

The experiment does **not** establish that affinity-based competition adds reliable overall value over protected matching. Original GAUSE plus A-GEM has a mean paired relative disadvantage versus matching plus A-GEM of 12.65% unchanged (95% interval -26.97% to +52.28%) and 13.26% changed (-7.21% to +33.74%). Both intervals are wide, Holm p is 1, and the retention guards fail.

Gated A-GEM versus matching A-GEM is -0.21% unchanged (-3.44% to +3.01%) and +9.06% changed (-1.25% to +19.36%); both have Holm p=1 and failed retention guards. These findings support retaining matching as a strong reference. They do not establish that matching wins every individual case, nor equivalence between the close unchanged-condition means.

All eight allocation-by-protection interaction intervals cross zero, with Holm-adjusted p=1. Therefore there is no established special protection synergy for GAUSE in this study. Even a negative interaction would only mean that an allocator benefits more from changing its update; it would not establish a lower final error than protected matching.

![Factorial interactions](figures/07_factorial_interactions.png)

## Does the population beat the shared monolith?

At each update rule, several population systems have lower observed prediction and retention means than the capacity-matched monolith. For example, matching A-GEM averages .22267 versus monolith A-GEM .29996 unchanged, and .33696 versus .41236 changed. The paired relative effects are -24.57% and -17.67%, but their Holm p values are .340 and .474; the unchanged comparison also fails a retention guard. No population-versus-monolith comparison passes the full criterion.

These descriptive results are compatible with a useful separation-of-parameters effect under fixed total capacity. They do not isolate affinity competition as its cause. Nor do six selected synthetic environments settle the broader population-versus-monolith question. The monolith is genuinely shared across tasks; this comparison does not reproduce the earlier tabular memory-slot confound.

## Gradient conflict, local learning and actual interference

A-GEM projection activates on approximately 37–44% of post-prefix steps in the unchanged condition and 40–47% after drift, depending on system. Among steps with an eligible memory gradient, conflict rates are about 44–53%. Nevertheless, the mean raw-gradient energy retained over all 900 rounds is roughly 95–97.4%. Frequent conflicts can remove relatively small components; a projection count alone does not measure protection strength.

Independent diagnostic probes still record historical damage as well as positive transfer. That is consistent with the mathematics: A-GEM constrains one sampled aggregate first-order direction, not every old task's finite-step population loss. All recorded projection constraints satisfy the numerical checks. A mathematically correct projection can coexist with actual forgetting.

Replay's raw direction energy ratio is roughly .50–.60 on average, and it mixes another task's gradient into the update. At the fixed observer checkpoints during changed-A visits, matching replay's current-batch post-update loss exceeds its same-state unrestricted-SGD shadow by about .12571 on average; matching A-GEM's corresponding excess is .01271. These shadows are read-only, selected-expert counterfactuals; they are not extra learning commits or full alternative trajectories.

The observations support a **local retention/adaptation trade-off**. They do not diagnose permanent loss of plasticity, justify neuron resets, or implement a long-horizon optimization-readiness estimator. SGD's memory-gradient conflict diagnostics are sampled on a fixed schedule, while protected methods compute them whenever required for training; raw conflict rates across these observation supports are not a clean causal comparison.

![Projection and gradient diagnostics](figures/04_protection_diagnostics.png)

![First-return recovery](figures/03_return_recovery.png)

## Assignment, redundancy and responsibility

Recipient switches within a visit, switches across revisits, matching ownership changes, serving switches and historical-protection-map changes are different events. The trace and [phase diagnostics](results/analysis/diagnostics_by_phase.csv) retain their separate records. No intervention here isolates switching frequency, so correlations between switching and error cannot establish causation.

A-GEM acquisition grouping is correct in 8/12 original-GAUSE runs and 11/12 gated/matching runs. At the unchanged final checkpoint, those counts are 8/12, 12/12 and 11/12. After drift they are 4/12, 5/12 and 11/12. These are descriptive counts over dependent initializations, not 12 independent environments. The fixed generator family labels after projection drift are also not proof that the corresponding balanced map remains optimal. Correct grouping must not be substituted for retention.

Continuous expert loss gaps and before/after capability changes are available in the raw observers. Small gaps alone do not establish redundant good capability; both experts may be poor. Phase-average gap summaries include all four current target tasks, including tasks not yet acquired early in the stream, so they are not a certificate of redundant retained knowledge. This study neither verifies nor transfers retention obligations dynamically. It supplies measurement infrastructure and examples of the constraints such a future mechanism would face.

![Assignment and serving events](figures/05_assignment_and_serving_switches.png)

## Computation, memory and failures

'''+resource_table+f'''
Every system stores the same maximum of 128 replay examples. Persistent numeric state is 18,840 bytes for each population system and 18,832 bytes for the monolith, including the 3,584 model-parameter bytes. The small difference is bookkeeping, not additional learned capacity. Raw trace storage, exogenous tapes and Python/library overhead are separate. Maximum measured reporting worker RSS is about 110.33 MB and is a process high-water mark, not an incremental per-arm memory estimate.

Replay/A-GEM use approximately 10,000–12,800 additional historical gradient examples per trajectory. Equal model parameters, allowed memory and conceptual commits do **not** mean equal computation. The CPU columns include observers and checkpoint serialization and amortize the common prefix across compatible arms; they are not algorithm-only speed benchmarks.

Reporting used 223.262 CPU-seconds. The complete charged experimental, test, verification and analysis work used **{cpu:.3f} CPU-seconds ({cpu/60:.2f} CPU-minutes)** out of 7,200. All 39 recorded dispatch/validation attempts completed; no failed experimental attempt or unresolved CPU reservation is hidden. The figure generation emitted a cache-directory warning but completed successfully; rendered figures were visually inspected. Verification-time ledger snapshots include in-flight reservations; [BUDGET_SUMMARY.json](BUDGET_SUMMARY.json) reports final measured consumption.

Physical prefix reuse gives 235,200 unique reporting commits, while the 288 conceptual trajectories contain 259,200 commits. These numbers are both reported rather than conflated. No cloud, paid service, GPU or robot data was used.

![Resource trade-offs](figures/08_resource_tradeoffs.png)

## Positive, negative and unresolved findings

- **Positive:** the separable framework preserves the historical baselines and supports reproducible protected updates; projection arithmetic is correct; replay and A-GEM often improve retained capability; causal serving and capability can diverge materially; the study fits comfortably on the local CPU.
- **Negative:** replay's retention gains come with worse mean online prediction here; protected GAUSE does not establish a reliable overall advantage over protected matching; no planned comparison meets the full locked success criterion; projection does not eliminate finite-step interference.
- **Inconclusive:** the best general protection policy, whether matching is preferable beyond this benchmark, whether populations outperform shared models generally, whether switching causes the observed differences, whether experts have suffered sustained plasticity loss, and whether responsibility transfer can help.

The six environments are fresh but come from an adaptively developed synthetic benchmark family. Task labels and controlled acquisition are supplied. Capacity and memory are matched; compute is not. Replay weighting and additional examples are part of its treatment. The historical-recipient proxy may misidentify which expert can retain a task. Observer damage is measured at 126 fixed steps, not every step. Small-sample intervals and multiplicity correction limit inference; their criteria are retained despite unfavorable results.

## Independent recommendation and publication readiness

**Stop at the Stage 2 boundary and review this evidence before authorizing Stage 3.** There is enough evidence to say protection changes the trade-off, but not enough to select a newly superior GAUSE architecture or implement dynamic responsibility transfer. Matching remains the strongest simple allocation reference; its SGD and A-GEM variants should both remain visible because the incremental A-GEM prediction gain is small and its served-retention guard is imperfect.

If further work is approved, first decide whether the scientific objective requires stronger dormant retention despite adaptation cost. A narrowly specified follow-up could isolate replay's current-gradient weighting and additional computation before adding a new assignment or handover mechanism. That is a recommendation, not an executed experiment or a retroactive success criterion. The existing Stage 3 proposal would still need an evidence-based protection choice, a controlled assignment intervention and separate authorization.

This package is suitable as a transparent technical mechanism report and reproducibility archive. It is not ready to be presented as a validated superior algorithm, a new protection method, a universal population-retention theory, or a control contribution. Replay/A-GEM are established methods; close routing/protection prior art remains relevant. The full original M1–M6 program and the later Adaptive Modular roadmap have not been completed.

## Delivery index

[Publication record](PUBLICATION.md) · [progress checklist](README.md) · [full directive](USER_RESEARCH_PLAN.md) · [raw-run index](results/reporting/runs.jsonl) · [per-environment results](results/analysis/environment_summaries.csv) · [all contrasts](results/analysis/comparisons.csv) · [all guards](results/analysis/retention_guards.csv) · [interactions](results/analysis/interactions.csv) · [recovery](results/analysis/recovery.csv) · [resource table](results/analysis/resources.csv) · [reproduction](REPRODUCIBILITY.md) · [delivery manifest](DELIVERY_MANIFEST.json).

Stages 3–9 and world-model/control experiments remain unstarted and require further authorization. Completing the Stage 2 checklist records completion of the investigation, not validation of its hypothesis.
'''
    (HERE/'REPORT.md').write_text(report)
    print('Report and final experimental budget summary written from saved results.')


if __name__=='__main__':main()
