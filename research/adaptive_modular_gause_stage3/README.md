# Adaptive Modular GAUSE — Stage 3: stable learning allocation

**Completed and verified, 30 November 2026.** This separately authorized study tested a fixed ten-update commitment interval. None of the sixteen primary contrasts met the full criterion; matching remains the working reference. Read the [report](REPORT.md), [reproduction instructions](REPRODUCE.md), and [publication record](PUBLICATION.md). It preserves Stage 2 and the original investigation's conclusions. It does not validate Adaptive Modular GAUSE in advance or authorize Stage 4.

The controlling instruction is the verbatim [Stage 3 directive](USER_STAGE3_DIRECTIVE.md), continuing the [original research plan](../adaptive_modular_gause/USER_RESEARCH_PLAN.md). Read the [prospective design review](DESIGN_REVIEW.md), [mathematics](MATHEMATICS.md), and [protocol](PROTOCOL.md). The exact previous root README is [archived](archive/README-at-e646323.md).

## Progress checklist

Boxes describe verified work, not intentions.

- [x] Preserve the directive, prior README, and hashes of all 5,614 prior tracked files.
- [x] Review the intervention and document its causal and quality-gate limitations.
- [x] Specify five allocation policies, two update rules, twelve fresh environments, and 480 reporting trajectories.
- [x] Audit previously recorded seeds and select reporting environments using metadata only.
- [x] Verify the implementation, exact inherited baselines, causal timing, and checkpoint resumption (121 tests passed).
- [x] Complete bounded profiling/preflight and pass the CPU resource gate (60 preflight trajectories; conservative total projection 1,730.28 CPU-seconds).
- [x] Lock the scientific sources, protocol, and reporting configuration before reporting.
- [x] Complete and verify all 480 reporting trajectories, including raw hashes, causal memory, shared acquisition, and preservation of prior files.
- [x] Complete the sixteen primary contrasts, four interactions, retention guards, and stability diagnostics.
- [x] Complete the secondary offline Stage 2 analysis without new training.
- [x] Complete the report, figures, reproduction instructions, and preservation/delivery audit.
- [x] Publish the verified package to GitHub main and verify the remote commit.
- [x] Stop at the Stage 3 boundary.

## Scope and decision rule

The five policies are continuous/persistent quality-gated GAUSE, continuous/persistent competence-only, and unchanged adaptive balanced matching. Each uses SGD and A-GEM. Two initializations and two return conditions are paired within twelve environments; environments are the independent units. Persistence selects immediately on an observed task transition and every ten updates within that visit. Its quality gate is guaranteed only at selection.

Four primary contrasts separate persistence, affinity, and matching. The full criterion retains a 10% practical improvement, uncertainty/multiplicity checks, broad environment coverage, and all six environment-level retention guards. A persistence benefit alone does not establish an affinity benefit. Same-state alternative decisions and switching associations are diagnostics, not alternate trajectories or causal effects of individual switches.

The budget is 7,200 CPU-seconds, with at most two workers and one numerical thread each. All tests, development runs, reporting, verification, analysis, and failed attempts are charged. Historical replay remains a read-only Stage 2 comparison. Stage 4 responsibility transfer, new routers, plasticity renewal, interval/affinity sweeps, and world-model/control experiments remain unstarted and unauthorized.
