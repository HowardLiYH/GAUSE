# Reusable-capability problem specification

**Stage 4A.1 design only.** No generator, model or experiment implementing this specification has been created or run. The original benchmark and its negative Stage 4A feasibility result remain intact. Values below are proposed before outcomes exist, not empirically selected to favor GAUSE.

## Recommended concrete setting: recurring, versioned calibration functions

The motivating problem is a small predictor serving several related measurement/calibration workloads. Some outputs depend on the same physical features, while a recorded calibration revision changes one workload's mapping. Old equipment/configurations can return, so an old version remains relevant. This is a synthetic supervised mechanism model of that situation, not evidence from real sensors or a world-model/control benchmark.

There are four workload labels A, B, C, D and five retained whole-task capabilities A₀, A₁, B, C, D. Version identity comes from an externally visible configuration token available **before** the target. It is not a hidden generator state exposed only to the proposed method. All comparison arms receive the same token.

Let u∈R⁷ have distribution N(0,I₇). In each future independent environment, choose five orthonormal directions w₀,…,w₄∈R⁷ without reference to performance. Define reusable latent functions

\[
h_j(u)=\frac{\sin(1.5w_j^Tu)}{\sqrt{(1-e^{-4.5})/2}}.
\]

The orthonormal Gaussian projections are independent standard normals. Each hⱼ has mean zero and variance one: E[sin²(1.5Z)]=(1−E[cos(3Z)])/2=(1−e⁻⁴⋅⁵)/2. The latent functions, their directions and coefficients below define the generator, not deployable oracle features.

| Capability | Target mean | Scientific role |
|---|---|---|
| A₀ | h₀ | Original calibration |
| B | (h₀+.5h₁)/√1.25 | Related workload with a meaningful private component |
| C | (h₀+.5h₂)/√1.25 | Another related workload; unequal family size |
| D | (h₃+h₄)/√2 | Different computation, with two components |
| A₁ | (h₀+h₄)/√2 | New calibration combines familiar structure differently |

Observed targets are y=fₛ(u)+ξ, ξ∼N(0,.1²), independently across examples. All five noiseless targets have variance one, so scale alone does not make one capability easier to certify. Noise, latent directions and coefficients are unavailable to the policy; a causal zero-predictor reference must be estimated from observed data. The evaluator can use fresh independent probes, latent components and exact risk identities only for diagnostics.

The network input stays twelve-dimensional: **seven continuous features + four workload one-hot entries + one version-context scalar**. The scalar is −1 for A₀, +1 for A₁ and 0 for B/C/D. This deliberately replaces one of the historical eight continuous inputs with context; it is an explicit new problem contract, not a silent change to the old benchmark. Two width-16 tanh experts retain 448 total trainable parameters. Unknown A context is represented separately as unknown to the manager; a zero scalar must not be mistaken for proof of a known A version.

An example future sequence is twelve 100-update visits:

**A₀ → B → C → D → A₁ → B → A₀ → C → D → A₁ → A₀ → B.**

This provides initial acquisition, changed-version adaptation and old/new recurrence. The schedule is evaluator-known, not supplied as a future-demand oracle. Exact seed selection, counterbalanced orders and any empirical execution require another approval and a source/seed lock. A return generates new observed data for that version; there are no free labels from dormant versions.

## Reuse is possible; duplicate whole-task competence is not assumed

Learning h₀ could help A₀, B, C and A₁. Learning h₄ could help D and A₁. But an expert trained on B is not thereby an accurate predictor of every task using h₀.

For an ideal predictor of B evaluated on A₀, independence gives

\[
\mathbb E[(f_B-f_{A_0})^2]
=(1/\sqrt{1.25}-1)^2+(.5/\sqrt{1.25})^2
=2-2/\sqrt{1.25}\approx .211.
\]

That oracle comparison can pass a .5-of-zero absolute threshold, yet it is much worse than an accurate A₀ incumbent and can fail the inherited relative-deterioration tolerance. Actual trained experts also see different workload one-hots; extrapolating B's function to A's input token is not guaranteed. Thus this calculation demonstrates structural relatedness, **not an expected handover count**. It does not justify relaxing relative quality or forcing both experts to learn A.

Capacity is constrained by fixed weights, stored evidence and one committed update per step. Four workloads do not prove that 448 parameters are insufficient: these functions may all fit. Capacity pressure must eventually be diagnosed through acquisition/retention and matched model-size references, not inferred from task count. Exact duplicate tasks, hand-picked expert assignments, forced backup warmups and weak uniform-only baselines would create misleadingly favorable conditions and are excluded.

## Other candidate settings requested in the directive

| Setting | Generator and independent motivation | Capability, information and backup plausibility | Capacity and suitable references |
|---|---|---|---|
| A. Compositional regression | General fᵣ=Σⱼaᵣⱼhⱼ with fixed, outcome-independent coefficient templates; reflects shared sensing features and task-specific responses | Whole-task risk is primary; latent-component recovery is evaluator-only. Labels/context are observed, coefficients and true module graph are hidden. Shared structure permits transfer but need not create independent adequate experts | Fixed experts/monolith with SGD, replay and A-GEM; later a parameter-matched modular library. Count heads, gates and all protected evidence |
| B. Recurring combinations | Present combinations of a fixed primitive set, then old combinations and a new combination; separates recurrence from learning a novel primitive | A capability includes the combination and its input distribution. If a recipe is physically observed, provide it equally; otherwise do not use generator coefficients as a router. Independent backups remain an empirical question | Fixed-head/shared-feature references, replay, MNTDP/LMC-inspired bounded adaptations. Explicitly label adaptations rather than claiming exact reproductions of growing methods |
| C. Unequal families/requirements | The concrete A₀/B/C versus D arrangement above, with D requiring two unrelated terms; unequal real workload structure rather than a balanced artificial partition | Same task/version information to all methods. A three-task family might fit one expert more economically than two unrelated tasks; alternatively a frequent task may demand more update throughput | Balanced and unbalanced matching, then soft-load/capacity-aware variants only in separately approved M2 work. Count-weighted, frequency-weighted and functional costs are different |
| D. Observable dynamics changes, future motivation only | A possible future model is qₜ₊₁=qₜ+Δt vₜ and vₜ₊₁=vₜ+Δt[(uₜ−b vₜ−k qₜ+Fₜ)/m]+noise, with recorded payload/configuration changes | One-step transition accuracy over a stated state/action domain is the capability. A measured payload may be context; unknown friction is not an oracle input. Hidden dynamics, future trajectories and true parameters remain evaluator-only. Reusable force/inertia structure is not an independent backup | Linear/system-identification predictors, monolithic dynamics networks, replay/protection, later fixed modules. Count state-history storage and excitation requirements. One-step prediction does not establish rollout or closed-loop control value. No simulation or control experiment is authorized |

The concrete setting combines A–C without requiring a new model architecture. D remains a motivation for later work, not part of the proposed first empirical gate. The compositional-learning and system-identification literature motivating these distinctions is reviewed in [LITERATURE.md](LITERATURE.md).

## Proposed measurements and limits

Keep whole-task population-best loss, served loss, acquisition, forgetting and return error separate. At each ε, count adequate experts; separately measure component transfer, input-conditioned complementary competence, module dependencies and resource use. Probe latent hⱼ only as an evaluator diagnostic; never protect an oracle primitive gradient unavailable from actual labels. A predictor that covers disjoint input regions may yield useful composition without either expert independently meeting the full-distribution risk requirement.

Use .25/.50/.75 zero-reference thresholds as fixed sensitivities; .50 is the proposed operational threshold. No future setting is selected by which threshold maximizes handovers. The present recommendation is to study **version-consistent functional state first**, not to launch passive transfer simply because this task specification contains shared functions.
