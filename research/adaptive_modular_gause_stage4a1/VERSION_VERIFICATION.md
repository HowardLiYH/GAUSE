# Version-consistent information, evidence and memory

**Proposed contract, not an implemented verifier.** The central distinction is between recognizing a change and knowing which retained function a query asks for. A version label does not establish competence; a competent model does not establish that it will be selected correctly.

## Information available before prediction

At step t, observable information is Iₜ=(past inputs/targets, current input uₜ, workload rₜ, any externally measured context cₜ). The current target yₜ, latent generator directions, true component coefficients and future schedule are not in Iₜ. A capability identifier s=(workload, version token, input-domain/schema contract) denotes a target relationship and the domain on which it must be retained. For the primary design, A₀ and A₁ have genuinely recorded configuration tokens before their targets; those tokens are exposed equally to every arm.

| Question | What answers it | What it does not establish |
|---|---|---|
| Did drift occur? | A causal change alarm from past errors/inputs | Which old version returned, or whether change is novel |
| Which version is active? | Reliable context token, or a separately validated causal inference process | Whether its model survived |
| Is the old version retained? | Current model evaluated on correctly indexed old-version evidence | Whether the server will select that model before seeing yₜ |
| Can the correct version be retrieved now? | Version identification plus an adequate pre-target selected predictor | Universal future correctness |

Primary context is explicit, not an implemented drift detector. Inferred-regime settings would need a separate state-estimation model with its own error and memory budget. A continuous descriptor such as payload needs a defined tolerance/domain; equal rounded values do not automatically identify equal dynamics. A context mismatch or within-key drift makes the old evidence contract uncertain. Old capability is retired only by an explicit problem-level relevance decision, never merely by a drift alarm.

## Why unobservable conflicting versions cannot always be retrieved

Let a hidden version V be equally likely to request noiseless targets f₀(u)=+1 and f₁(u)=−1, with identical observable input/context and no predictive information in history. For any pre-target prediction a,

\[
\mathbb E[(a-y)^2\mid I_t]
=\tfrac12(a-1)^2+\tfrac12(a+1)^2=a^2+1\ge1.
\]

Storing two perfect experts does not change the missing information. More generally, with posterior p=P(V=0\mid Iₜ), minimizing p(a−f₀)²+(1−p)(a−f₁)² gives a*=pf₀+(1−p)f₁ and residual error p(1−p)(f₀−f₁)², plus observation-noise variance. It vanishes only when the functions agree or the version is identified. Detecting a previous change can make p informative under persistence assumptions; it cannot guarantee identifying an unpredictable current switch before its first target.

Unknown context therefore yields `version_unknown`, not a guessed verified identity. In the proposed fixed-state unknown-context diagnostic, the declared fallback uses the most recently observed version's EMA winner, with unknown context scalar 0, and counts every prediction error; it is not claimed to attain the Bayes lower bound. Do not omit unknown cases or merge their examples into A₀/A₁ evidence. This first design does not allocate an extra unknown-example archive: unknown data are not retained as version-certified memory. Whether to learn from such data would be a separate future contract, not hidden state inference here.

## Evidence design within the original 14,336-byte allowance

Reserve **five immutable capability buckets from the start**, including an initially empty A₁ bucket. Each gets **7 replay examples +16 assessment examples**. Do not lend the empty A₁ space to A₀ and later silently discard A₀ evidence. A₁ data never refresh A₀; a returning A₀ refreshes only its own bucket.

Each stored example remains 112 bytes: twelve float64 input coordinates (96), observed float64 target (8), and uint64 observation ID (8). The ID encodes observation step and position in the known fixed batch/channel schedule. Separate fixed replay/assessment subarrays identify the data channel. The immutable bucket header identifies task, version and schema; per-example duplicate strings are unnecessary. Version context and workload one-hot also remain in the stored input. This layout accounts for identity/timestamps without pretending they are absent. Reusing a bucket for another version is forbidden while it contains evidence.

| Storage | Calculation | Bytes |
|---|---|---:|
| Replay | 5×7×112 | 3,920 |
| Assessment | 5×16×112 | 8,960 |
| Five packed capability records | 5×256 | 1,280 |
| Global manager/allocator-interface state | fixed | 176 |
| **Total** | | **14,336** |

This exactly matches the historical **128-example byte allowance**, but holds 115 examples because metadata costs space. Model parameters remain 448 float64 =3,584 bytes. Existing common engine state is separate; all newly introduced version, verification and routing state is charged inside the table. The new table even pays the full five-version EMA cost rather than claiming its historical four columns as a free credit. Actual object/container overhead and transient workspaces must fit a measured common implementation budget before a future run; this is a packed-array design, not a claim about Python dictionaries.

Each 256-byte capability record is budgeted as follows:

| Fields | Bytes |
|---|---:|
| Workload, version token, capability ID, schema ID: four uint32 | 16 |
| Status (1), responsibility bits (2), audit-used mask (1), three buffer fill counts (3), three ring positions (3), padding (6) | 16 |
| Last observation, verification and handover steps: three uint64 | 24 |
| Evidence revision: uint64 | 8 |
| Two expert parameter revisions: two uint64 | 16 |
| Frozen zero-reference squared-target sum/count: float64 +uint64 | 16 |
| Two EMA losses and two observation counts | 32 |
| Discovery and audit losses for two experts: four float64 | 32 |
| Discovery/audit query counters: two uint64 | 16 |
| Audit-block ID: uint64 | 8 |
| Previous incumbent ID and enrollment flags: two uint32 | 8 |
| Fixed reserve for additional flags/scalars and alignment | 64 |
| **Per capability** | **256** |

Global 176 bytes cover current-version bucket pointers for four workloads (16), two model revisions (16), current step (8), unknown-observation counter (8), four scalar allocator/interface settings (32), four schedule counters (32), two fallback weights (16), and 48 bytes fixed reserve. No unbounded list of historical versions, losses, contexts or routing statistics is allowed. Research logs are external observers and cannot feed the deployed manager. Five is a hard capacity limit: on a sixth retained version, report capacity exhaustion and stop eligibility; do not evict a still-required version or quietly increase memory.

## Version-indexed serving and matching interface

The proposed prediction rule remains EMA selection, but its table becomes **2×5 capability versions**, not 2×4 workload labels. This is an explicit interface/information change and must be shared by all arms; it is not a result obtained with the old router unchanged. No learned new routing network is proposed.

For a known query s, select the unique lowest historical EMA expert before its target; record ties and unknown state. On recurrence, select the existing s column rather than overwriting it with the latest version of A. Updating protection membership also uses capability identity: A₀ is inactive and potentially protected while A₁ is active, even though their parent workload is the same.

The balanced matching reference can still assign four parent workloads two per expert, consulting the most recently **observed** version column through four pointers. This does not imply the map serves both A versions well. The parent map, per-version prediction choice and per-version retention owner remain distinct. These indexing changes require future implementation approval. The current matching/server/protection sources remain unmodified.

## Causal data channels and operational verification

Keep the historical allowance of 16 training and 16 quality labels per step. In a future implementation split quality labels by fixed position into **8 scoring, 4 discovery-assessment and 4 withheld-audit** examples. Scoring alone updates matching/EMA; assessment examples never supply training/replay gradients. This reduces scoring data relative to the old benchmark and is a disclosed common change, not additional free labels for the candidate. All arms use exactly the same split.

The sixteen assessment slots per capability contain eight discovery and eight audit examples. Discovery can be reassessed on current weights at fixed ten-update checks; keep timestamp, model revision and reuse counts. Audit examples are held out from gradient training, allocation, serving statistics and discovery-based candidate selection. A completed eight-example audit block may be opened once for a proposed decision and then marked consumed. Do not blend fresh and consumed rows into an alleged fresh test. Refresh happens **in place**: invalidate the old audit block when replacement starts, fill the same eight slots from actual observations of that version, and mark the block unavailable until all eight new examples have arrived. There is no second staging buffer. Dormant versions have no free audit refresh. The 64-target zero reference stores only its running sum/count, not 64 additional examples.

Estimate εₛ=.5 times the squared-target mean from the first 64 observed **scoring** targets for that version, frozen thereafter. The .25/.75 thresholds are diagnostic sensitivities. Proposed discovery eligibility retains both-expert adequacy, receiver-relative tolerance max(.01,.1×incumbent estimated loss), and .05-zero-reference receiver margin. Check the separate audit block before any future handover. Until enough data/reference targets exist, report `insufficient_evidence`. Older-than-300-update evidence is marked stale and blocks an operational handover in the conservative candidate contract; retain age-stratified diagnostics to assess that arbitrary operational limit. Recurrence can refresh evidence without declaring the old capability obsolete.

States should distinguish `adequate_estimate`, `inadequate_estimate`, `uncertain`, `stale`, `version_unknown`, `uncovered` and `unobserved`. An assignment to an uncovered capability cannot create competence. If discovery/audit disagree, evidence has already been adaptively consumed, or the version contract is violated, the manager defers. Prediction can still use the declared baseline fallback, with error counted.

## What sixteen examples can and cannot establish

Version-consistent storage fixes **which target** an assessment concerns. It does not fix sampling error or prove current whole-distribution competence. Stage 4A's false declarations are preserved as motivation for uncertainty, not dismissed by introducing labels.

Even in an idealized fixed-model, independent, bounded [0,1] loss setting, a one-query Hoeffding margin at n=16 and δ=.05 is √(log(20)/32)≈.306. A .05 empirical margin is not a 95% guarantee. Actual squared loss is unbounded, models can become adaptive to earlier decisions, and repeatedly inspected data are not fresh. A withheld block makes a narrower pre-decision independence argument possible if every information path is respected; it does not supply a theorem for unbounded MSE or repeated full learning trajectories.

This design therefore **makes old/new verification well-defined and auditable within budget; reliable verification remains an empirical and mathematical question**. The first recommended future gate measures false declarations, missed adequacy, uncertainty/deferral and evidence availability without transferring responsibility. If the fixed budget produces mostly uncertainty, report that result; do not relax thresholds, reuse audit data as fresh, borrow evaluator samples or expand storage until a handover becomes possible.
