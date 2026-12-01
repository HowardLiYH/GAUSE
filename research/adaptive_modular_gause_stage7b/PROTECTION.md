# Causal allocation and historical dependency contract

This is a proposed replacement for G's dependency semantics, not a change to Stage 7A evidence or to the preserved A–F learners. H inherits C's historical fixed-path rule. G uses a conventional single aggregate A-GEM projection on its complete current routed function; no separate GEM constraints or route-distillation loss are added.

## One causal round

1. Receive sixteen current inputs with their observed parent/version tokens. Finalize the previous visit only if the currently observed context changes. Never provide the learner with the environment, schedule, latent components, probe targets or an evaluator-optimal route.
2. G scores four modules per input, fixes top-2 IDs and selected probabilities, and emits predictions before current labels or quality feedback. Store this decision in transient memory. Permuting either target packet must leave these predictions, memberships and current-example update mask unchanged.
3. After feedback, compute one mean squared error on the actual sixteen training examples using those pre-update decisions. The training route equals the causal prediction route for each example. Do not reroute using current loss, EMA or an evaluator. U is the union of their expert blocks plus all 52 router coordinates.
4. Run the common quality/EMA and zero-reference bookkeeping on eight quality rows. G's six quality paths are forced selected pairs, with its current pair-normalized softmax weights. G does not read this EMA for routing or gradients. Discovery/audit packets follow the same 4/4 channel split and 8/8-slot capacities.
5. SGD uses g directly. A-GEM draws the historical rows below, computes m on the current routed functions, projects g in U if needed, clips the joint direction at ten and commits once at learning rate .03. All expert blocks outside U remain exactly unchanged. The allowed router set is global; unselected current router rows can change through the historical correction.
6. Insert replay rows and metadata in matching physical FIFO slots, insert discovery/audit rows, and advance the clock. Record actual zero/nonzero changes separately from eligibility and activation. No evaluator or audit result affects allocation or the update.

G begins this conventional rule at t=0; the cold-start contrast with the preserved forced acquisition path is explicitly part of the proposed comparison. There is no conditional or scheduled router freeze. One joint update is not a promise of equal gradient work across arms.

## Replay membership and target function

Retain five observed capability/version slots and seven FIFO replay observations per slot. A0 and A1 remain distinct. For G, **every previously observed inactive capability with replay rows and a completed prior visit is eligible**, since its predictions depend on the globally trainable router even when its recorded experts do not overlap U. Do not use a single capability route ID to exclude it.

Keep the established sampler: `rng(init_seed,8401,t)` draws five priorities and a 5×7 observation-priority array; sort eligible capabilities by priority then ID, occupied physical slots by stable priority, and choose rows round-robin to a maximum of sixteen. No extra draws, per-shared-module quota, priority by loss or additional replay weighting. Report each capability's exposure and the broader eligibility; observation/replay ceilings are equal, selected rows need not be equal across architectures.

For each selected old row (x,y), compute today's top-2 under today's router and today's expert parameters, then differentiate the **complete weighted predictor** with respect to U. Historical partners outside U contribute to forward prediction but their parameters have zero update permission. All router coordinates remain eligible. Average over rows. This targets the function that would actually serve that old input now; a recorded old route is not assumed to remain suitable.

## Recorded history and its role

At insertion, store a uint8 pair ID and float32 probability of the lower-ID member from the **pre-feedback prediction** for each of the seven retained replay observations. For fixed-pair C/D/H store probability .5; for single-expert A/B/E/F use its route ID and probability 1. An invalid/unoccupied slot has route sentinel 255 and probability zero. The observation ID already supplies insertion time, so no extra timestamp is stored. Route ID interpretation is architecture-specific. Never overwrite a surviving row's history merely because its current route changes.

This adds 175 bytes in existing reserved space; the observation payload and capacities do not change. Coefficient quantization is diagnostic metadata only: it never changes current predictions, gradients, sampling or projection. Log the maximum insertion rounding discrepancy. Pair probabilities are always stored with sorted member IDs, not top-score ordering.

For G, the capability-level dependency mask records the union of modules present in its occupied historical replay routes plus bit 4 for router dependence. Its single historical-route field is −1 and must not be mistaken for absent protection. Finalization time tracks observed visit completion. A–F/H keep their old majority/recency history, masks and sampling; their new per-row record is diagnostic only. Reserved storage and metadata semantics need a new schema version and explicit validation.

A recorded pair and probability with today's expert weights is a **historical-composition diagnostic**, not an exact frozen old function: old expert weights are not retained by the learner. Current-route replay protects neither that old composition nor its former prediction exactly. Both losses and their divergence are reported. No old router snapshots, extra example buffers or hidden historical coefficients are kept outside the declared memory.

## Required finite-step and retrieval diagnostics

At each existing ten-update observation, retain evaluator snapshots of pre/post expert and gate weights plus actual applied updates. Evaluator storage is charged separately and never available to learning. On old independent probes measure current routed loss, best fixed-pair loss, route membership flips, probability changes and second/third logit margins. On replay rows also compare recorded pair/coefficients with current pair/coefficients and record their ages.

Use two frozen-parameter evaluator hybrids: (new experts, old gate) and (old experts, new gate). Measure both signed loss changes, their interaction and the actual joint change. These are local read-only counterfactuals, not alternative trained trajectories. Additionally hold each probe's old pair and probabilities fixed to expose expert-only loss change without any router movement. For the gate-only hybrid, compare updated weights on the old pair against unrestricted updated top-2 to separate smooth reweighting from membership-switch effects; the decomposition is order-specific and can contain negative terms.

Report sampled aggregate and per-capability gradient signs, independent-probe signs, finite-step replay/probe damage, positive transfer and retrieval changes separately. A-GEM is not presumed adequate at hard-switch boundaries. Passing first-order compatibility cannot establish fixed membership, retained competence or independent backups. None of these diagnostics triggers a freeze, new optimizer, protection sweep or alternate training branch in this study.

## Bookkeeping and ambiguous context

G retains observed parent/version registration, timestamps, zero-reference counts and assessment/audit refresh rules. Its unused capability-level historical-route field and last-learning-route fields remain −1, ownership remains −1, and the old final-50 route ring remains −1 with count zero. On observed context transition, explicitly set the previous capability's finalization clock without reading that unused ring. Maintain G's historical replay dependency union and router bit directly from occupied metadata; do not reuse the old single-route validator. Its `module_commits` counts batch-union opportunities; per-example counts are separately emitted to observer logs.

For valid contexts, G's route is exclusively a function of its current weights and the twelve observed inputs. Training rejects unknown or mixed capability/version batches as before. On evaluator-only ambiguous A inputs with token zero, G may emit its literal input-conditioned prediction, marked `version_unknown` and uncertified, without assigning an evidence slot, changing pointers or inserting observations. A–F/H keep the historical causal parent-pointer fallback. This is an additional descriptive policy difference, not version identification or a primary endpoint. The evaluator must never replace the ambiguous token using its true A0/A1 label.
