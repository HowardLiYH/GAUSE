# Implementation sequence and verification gates — not yet executed

Final protocol approval is the first gate. The static [design audit](verification/design_audit.json) is complete; **none of the neural tests or trajectories below has run**. Do not mark implementation boxes complete on the strength of this document.

## 1. Implement isolated modules and state

After approval, create an isolated Stage 7A package with model/composition, packed state, selector, learner, observer, runner and analysis components. Keep the existing generator and every historical implementation/result immutable. Data definitions and current design files remain versioned; record implementation source hashes separately before reporting.

Implement all A–F forward functions, exact pool initialization/repacking, complete-path gradients, common state layout, B/E matching and common C/D/F selector. Preserve old B/E gradient operation order through a dedicated single-expert path, including concatenated replay. Build controlled step interfaces that fix serving before receiving targets; a split `predict` / `observe_feedback_and_learn` API or equivalent immutable pre-feedback decision record is required. Keep evaluator inputs outside this API.

## 2. Necessary tests

| Area | Required evidence / pass condition |
|---|---|
| Counts/layout | Exactly 448 trainable parameters in all arms; zero hidden gate/head/optimizer parameters. Active counts A=448, others=224. Packed state exactly 14,336; verify every offset/non-overlap/array-view sharing, 115 example slots and scratch accounting. |
| Composition | Hand-computed tiny-module examples and full-width fixtures verify additive complete paths; C enumerates all six pairs, D exactly three shared paths. No single-module loss substitution. |
| Gradients | Centered finite differences for every parameter on one deterministic small batch per architecture, step 1e-6 with tolerance `atol=1e-6, rtol=1e-4`; inspect boundary/rounding exceptions instead of relaxing silently. Test historical full residual with restricted blocks and zero inactive entries. |
| Initialization | Raw pool reconstruction exactly matches both preserved width-16 experts. C(0,1), C(2,3), D(0,1) match original functions to floating tolerance. Verify gain in both A's forward and gradient. Analytic expected scale factors are exactly Hc²=16 and Hc²/16=1; report observed preflight output/Jacobian/loss-gradient norms without tuning. No extra initialization sweep. |
| Prefix | Same current/scoring data and 100 learning updates; correct route 0. B/E/F forced-prefix parameter learning should agree exactly with preserved expert-0 updates; C/D use mapped-function/gradient tolerance, not byte identity. Serving-route differences are separately recorded. |
| Causality | Poison evaluator/schedule/latent fields; learner cannot access them. Alter current training targets with scoring fixed: serving and learning-route decisions unchanged, gradients may change. Alter current scoring targets: serving unchanged, later learning choice may change. Mutate discovery/audit results: no allocation/gradient changes. |
| Selection/ties | Exact minima only; deterministic inherited serving tape; training retains incumbent tie then lowest route ID. Check every six/fourteen matching map, version-local last path, unseen neutral priors, and no incumbent penalty on first observation. |
| Update permissions | One joint commit, correct block opportunities/actual changes; inactive weights bitwise unchanged. No optimizer state moves an inactive block. All active derivatives share the composed residual. |
| Historical metadata | Final-50 majority and recency ties; transition only on observed context change; current-visit exclusion; terminal evaluation no finalization; route ID equals stored mask. Revisit refreshes only on completion; no unobserved capability eligible. |
| Replay | Exact ordered IDs, count≤16, seven slots/capability, version/channel integrity, fixed RNG draws. Test shared-only overlap, routed-only overlap, both and no overlap. Compare selected-row restricted gradient with a direct per-example reference. B/E concatenation matches old arrays exactly. |
| A-GEM | Compare projection to analytic half-space solution and a tiny independent constrained-solver fixture. Zero/tiny memory, conflict/nonconflict, cancellation, zero current gradient, clipping and unsupported/NaN inputs. Raw sampled constraint residuals within scale-aware tolerance; inactive entries exactly zero. No finite-step guarantee asserted. |
| Assessment/cache repack | Same discovery/audit row IDs, first-fill/consume events, candidate decisions and zero-reference samples for B/E; removed cached estimates do not affect policy. Model/EMA/owner/replay gradients agree with observers disabled except audit-only state/counters. |
| Version/evaluator isolation | A0/A1 evidence/EMA/history independent, wrong version insertion rejected, unknown version uncertified. Probe/latent arrays never persist in learner/checkpoint payload. Boundary evaluations cannot advance history or generate a future key. |
| Continuation | For every preflight arm save at update 550, restore state and stateless tape, reproduce the next 100 steps exactly including route/replay/update state; compare against the uninterrupted full preflight run. This prefix crosses a visit boundary. |
| Baseline parity | B/E × SGD/A-GEM on environment 51001/init 51008: exact parameters, EMA, ownership, historical route, served decisions/losses, replay IDs and evidence contents for all 1,200 steps against preserved Stage 6B preflight. Compare semantic fields across repacked offsets. Do not require byte-identical headers, caches or new work counters. |
| Work accounting | Hand-enumerate miniature complete calls and compare actual forwards/backwards/compositions/commits/selected rows. Detect hidden array copies; peak learner scratch ≤65,536 payload bytes. Validate process RSS units and one numerical thread. |
| Outcomes/statistics | Complete paths for oracle loss, unchanged twenty endpoints, exact 18-test family and 2,880 guard rows; independent calculation of paired effects/Holm. Verify constant vectors, missing runs, zero denominators and pure synthetic statistics fixtures; never tune using fresh environments. |

Baseline parity and all mathematics/causality checks are blockers. Fix implementation bugs using only the old preflight environment and analytic fixtures; log failed attempts/costs. No scientific protocol changes under the label of a bug fix.

## 3. Bounded preflight and source lock

Run exactly twelve complete preflight trajectories (six architectures × two rules) on old environment 51001/init 51008. Reuse their B/E arms for four parity comparisons with saved historical references, rather than retraining four extra baselines. If a reference cannot provide a needed intermediate, reconstruct only that old reference with its unchanged source and charge the cost. Perform twelve 100-step continuation checks from saved states. Do not add exploratory training seeds, hyperparameters or another architecture.

The complete diagnostics, compressed artifacts and timing regions must match reporting. Read-only boundary/probe calls receive the current observed key, never a future schedule for policy use. Include setup separately and whole-trajectory CPU in the gate; no time-consuming observer may be added after timing. Verify preflight-scale outputs/gradients are finite and consistent with the analytic construction; large scale anomalies block reporting, not trigger silent retuning.

Check actual charged cost +2×288×worst preflight CPU +1,200 reserve≤7,200, scratch limits and finite outputs. If unsuccessful stop for review. If successful, hash all source, approved design/configuration, exact seed list, analysis and resource definitions before generating any reporting environment. The current proposal lock does not substitute for that later executable-source lock.

## 4. Execute once and report all evidence — only after approval/gates

Use fixed order environment, initialization, architecture A–F, rule SGD then A-GEM; randomized order is unnecessary for deterministic CPU calculations, but record thermal/runtime conditions and wall time. One worker/thread. Fresh initializations must restart every arm from its pool; no trained state passes between trajectories. Do not inspect partial results to choose architecture, seed, routing or endpoints.

Publish raw traces, selected sample IDs, snapshots/continuations, curves, environment-level tables, tests/guards, all frozen-state/module-removal diagnostics, resource ledger and reproduction instructions. Recompute analyses from raw artifacts using independent verification formulas; verify no old source/result changed. Aggregate repeated updates within environments, disclose conditional initialization uncertainty and any aborted/incomplete runs. Push the verified result to GitHub main under the existing publication authorization, then stop for review. Further learned routing, matched-route training ablations or new domains require separate authorization.

Stage 7A is experimentally finished only when all approved arms/endpoints and verification gates are complete **or** a documented feasibility/validity stop has been reported as incomplete. A successful algorithm is a separate question determined by the locked criteria; a negative completed study also finishes the stage.
