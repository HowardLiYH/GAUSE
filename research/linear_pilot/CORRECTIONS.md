# Correction ledger

Historical code and Reviewer 2's code/results remain unchanged. “Implemented” below refers exclusively to `linear_allocation_v1`, not a silent patch to upstream GAUSE.

| ID | Change or decision | Classification | Verification / limit |
|---|---|---|---|
| C01 | Freeze CL retention sources and give the linear substrate a separate name | Reference/documentation correction | Source hashes and separate research directory |
| C02 | Treat seed 0 as a valid seed; separate environment, initialization, allocation, serving and evaluation randomness | Reproducibility bug fix plus explicit coupling design | Exact repeatability tests, including zero |
| C03 | Pre-generate common raw streams across arms and conditions; changing evaluation cannot change training | Experimental-design correction | Stream hashes, condition-pairing and probe-invariance tests |
| C04 | Score the served prediction before training and before using its target to route serving | Evaluation correction; changes the measured estimand | Hand-check pre-update test, stored pre-update losses and selected server |
| C05 | Use the same past-loss EMA server for all primary arms | Substantive serving-policy change for identification | Target-free serving function; identical policy parameters |
| C06 | Replace accuracy/threshold/min-max signals with 1/(1+MSE/1.01) | Substantive quality-definition change for regression | Monotonicity/bounds test; public generator scale |
| C07 | Give every arm both pre-update losses and the same post-update quality probe allowance | Information/resource correction | Full-feedback contract; identical forward-example ledger |
| C08 | Use one SGD update on one winner, not summed fractional weights across multiple recipients | Resource-definition correction | Exact recipient/update counts and gradient check |
| C09 | Store affinity in log space with stable normalization | Numerical bug fix, same exact-arithmetic EG | Log-ratio invariant, nonwinner invariance, recovery after probability underflow |
| C10 | Retain CL commitment score and quality-weighted EG; fix lambda=.5, eta=.3 | Fixed algorithmic reference, not a discovered optimum | Locked source/config; no comparative hyperparameter search |
| C11 | Verify learning rate .1 on a separate single-task development seed | Stability control | Expected risk falls from 1.01 to .01021648; no pilot-based LR selection |
| C12 | Match 16 trainable weights and 224 bytes of persistent numeric arrays across arms | Capacity and state-budget correction | Per-run ledger; full process memory reported separately |
| C13 | Add 12 indexed-monolith equivalence runs outside the approved 48 | Supplementary control, not neural architectural evidence | All trace fields exactly equal to fixed assignment |
| C14 | Evaluate frozen returns at 0,1,5,20,50 updates and both tasks, including old/new A separately | Evaluation correction | Exact event timing; 1,800 event records across 60 runs |
| C15 | Preserve per-round parameters, winners, serving choices, losses and affine state | Auditability improvement | 60 complete trace archives with hashes |
| C16 | Hash source/config/stream for resume; archive source and save block checkpoints atomically | Reproducibility bug fix | Interrupted runs resume exactly; wrong-identity checkpoint rejected |
| C17 | Report environment-level paired differences and all individual runs | Statistical correction | Three independent environments; no pseudo-replication or superiority p-value |
| C18 | Diagnose learner-label permutation and serving ties before attributing improvement | Post-hoc interpretation check, not protocol retuning | Every V4 weight trajectory equals fixed under one label permutation |

## Explicitly deferred, not claimed repaired

- M1: the historical always-success update, prior mismatch, threshold objectives, winner-conditioned posterior interpretation, Gaussian TS assumptions and EXP3 feedback accounting. They are documented in the review; the new linear predictor has no method bandit. A corrected bandit reference must specify its own observation model before M1 is resumed.
- M3: multiple-recipient updates, replay and similarity-based sharing. No budget-matching claim for these arms has been established.
- M4/M5: fixed share, discounting, entropy regularization, detectors, resets or deliberate exploration. Adding any is an algorithm change requiring its own comparison.
- Regime inference: all current labels are supplied. No latent-regime detection claim is supported.
- A conventional globally parameter-matched neural monolith with shared hidden weights. The indexed linear control is deliberately not advertised as such a model.
- Corrections to historical README/paper claims, upstream cleanup, publication, merge or push. Those materials were preserved for review rather than rewritten during this study.

The implemented reference is complete for the approved linear pilot. It is not a claim that every historical GAUSE pathway, proof or proposed sweep is now corrected.
