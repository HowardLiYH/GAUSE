# Stage 6A resource accounting

**Charged total: 313.788111 CPU-seconds (5.23 CPU-minutes), below the 7200-second ceiling.** This comprises 133.788111 measured scientific child CPU-seconds plus a declared 180-second allowance for routine reading, editing, provenance/package checks and Git publication. The allowance is accounting reserve, not a measured claim about those routine operations. All scientific commands, including tests, profiling, analysis and verification, are in the [ledger](results/resource_ledger.jsonl).

One CPU worker and one numerical thread were used. Maximum recorded child peak RSS was **210,223,104 bytes (200.48 MiB)** on the recorded macOS platform. GPU use, new neural training updates and new training trajectories were all **zero**. CPU time is user plus system child time; it is not wall-clock elapsed time or an estimate of training cost.

| Scientific command | CPU-seconds | Exit code |
|---|---:|---:|
| `.venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage6a/tests` | 0.496258 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.diagnose profile` | 3.600729 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.prepare` | 1.832439 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.diagnose offline` | 66.190203 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.analyze` | 1.874917 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.verify` | 36.520190 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.supplement` | 1.170826 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.propose_seeds` | 18.676441 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.audit_analysis` | 3.391661 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6a.make_tables` | 0.034447 | 0 |

The four profile runs read already-existing Stage 5C preflight checkpoints. The full diagnostic reads 96 already-existing reporting runs. No failed scientific command is omitted. The original conservative projection was 1578.43 CPU-seconds including reserve, well below the ceiling. [Profile gate](verification/profile.json).

## Observer work, separate from learner computation

The offline observer deliberately calculates both separate and aggregate historical gradients at identical states. Their example counts are equal within each route; calculating both for comparison doubles that historical work in the observer. It does not give a proposed learner extra replay examples. The probe observer is much more expensive in examples than the small mathematical projection. The table counts work by operation; repeated references are not new training observations.

| Counted operation | Four existing-run profiles | 96-run offline diagnostic |
|---|---:|---:|
| `aggregate_history_gradient_calculations` | 380 | 9,111 |
| `aggregate_history_gradient_examples` | 4,900 | 116,523 |
| `current_gradient_calculations` | 476 | 11,424 |
| `current_gradient_examples` | 7,616 | 182,784 |
| `historical_current_examples_reconstructed` | 7,616 | 182,784 |
| `probe_forward_examples` | 9,338,880 | 224,133,120 |
| `probe_gradient_calculations` | 1,520 | 36,480 |
| `probe_gradient_examples` | 3,112,960 | 74,711,040 |
| `qp_active_subsets_tested` | 1,976 | 46,395 |
| `qp_calls` | 476 | 11,424 |
| `recorded_postscore_examples` | 3,808 | 91,392 |
| `sampled_loss_forward_examples` | 9,800 | 233,046 |
| `separate_history_gradient_calculations` | 800 | 18,894 |
| `separate_history_gradient_examples` | 4,900 | 116,523 |

Current-gradient and history-gradient example counts each imply their corresponding forward/backward evaluation in the inherited NumPy differentiation routine. Additional selected-expert training-loss checks evaluate 32 examples per saved state (two experts × 16); recorded postscore checks evaluate eight. Probe forward-only calls and probe-gradient example counts are listed separately. Array loading, evidence validation, sampling, QP verification and linear algebra are included in measured CPU/RSS, not represented as a claim of exact hardware FLOPs.

The diagnostic QP enumerates at most sixteen subsets per state. The offline count records the number actually considered. The independent verification additionally checks all 11,424 KKT certificates and compares 24 fixed real-state solutions with SciPy SLSQP; the eight numerical tests include further synthetic vector problems. These are mathematical tests, not neural experiments.

## Stored model, evidence and temporary work

The preserved architecture has 448 float64 expert parameters (3584 bytes). Its packed evidence/manager allocation is 14,336 bytes, with seven replay observations per capability and separate assessment channels. Learner history/counters, Python objects, copies and diagnostic outputs are not silently included in either figure; process RSS and source checkpoints retain their actual overhead.

For one selected expert, a maximum four-row × 224-coordinate float64 historical-gradient matrix occupies 7168 bytes. A 4×4 Gram matrix occupies 128 bytes and four dual values occupy 32 bytes. Current/aggregate/projected vectors, normalized copies, active-set candidate arrays, restored model/state copies, probes and numerical-library temporaries add more memory. These lower-level array sizes are not a total peak-memory claim. No gradient/subspace state is installed persistently in a learning policy.

A future A-GEM/GEM comparison must match historical observations while separately charging multiple gradient calls, QP work and temporary memory. The Stage 7A designs match 448 expert parameters initially; router parameters, composition heads, activation work, training allocation and protection overhead remain explicit additional resources. Sparse activation alone is not proof of equal or smaller learning computation.

## Scope and budget boundary

This account covers Stage 6A only; it does not relabel prior Stage 5C training as new expenditure or new evidence. The proposed Stage 6B 144 trajectories are unexecuted and have no measured runtime here. Any approved new stage must profile and pass its own complete budget gate before reporting.
