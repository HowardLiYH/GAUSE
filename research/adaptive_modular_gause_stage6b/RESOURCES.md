# Stage 6B resource accounting

**Charged total: 550.322506 CPU-seconds (9.17 CPU-minutes), below the approved 7200-second ceiling.** This includes 370.322506 measured scientific child CPU-seconds and a 180-second allowance for routine inspection, editing, metadata/preservation checks, documentation packaging and Git publication. That allowance is not a claim of measured routine CPU. [Complete ledger](results/resource_ledger.jsonl).

One worker and one numerical thread were used. Peak recorded child RSS was **238,878,720 bytes (227.81 MiB)** on the recorded macOS machine. No GPU or external data service was used. CPU is child user plus system time, not wall time. [Runtime](verification/runtime.json).

| Scientific command | CPU-seconds | Exit code |
|---|---:|---:|
| `.venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage6b/tests research/adaptive_modular_gause_stage6a/tests` | 1.095707 | 1 |
| `.venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage6b/tests research/adaptive_modular_gause_stage6a/tests` | 0.771799 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.runner preflight` | 11.062296 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.preflight` | 2.964090 | 0 |
| `.venv/bin/python -m compileall -q research/adaptive_modular_gause_stage6b` | 0.039518 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.lock` | 2.068375 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.runner reporting` | 265.222430 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.analyze` | 4.422117 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.verify` | 70.276906 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.post_analysis_details` | 0.946310 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.make_report` | 10.894027 | 0 |
| `.venv/bin/python -m research.adaptive_modular_gause_stage6b.make_report --text-only` | 0.558931 | 0 |

The first test attempt failed before reporting because checkpoint scalar fixtures needed zero-dimensional arrays and constant statistical vectors needed explicit zero-variance handling. Its cost and log remain included. The subsequent fourteen tests passed. Plot rendering initially built a temporary font cache; that measured cost is included. The later text-only render changed presentation without rerunning figures or experiments.

## Learning and verification work

| Category | Trajectories or continuations | Committed updates |
|---|---:|---:|
| Fresh reporting factorial | 144 × 1200 | 172800 |
| Development preflight, fixed previously observed seed pair | 6 × 1200 | 7200 |
| Preflight deterministic checkpoint verification | 6 × 100 | 600 |
| Reporting deterministic checkpoint verification | 6 × 100 | 600 |
| Successful neural unit fixtures | Two one-step pairs and one ten-step pair | 24 |
| Total committed steps, including verification repeats | Not independent reporting samples | 181224 |

The failed test attempt raised before its neural fixture commits. Pure QP/statistical tests and all post-analysis computations add CPU but no neural updates. No additional experimental variant was run. Source initialization/probe construction and all legacy evaluator work are charged in the command measurements.

## Mean measured cost and learning work by arm

Each row averages 24 reporting runs. CPU includes the complete runner and research observers; it is not isolated learner latency or an inference-speed benchmark. Historical example counts can differ across learned trajectories because recipients/eligibility can diverge; the contract and same-state sample selection are matched.

| Arm | CPU/run | Historical gradient examples/run | History gradient calls/run | QP calls/run | QP subsets/run |
|---|---:|---:|---:|---:|---:|
| balanced/agem | 1.7402 | 11101.42 | 998.42 | 0 | 0.00 |
| balanced/gem | 2.0048 | 11101.42 | 1585.92 | 1200 | 3373.42 |
| balanced/sgd | 1.6411 | 0.00 | 0.00 | 0 | 0.00 |
| nonempty/agem | 1.8074 | 12934.71 | 915.88 | 0 | 0.00 |
| nonempty/gem | 2.1696 | 12944.08 | 2265.79 | 1200 | 5982.29 |
| nonempty/sgd | 1.6750 | 0.00 | 0.00 | 0 | 0.00 |

Each reporting trajectory has 1200 current-gradient calls on 16 current examples each. A-GEM computes a concatenated history gradient; GEM computes individual capability means on the same selected total history at identical states. The observer separately recomputes these quantities for diagnostic checks. Inherited scoring/discovery/audit/probe channels and their work remain in [per-run resources](analysis/resources.csv.gz). Equal examples do not imply equal computation.

## Retrospective observer work

| Operation | Across 144 reporting trajectories |
|---|---:|
| `aggregate_history_gradient_calls` | 13,810 |
| `aggregate_history_gradient_examples` | 173,292 |
| `current_gradient_calls` | 17,280 |
| `current_gradient_examples` | 276,480 |
| `diagnostic_solver_calls` | 5,760 |
| `diagnostic_solver_subsets` | 22,460 |
| `probe_forward_only_examples` | 336,199,680 |
| `probe_gradient_calls` | 54,720 |
| `probe_gradient_examples` | 112,066,560 |
| `sample_loss_forward_only_examples` | 346,584 |
| `separate_history_gradient_calls` | 27,726 |
| `separate_history_gradient_examples` | 173,292 |

The observer runs on 17,280 actual update events and calculates gradients only for retrospective interpretation. It never inserts evaluation data into memory. Gradient-example counts imply forward and backward calculations in the inherited NumPy routine; separate forward-only loss checks are listed separately. Full hardware FLOPs are not claimed. Independent verification additionally recomputes twenty endpoints and ten statistical tests, validates geometry at all 17,280 states, checks 57,600 recorded GEM step certificates and compares ten reporting QPs with independent SLSQP solutions; preflight adds ten such QP comparisons.

## Persistent and temporary state

The two experts retain 448 float64 parameters (3584 bytes), and the packed evidence/manager retains exactly 14,336 bytes. Existing history/owner/count metadata occupies 62 common-engine bytes plus 96 instrumentation-counter bytes; Python objects and external research records are additional process overhead. No persistent gradient/subspace/importance matrix or new learning-state field is added to snapshots. A selected-expert identifier exists only transiently during projection and is removed before the commit.

At maximum, H has four rows and 224 columns (7168 bytes); its normalized copy adds another 7168 bytes, the 4×4 Gram is 128 bytes and four dual values are 32 bytes. Current/projected vectors, the active-set candidate list, least-squares workspace and observer copies add more temporary memory. `max_solver_known_array_bytes` is a lower-level array account, not total solver peak. Whole-process peak RSS includes Python, numerical libraries, loaded artifacts and observers.

The scalar GEM projection enumerates at most sixteen active subsets, using the unchanged Stage 6A solver. No denominator epsilon, dual margin, Gram ridge, softened constraint or learning-rate change was introduced. A zero direction is counted as an update and as lost progress. Detailed retained energy and zero-direction rates are preserved.

## Gate and stopping boundary

The prospective estimate used twice the slowest of six complete preflight run costs for all 144 runs, plus 1200 CPU-seconds for analysis/verification and costs already charged: about 2011 seconds, below the 7200-second ceiling. The actual total above includes failures and later exploratory descriptive/packaging work. Stage 6A costs are not relabeled as new Stage 6B spending.

Stage 6B is closed. This budget does not authorize more protection experiments or Stage 7A implementation. Stage 7A will require its own approved design, complete parameter/compute/state accounting and resource gate.
