# Stage 5C resource account

**Charged stage total: 522.545 CPU-seconds (8.71 CPU-minutes), within the 7,200 CPU-second ceiling.** This includes the 120-second routine-work/publication allowance. The final mixed-tie regression test is included. All scientific commands completed successfully; there were no failed training attempts or discarded reporting runs.

The authoritative record is [resource_ledger.jsonl](results/resource_ledger.jsonl). The wrapper limits each child to the remaining CPU budget and sets all relevant numerical-library thread counts to one. One sequential worker was used. The 18-run preflight plus six preserved full-trajectory references and checkpoint checks preceded reporting. Its conservative projection was 2,108.697 CPU-seconds including a twofold worst-trajectory multiplier and 1,200-second analysis/verification reserve.

CPU time is not elapsed time. The initial provenance scan took about 1,096 elapsed seconds while consuming only 23.627 CPU-seconds; reporting consumed 316.457 CPU-seconds over 319.645 elapsed seconds. Editing and reasoning time are not CPU training costs. No GPU, cloud server or external dataset was used.

| Command/stage | Charged CPU seconds |
|---|---:|
| Stage 5C routine work allowance | 120.000 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.prepare | 23.627 |
| .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage5c/tests | 0.891 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.runner preflight | 13.697 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.preflight | 6.434 |
| .venv/bin/python -m pytest -o addopts= -q research/adaptive_modular_gause_stage5c/tests | 1.540 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.lock | 0.246 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.runner reporting | 316.457 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.analyze | 21.347 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.verify | 16.012 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.verification.extra_audit | 0.660 |
| .venv/bin/python -m research.adaptive_modular_gause_stage5c.make_report | 0.106 |
| Final mixed-tie regression suite (14 tests) | 1.527 |

## Per-trajectory work

Each original trajectory commits 900 updates; each calibration trajectory commits 1,200. There are 288 original and 144 calibration reporting trajectories: 432,000 committed reporting updates. Shared acquisition prefixes were physically rerun and charged. Earlier-seed tests, preflight and checkpoint replays are additional work charged above.

| Context | Rule | Policy | Mean CPU / trajectory | Assignment calls | Map costs evaluated |
|---|---|---|---:|---:|---:|
| calibration versioned | agem | balanced | 1.3694 | 1100 | 6600 |
| calibration versioned | agem | nonempty | 1.4306 | 1100 | 15400 |
| calibration versioned | agem | unrestricted | 1.4326 | 1100 | 17600 |
| calibration versioned | sgd | balanced | 1.2675 | 1100 | 6600 |
| calibration versioned | sgd | nonempty | 1.3070 | 1100 | 15400 |
| calibration versioned | sgd | unrestricted | 1.3052 | 1100 | 17600 |
| original changed | agem | balanced | 0.4133 | 800 | 4800 |
| original changed | agem | nonempty | 0.4513 | 800 | 11200 |
| original changed | agem | unrestricted | 0.4602 | 800 | 12800 |
| original changed | sgd | balanced | 0.3768 | 800 | 4800 |
| original changed | sgd | nonempty | 0.4094 | 800 | 11200 |
| original changed | sgd | unrestricted | 0.4204 | 800 | 12800 |
| original unchanged | agem | balanced | 0.4128 | 800 | 4800 |
| original unchanged | agem | nonempty | 0.4483 | 800 | 11200 |
| original unchanged | agem | unrestricted | 0.4656 | 800 | 12800 |
| original unchanged | sgd | balanced | 0.3716 | 800 | 4800 |
| original unchanged | sgd | nonempty | 0.4085 | 800 | 11200 |
| original unchanged | sgd | unrestricted | 0.4168 | 800 | 12800 |

Fourteen-map and sixteen-map search use respectively 2.33× and 2.67× the number of objective evaluations of six-map search. This is not the ratio of total runtime. Equal committed updates and matched permitted observations do not imply identical FLOPs: trajectory-dependent A-GEM history sampling changes gradient work. All forwards, backward examples, replay reads and observer counts are retained per run in [resources.csv](analysis/resources.csv). SGD’s original diagnostic historical gradients are observers, not committed updates.

## Learner state versus evaluator artifacts

- Both families: 448 float64 trainable parameters = 3,584 parameter bytes.
- Original: 128 replay examples use 14,336 payload bytes; replay-size counters add 32 bytes. The inherited persistent numeric learner state, including parameters and manager/counter arrays, is 18,840 bytes. Training batches, random tapes and evaluator buffers are separate runtime allocations.
- Calibration: exactly 14,336 packed evidence/manager bytes, including 1,456 bytes of version/assessment/routing metadata. Model parameters add 3,584 bytes; common owner/history manager arrays add 62 bytes; instrumentation counters add 96 bytes. Packed evidence is not a total-process RAM cap.
- Calibration’s additional read-only evaluations at 1 and 5 updates per visit cost 491,520 expert-example evaluations per trajectory. They are recorded outside the unchanged learner counters and cannot enter allocation or serving. Existing boundary/checkpoint/unknown-query evaluations remain counted by the preserved implementation.
- Complete checkpoints, diagnostic curves, cached observer records and compressed traces are evaluator artifacts. They are never replayed into learning except through the historical permitted memory interface. The process RSS includes these runtime/evaluator allocations and Python/NumPy overhead.

The largest measured child-process high-water RSS across metered commands was 262.6 MiB (analysis). Reporting’s high-water RSS was 87.2 MiB. These macOS RSS values are bytes; per-run high-water readings are cumulative process maxima, not isolated per-run incremental memory.

## Remaining work and scope

The remaining documentation, static link checks, artifact manifest, Git staging/commit/push and publication verification are covered by the original 120 CPU-second routine-work allowance. No further scientific execution is planned. Any later reproduction is a new run and must append its own charge; it must not be described as part of these published timings.
