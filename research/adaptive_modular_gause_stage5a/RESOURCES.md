# Resource accounting

One CPU worker, one numerical-library thread; no GPU, cloud server or robot data. The authorized ceiling is **7,200 CPU seconds**.

At delivery, recorded charges total **200.873 CPU seconds**, including a conservative 120-second allowance for routine editing, shell checks and publication. Scientific commands are separately measured by process user+system CPU time, including failed attempts. The final static delivery command's small charge is appended on exit, so [resource_ledger.jsonl](results/resource_ledger.jsonl) is authoritative if it differs from this rounded snapshot.

The 24 development trajectories contain 28,800 committed learning updates. Their enclosing command used 29.565 CPU seconds. The 100-step disjoint profile and bounded unit fixtures were separate. Independent validation additionally resumed ten updates from each of 24 disk checkpoints (240 updates) and used a 16-update evaluator-poison fixture. No extra full development trajectories were run.

| Count across the 24 trajectories | Model-example evaluations / updates |
|---|---:|
| prediction_examples | 921,600 |
| score_pre_examples | 460,800 |
| current_forward_examples | 460,800 |
| current_backward_examples | 460,800 |
| memory_forward_examples | 133,912 |
| memory_backward_examples | 133,912 |
| score_post_examples | 230,400 |
| discovery_examples | 192,000 |
| audit_examples | 24,656 |
| evaluator_examples | 70,778,880 |
| unknown_examples | 4,718,592 |
| commits | 28,800 |

Counters are independently reconstructed from raw records, not estimated from wall time. Discovery and audit require extra forwards even though they do not change learning. Evaluator/unknown-context costs are much larger than observer costs and are explicitly included in runtime and counters. Counts describe model-example forwards/backwards, not a claim of hardware FLOP parity.

The fixed learner payload is 14,336 evidence/manager bytes +3,584 model bytes +62 common engine bytes. Instrumentation counters add 96 bytes. Python/object headers and temporary arrays are separate. The bounded traced profile peaked at 5,758,635 traced Python bytes including the harness; the largest full-trajectory process RSS was 64,978,944 bytes. The independent verifier peaked higher because it holds offline raw records and reconstructed packets; each command's actual peak RSS is recorded in the ledger.

[Memory field layout](../adaptive_modular_gause_stage5a/verification/layout.json) · [Profile measurements](results/profile/memory_profile.json) · [Independent exact counters](verification/experiment_checks.json).

The first pytest attempt, first table builder and first checkpoint verifier failed for documented tooling/serialization reasons. Their nonzero charges and logs are retained. All numerical rules and the development source lock remain unchanged.
