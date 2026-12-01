# Verification of the amended intake stop

The [independent check](verification/independent_stop_checks.json) recomputes both full archive hashes, discovers member paths independently, recomputes source overlap using raw metadata identifiers locally, and compares the duplicate files byte for byte. It verifies one duplicate pair and 1,713 shared source groups. It does not import the main audit, run image inference or fit any model.

The [package check](verification/final_checks.json) validates public counts, feature and encoder records, status, resource limits, local links, absence of raw image/array/weight files, scientific source locks and preservation of every previous tracked file. Only the root README is changed; its previous contents are archived exactly. No historical experiment or implementation is edited.

[Source lock](verification/source_lock.json) records SHA-256 hashes of the new scripts and prospective contract documents. Commands executed after the first checker correction also record source hashes in the [CPU ledger](results/resource_ledger.jsonl). The initial extension-assumption checker is separately archived. The [monitor-startup failure](verification/monitor_failure.json) and conservative CPU charge are preserved. These engineering failures are distinct from the independently confirmed data failure.

The final verifier's reported CPU sum precedes its own charge. The ledger is authoritative; [resource totals](results/resource_summary.json) include the final package verification. Both the new ledger and the prior intake ledger are preserved, with a single explicitly identified carry-forward entry to avoid double counting.

No mathematical learner checks, feature-parity tests, extraction preflight, baseline-fidelity tests, development runs, reporting trajectories or inferential tests are represented as passing. They were not reached after the official split gate failed.
