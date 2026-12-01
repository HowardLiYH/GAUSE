# Verification scope

- [Independent amended intake](verification/amended_intake.json): recomputed raw image hashes, deterministic exclusion/partition rules, original-roster source categories, unchanged 5,500 test IDs, canonical sensitivity membership and the exact 32-image selection.
- [Pre-inference source lock](verification/parity_source_lock.json): source/sample/environment dependencies fixed before the single parity run. [Manifest lock](intake/manifest_lock.json): all derived intake files fixed before inference.
- [Saved parity verification](verification/parity_result_checks.json): all 32 decisions recomputed from stored errors, exact sample ordering, five failures, batch-size normalization, resource projection, unchanged source hashes and verbatim earlier ledger. This checks the saved result, not an independent second extraction.
- [Final package verification](verification/final_checks.json): documentation links, source lock, complete evidence preservation, counts, approved boundaries, absence of raw media/weights/features and resource limits.

All 19,543 previously tracked files are preserved except the updated root README, whose original bytes are archived. Earlier source, experiments, split-failure artifacts and ledgers remain unchanged. [Prior file hashes](verification/prior_files_sha256.json).

No parity tolerance passed by averaging across images. The whole parity gate fails if one image fails either test; five failed both. Passing intake verification, a package check or the extraction CPU projection must not be described as passing numerical parity or independent algorithm validation.

[Cumulative resource ledger](results/resource_ledger.jsonl) is authoritative; [final totals](results/resource_summary.json) include final package verification. No extraction, development, preflight or reporting category has been charged because none occurred. The extra subgroup/deduplicated model-evaluation work remains a future preflight obligation, not measured runtime.
