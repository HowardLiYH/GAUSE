# Final privileged allocation diagnostic

**Complete.** Twenty-four new trajectories, 96 compatible controls reused, no controls retrained. Fresh privileged assessment improves practical G−D modestly but loses to matching in every paired environment and fails its retention guard. No follow-on algorithm or experiment is authorized.

Read [results and interpretation](REPORT.md), [locked protocol](PROTOCOL.md), and [the complete GAUSE reassessment](../final_reassessment/REPORT.md).

The experiment depends on preserved modules and records elsewhere in this repository. Use the root Python environment and `mechlab/pytest.ini`. The recorded environment is Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1 and Matplotlib 3.11.2 on macOS ARM64. No additional dependencies were installed for this stage.

Verification commands from the repository root:

```sh
.venv/bin/python -m research.privileged_rollout.verify --delivery
.venv/bin/python -m research.privileged_rollout.audit_statistics
.venv/bin/python -m research.final_reassessment.verify
```

The statistical audit rewrites only its identical verification JSON. Full offline numerical reconstruction is available through `python -m research.privileged_rollout.verify`; it regenerates evaluation/assessment samples and candidate calculations but does not launch training trajectories. The reproducible analysis commands are `python -m research.privileged_rollout.analyze` and `python -m research.final_reassessment.offline_analysis`.

The recorded experiment commands were `python -m research.privileged_rollout.study lock` then `python -m research.privileged_rollout.study report`. They are documented for provenance, not instructions to begin another study. Scientific sources and the baseline manifest were locked before reporting; source copies are under `results/source/`. Outcome analysis, verification and reports are covered by delivery hashes.

[Raw run records](results/reporting/runs.jsonl), [comparison tables](results/reporting/paired_comparisons.csv), [decisions](results/reporting/decisions.json), [experiment ledger](results/reporting/manifest.json), [tests](results/tests_final.txt), [verification](results/verification_final.json) and [delivery manifest](DELIVERY_MANIFEST.json) preserve the evidence.
