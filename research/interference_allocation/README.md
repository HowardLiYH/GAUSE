# Interference-aware population learning allocation: bounded M2 study

This directory contains one conditional, four-arm neural experiment after controlled A training. It preserves all historical GAUSE code/results and replaces affinity-based allocation only inside this isolated investigation. It is not a GAUSE release, an M1–M6 sweep, a world-model experiment, or a proof of novelty.

Start with [REPORT.md](REPORT.md) for the results and recommendation. For the mechanism, read [MATHEMATICS.md](MATHEMATICS.md), especially the distinction between individual improvement and population improvement. The focused [literature assessment](LITERATURE.md) identifies close prior art in interference-aware expert routing.

## Contents

- [Protocol](PROTOCOL.md), [design/source lock](results/design_lock.json), [seed-selection log](results/environment_selection.json), and [pre-reporting lock](results/reporting/start_lock.json).
- [Implementation](core.py), [bounded runner](study.py), [tests](tests/test_allocation.py), [test results](results/tests_final.txt).
- [Preflight](results/preflight/assessment.json), [preflight raw records](results/preflight/runs.jsonl), and [reporting raw records](results/reporting/runs.jsonl).
- [Paired comparisons](results/reporting/paired_comparisons.csv), [locked decisions](results/reporting/decisions.json), [run metrics and costs](results/reporting/run_metrics.csv).
- [Candidate-level estimates](results/reporting/candidate_diagnostics.csv), [allocation choices](results/reporting/choice_diagnostics.csv), [environment-level estimation diagnostics](results/reporting/estimation_by_environment.csv).
- [Analysis code](analyze.py), [statistical audit](audit_statistics.py), [verification code](verify.py), [verification results](results/verification_final.json), and [delivery hashes](DELIVERY_MANIFEST.json).
- [Figures](figures/): PNG previews and PDF versions for sharing.
- Two preserved technical preflight attempts: [attempt 01](results/invalid_attempt_01/) and [attempt 02](results/invalid_attempt_02/). The protocol explains both corrections and budget charges.

Each completed run folder contains the byte-identical branch-start checkpoint, fork/tape references, final checkpoint including the full trace and 54 model-weight evaluations, standalone compressed trace, events, and summary hashes. Cell folders hold the common A prefix, random tapes and worker CPU measurements. The reporting budget ledger accounts for every dispatched cell. CSV candidates/rounds are descriptive observations; the six environments are the paired units of inference.

## Reproduce or inspect

From the repository root, using the existing Python environment (Python 3.12; NumPy, SciPy, Matplotlib, pytest):

```sh
.venv/bin/python -m pytest -c mechlab/pytest.ini -q mechlab/tests research/linear_pilot/tests research/neural_pilot/tests research/assignment_followup/tests research/quality_gate/tests research/interference_allocation/tests
.venv/bin/python -m research.interference_allocation.verify --delivery
.venv/bin/python -m research.interference_allocation.audit_statistics
MPLCONFIGDIR=/tmp/gause-assignment-matplotlib .venv/bin/python -m research.interference_allocation.analyze
```

Verification and analysis read saved results and do not train. Analysis regenerates aggregate CSVs/figures and may change renderer-dependent bytes; delivery verification checks the supplied artifacts exactly. The source lock covers the scientific implementation/protocol/tests and inherited dependencies; the delivery manifest also covers analysis and verification code. The manifest excludes itself and ignored cache files.

The archived study commands were:

```sh
.venv/bin/python -m research.interference_allocation.study lock
.venv/bin/python -m research.interference_allocation.study preflight
.venv/bin/python -m research.interference_allocation.study report
```

These commands validate and reuse completed artifacts in this checkout. To independently rerun, use a separate checkout and a new empty `research/interference_allocation/results` directory after backing up the supplied artifacts; run the new tests with output saved as `results/tests_new.txt` before locking. Do not overwrite the historical record. The fixed archived-attempt charge remains part of the published budget convention. No rerun or follow-up experiment is being initiated by this delivery.

## Interpretation contract

The four arms share 448 parameters, a 128-example assessment-memory allowance, observation streams, causal serving, random tapes, and one committed current-batch update each round. Both preview arms evaluate two candidate gradients after A; matching evaluates one natively. Observer-only gradients/probes are separately counted. Equal committed learning is not equal computation. Assessment memory never supplies replay gradients.

The population objective takes a minimum **after** averaging each learner's task loss. The offline best learner and the actual EMA-selected server are different objects. Independent diagnostic probes are finite estimates and are unavailable to allocation. The privileged reference-U winner is a local diagnostic only, not a trained practical baseline.
