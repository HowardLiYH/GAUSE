# Reproduction and evidence inspection

This is a local CPU study; no GPU, cloud server, robot data or external dataset download is required. Numerical environment: Python 3.12.14, NumPy 2.3.5, SciPy 1.18.1 and Matplotlib 3.11.2 on macOS 15.3.1 arm64. Exact platform and thread-limit information is in [preflight_extras.json](verification/preflight_extras.json). Set all recorded BLAS/OMP/Accelerate thread limits to 1; the budget launcher does this automatically. Library/version or platform changes may prevent bitwise baseline parity and must be reported, not waived.

Run from the repository root with a Python environment containing those packages. Commands below use `.venv/bin/python` as in the original execution.

## Inspect or regenerate analysis from released raw evidence

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.analyze
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.verify
MPLCONFIGDIR=/private/tmp/gause-stage7a-mpl .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.figures
```

These commands do not train a model. The additional read-only interval audit is `python research/adaptive_modular_gause_stage7a_execution/verification/verify_intervals.py`; `python -m research.adaptive_modular_gause_stage7a_execution.make_report` regenerates the report text. Those two publication utilities were added after reporting and are distinguished from the prospectively locked scientific analysis. They regenerate derived tables, verification output and figures from saved artifacts. Use a separate checkout if preserving every derived file's original bytes is important. The source lock validates the implementation/protocol and gate artifacts; the final artifact manifest additionally covers delivered evidence. The original [proposal static audit](../adaptive_modular_gause_stage7a/audit_design.py) is historical: its root-README hash intentionally refers to the proposal commit, so run that check at its own commit rather than against a later public status statement.

## Training reproduction, in a separate copy only

Do not rerun a published trajectory into its existing directory: the runner refuses to overwrite it. Preserve an untouched checkout of the release. In a **second checkout**, use this setup to retain all released artifacts while creating empty output directories:

```python
from pathlib import Path
import shutil, json
p = Path("research/adaptive_modular_gause_stage7a_execution")
archive = p / "released_artifacts"
archive.mkdir(exist_ok=False)
for name in ("verification", "configs"):
    shutil.copytree(p / name, archive / name)
for name in ("results", "analysis", "figures"):
    (p / name).rename(archive / name)
    (p / name).mkdir()
(p / "results/resource_ledger.jsonl").write_text(json.dumps({
    "command": ["design_and_routine_allowance"],
    "charged_cpu_seconds": 180,
    "note": "Fresh reproduction: approved conservative design/routine allowance"
}) + "\n")
```

Keep the copied verification manifests and preflight source-lock file available in `verification`. Generated verification files and the timing-specific `configs/source_lock.json` will be replaced only in this second checkout; their release versions remain in `released_artifacts`.
The setup initializes `results/resource_ledger.jsonl` with the same 180-CPU-second design/routine allowance. Do not carry over CPU charges for the original released runs. Run these stages in order, capturing stdout/stderr and charging every scientific command through the budget launcher:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m unittest discover -s research/adaptive_modular_gause_stage7a_execution/tests -v > research/adaptive_modular_gause_stage7a_execution/verification/tests_attempt_03.log 2>&1
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.runner preflight
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.preflight checks
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.verify --preflight
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.preflight gate
MPLCONFIGDIR=/private/tmp/gause-stage7a-mpl .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.lock
.venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.budget .venv/bin/python -m research.adaptive_modular_gause_stage7a_execution.runner reporting
```

Stop on any test, parity, numerical, scratch or CPU-gate failure. Do not change a seed, omit an arm or reduce diagnostics to force a pass. Run the three analysis/verification/figure commands above through the same budget launcher afterward. The runner's reporting entry verifies the source lock and passed gate and permits only one reporting start. Its per-trajectory check reserves 1,200 CPU seconds for analysis before the 7,200 ceiling. Record the live entry estimate including any setup costs since the gate, as in the released [entry check](verification/reporting_entry_check.json).

Preflight uses only environment 51001/init 51008. Reporting seeds, settings and ordering are exactly those in the [approved configuration](configs/proposal.json); its historical `status` field is copied verbatim from the approved proposal, while the subsequent [execution approval](USER_APPROVAL.md) controls authorization. The two initialization streams are paired across all twelve independent reporting environments. No performance-based seed selection occurs.

Raw artifacts include deterministic generator provenance, per-step learning/serving decisions and selected IDs, checkpoints, visit/recovery curves, gradient geometry and read-only protection/removal diagnostics. The same outputs support replay-free inspection of the final report; new training is not needed to audit the primary statistics.
