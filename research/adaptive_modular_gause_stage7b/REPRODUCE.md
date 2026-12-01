# Reproduce the saved-state diagnosis and inspect the design

No GPU, cloud service, robot data or new training is needed. The diagnosis consumes only preserved Stage 7A reporting states/probes. Original numerical environment: Python 3.12.14, NumPy 2.3.5, Matplotlib 3.11.2 on macOS arm64, with numerical thread limits set to one by [budget.py](budget.py). The analysis and verifier do not implement the proposed gate or call a learner update.

The [diagnosis lock](configs/diagnosis_lock.json) hashes 796 inputs/source files before the new analysis. The [prior-file manifest](verification/prior_files_sha256.json) covers all 15,318 previously tracked files. The only previous public file changed for publication is the root README, preserved exactly in [the archive](archive/README-at-2ea33c1.md). [Design checks](verification/design_checks.json) verify the diagnosis and static proposal; they do not certify future neural implementation, gradients, continuation or preflight.

From the repository root, inspect or regenerate descriptive summaries/figures and run the independent saved-state/static checks:

```sh
MPLCONFIGDIR=/private/tmp/gause-stage7a-mpl .venv/bin/python -m research.adaptive_modular_gause_stage7b.summarize
.venv/bin/python -m research.adaptive_modular_gause_stage7b.verify_design
```

These commands do not fit a model. Use a separate checkout to preserve the exact released derived bytes. The independent verifier also explicitly reconstructs twelve old C forward predictions, one per original environment, without importing the Stage 7A forward routine or modifying a state. It checks all 3,168 diagnostic records, sixteen aggregate rows, 480 guard decompositions, the proposed matrix and byte layout.

The original diagnosis refuses to overwrite its start marker. To reproduce the entire fixed pass in a **second checkout**, archive only this package's generated outputs and initialize a fresh reproduction ledger:

```python
from pathlib import Path
import json, shutil
p = Path('research/adaptive_modular_gause_stage7b')
a = p / 'released_artifacts'
a.mkdir(exist_ok=False)
for name in ('results', 'analysis', 'figures'):
    (p / name).rename(a / name)
    (p / name).mkdir()
shutil.copytree(p / 'verification', a / 'verification')
(p / 'results/resource_ledger.jsonl').write_text(json.dumps({
    'command': ['design_and_routine_allowance'], 'charged_cpu_seconds': 180
}) + '\n')
```

Then, keeping every Stage 7A input and the frozen diagnostic source unchanged:

```sh
.venv/bin/python -m research.adaptive_modular_gause_stage7b.budget .venv/bin/python -m research.adaptive_modular_gause_stage7b.diagnose
MPLCONFIGDIR=/private/tmp/gause-stage7a-mpl .venv/bin/python -m research.adaptive_modular_gause_stage7b.budget .venv/bin/python -m research.adaptive_modular_gause_stage7b.summarize
.venv/bin/python -m research.adaptive_modular_gause_stage7b.budget .venv/bin/python -m research.adaptive_modular_gause_stage7b.verify_design
```

The fixed diagnosis has a 300-CPU-second subprocess bound and the common ledger has the 7,200-second ceiling. Logs include return codes and measured CPU; do not erase failed attempts. Timing, compressed-file headers and figure metadata can differ by run/platform while numerical diagnostics agree. The release artifact manifest applies to the delivered bytes, not overwritten outputs in a reproduction copy.

`configs/proposal.json` and `configs/memory_layout.json` are **specifications**, not a runnable Stage 7B learner. There is no training reproduction command because training has not been implemented or authorized. Seed exclusions used only old metadata and paths; rejected candidate ranges are retained in [seed_exclusion.json](verification/seed_exclusion.json). No proposed reporting environment was generated.

The [proposed-design source lock](verification/proposal_lock.json) covers the completed protocol and diagnostic/publication scripts. Unlike the diagnosis input lock, it is created after the saved-state diagnosis; it is prospective only with respect to future unapproved Stage 7B training. Summarization and publication checks add no inference family or experimental success claim. The final [publication audit](verification/publication_checks.json) records historical preservation after the public README update.
