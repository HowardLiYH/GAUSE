# Stage 8 verification and preservation

The package checker uses Python's standard library and Git read-only commands. It hashes existing files, validates documentation links and proposal arithmetic, and checks a few quoted values against already-published JSON/ledger artifacts. **It does not import scientific modules, generate data, compute new gradients, fit a model or rerun an experiment.**

From the repository root:

```sh
python3 research/adaptive_modular_gause_stage8/verify_package.py
```

The result is [verification/checks.json](verification/checks.json). It checks all **19,458 previously tracked files** from commit `33bab60d718979f0643581278595d54e62d3e1d6`: every file except the intentionally updated root README must remain byte-identical; that README is checked against its exact [archive](archive/README-at-33bab60.md). The baseline file list is independently checked against Git. No previous result, algorithm, experimental protocol, source lock or reproduction artifact is edited.

Checks also cover 21 source-linked evidence rows and CSV/JSON agreement, all current package/root README local file links, the proposed sixteen configurations and 384 reporting trajectories, 192 bounded development trajectories, fourteen prediction tests and 3,360 retention guards, model/evidence arithmetic and the twenty-episode recurrence schedule. The historical 103/120 dynamic-path benefit, 78/96 useful contributions, batch-opportunity fraction and CPU ratios are read from the existing Stage 7B descriptive artifact. They are not new independent observations or a reanalysis of its test family.

A ledger check clarifies one old resource snapshot: Stage 5A.1's final append-only total is **351.852721 CPU seconds**, including **202.275735** carried from Stage 5A, so its own charge is **149.576986**. Earlier prose preceded the last delivery check. The evidence matrix reports the final ledger without changing historical files. No grand total is computed across overlapping/cumulative ledgers.

External primary sources are documented with reading scope in [the register](sources/primary_sources.json); upstream implementation entry hashes are not a complete dependency freeze. The independent proposal's feature availability, dataset integrity, baseline fidelity and measured resource gates remain unperformed. No local static check can certify those future empirical conditions.

The new package contains one verification script and documentation/metadata only. Prior scientific tests are **not rerun** because this stage changes no algorithms. Git publication/readback verifies the delivered commit separately. The exact archived README keeps its original relative links for provenance; read it in the original commit for root-relative navigation.

The first static-check invocation stopped because the report linked to its not-yet-created `checks.json`. The checker now writes an explicit `CHECKING` state before validating links and replaces it with `PASS` only after every assertion succeeds. This packaging correction involved no experimental execution or change to evidence.
