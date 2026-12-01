# Reproduction and verification

**Learning Allocation is a completed research archive.** Choose the specific study and its frozen environment. The root legacy package is not a universal installation for the synthetic architecture studies, CLEAR validation or manuscript build.

[Manuscript](paper/learning-allocation/README.md) · [Full study index](research/README.md) · [Repository guide](docs/REPOSITORY_GUIDE.md)

## Fastest entry point: the lightweight package

[Download the inspection ZIP](https://HowardLiYH.github.io/learning-allocation/downloads/learning-allocation-lightweight.zip) (about 530 KiB), unzip it and run inside its directory:

```sh
python3 verify.py
```

Python 3.11+ and the standard library suffice. This verifies hashes and reproduces displayed arithmetic from saved summaries; it is not a new training run or an independent replication. The [package guide](lightweight/README.md) provides optional pinned figure dependencies and links to the full evidence. [Checksums](site/downloads/SHA256SUMS.txt) cover the published downloads.

The current [editorial manuscript](paper/learning-allocation/README.md) builds portably with `python3 tools/publication/build_manuscript.py` plus Pandoc/XeLaTeX. The historical host-specific build remains preserved for provenance.

## Inspect the findings without running models

- [Claim-to-evidence matrix](research/adaptive_modular_gause_stage9b/CLAIM_EVIDENCE.md): exact commits, source hashes, conditions and limitations.
- [CLEAR statistics](research/adaptive_modular_gause_stage9a_resolution/analysis/statistics.json): all 16 primary comparisons and 3,840 retention guards.
- [CLEAR allocation](research/adaptive_modular_gause_stage9a_resolution/analysis/allocation.json): actual block changes and path counts.
- [Manuscript verification](research/adaptive_modular_gause_stage9b/verification/checks.json): preserved evidence, displayed results and document checks.
- [Rebrand verification](docs/presentation/verification.json): prior navigation/artwork checkpoint.
- [Project-page verification](docs/project-page/verification/checks.json): editorial revision, downloads, source preservation and static links.

These are saved records. Reading them neither retrains models nor changes their decisions.

## Use the correct snapshot

| Snapshot | Commit | Purpose |
|---|---|---|
| Final scientific evidence | `c030fd1febe69e87e31d3a85cf92a84981189884` | Completed CLEAR validation and all earlier evidence |
| Completed manuscript package | `c0b89ad685f168218290ad292a7917e042325b90` | Stage 9B document build and full preservation audit |
| Original GAUSE investigation | `4f1874ab562d8682071f47677a983c168a2057f2` | Historical reassessment and its delivery checks |

Full-snapshot verifiers intentionally include documentation hashes. Current presentation changes can invalidate those older whole-tree checks even when scientific files are unchanged. **Run old verifiers in their pinned checkout; do not replace their expected hashes.** The [presentation preservation record](docs/presentation/preservation.json) archives each revised navigation document.

For example, from an existing clone with full Git history:

```sh
git worktree add --detach ../learning-allocation-manuscript c0b89ad685f168218290ad292a7917e042325b90
cd ../learning-allocation-manuscript
python3 research/adaptive_modular_gause_stage9b/scripts/audit.py
```

The Stage 9B audit reads the original archive (about 5.3 GB) and checks saved artifacts; it does not train or evaluate a learner. It writes only its manuscript verification records. The supplied [document-build guide](research/adaptive_modular_gause_stage9b/REPRODUCE.md) describes Python/Matplotlib, Pandoc, XeLaTeX and PDF visual review. Its recorded build command contains a host-specific Python path; adapt that path when reproducing on another host.

To obtain the repository itself:

```sh
git clone https://github.com/HowardLiYH/learning-allocation.git
cd learning-allocation
```

## Study-specific reproduction

| Study | Reproduction entry point | Environment / evidence boundary |
|---|---|---|
| Original audit and reassessment | [Historical instructions](https://github.com/HowardLiYH/learning-allocation/blob/c0b89ad685f168218290ad292a7917e042325b90/REPRODUCIBILITY.md) | Original Python 3.12 environment and pinned legacy checks |
| Flexible allocation / 5C | [Guide](research/adaptive_modular_gause_stage5c/REPRODUCE.md) | Original and calibration settings remain distinct |
| Capability protection / 6B | [Guide](research/adaptive_modular_gause_stage6b/REPRODUCE.md) | 144-trajectory fixed protection experiment |
| Fine/shared modules / 7A | [Guide](research/adaptive_modular_gause_stage7a_execution/REPRODUCE.md) | Source locks, complete-path gradients, 288 reporting trajectories |
| Learned routing / 7B | [Guide](research/adaptive_modular_gause_stage7b_execution/REPRODUCE.md) | Router verification, resource contracts, 384 reporting trajectories |
| Independent CLEAR / 9A | [Guide](research/adaptive_modular_gause_stage9a_resolution/REPRODUCE.md) | Frozen Python 3.11 numerical environment, feature provenance, all 17 baselines |
| Manuscript / 9B | [Guide](research/adaptive_modular_gause_stage9b/REPRODUCE.md) | Existing-artifact tables and figures; zero learner runs |

For the earlier competence, responsibility and design stages, use the [complete index](research/README.md). Each package preserves its protocol, dependency/source locks, verification and resource accounting. Some reconstruction commands generate samples, recompute updates or overwrite outputs; distinguish those from read-only delivery checks and run reproduction in an isolated checkout/output directory.

## Data and resources

The controlled neural experiments are synthetic. CLEAR is a separate minimally deduplicated recurrence adaptation of real-image data with frozen MoCo features. Released training features remain unchanged; **5,500 test features were generated locally** with the released encoder after the successful feature remedy. Do not call them publisher-provided test features.

Raw images, encoder weights, feature arrays and replay-containing checkpoints remain outside Git. Their manifests, hashes, acquisition instructions and license provenance are in the CLEAR package. The committed prediction arrays are experimental outputs, not redistributable replacements for the source images.

Reported CPU and memory are measurements under each original protocol, not guaranteed timings on another machine. Frozen-encoder pretraining is an inherited cost, not zero. No new training or extraction is needed to read the paper or rebuild its figures from the supplied summaries.

## Current presentation check

From the current repository root:

```sh
python3 tools/publication/verify.py
```

This check validates the academic page, lightweight bundle and preservation against `8896559`, writing only its own presentation check record. It does not invoke experimental runners or rewrite historical checks. Run the preceding rebrand verifier only in its `8896559` snapshot. The completed experimental program remains closed.
