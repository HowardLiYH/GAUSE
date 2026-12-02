# Explanatory diagrams and README refresh

**Yuhao Li · Learning Allocation · 1 December 2026**

The approved update adds four visual explanations to the [README](../../README.md) and [academic project page](https://howardliyh.github.io/learning-allocation/): architecture comparison, causal learning round, illustrative batch union and observed CLEAR module updates.

## Completed scope

- [x] Three clearly labeled conceptual diagrams with architecture-specific boundaries.
- [x] Actual-change heatmap reconstructed from all 48 saved CLEAR C trajectories.
- [x] Exact check of 95,664 trace records, original summary counts and trace hashes.
- [x] README typography, navigation, reading order and repository map refreshed.
- [x] Redundant template-credit text reconciled with the actual website license.
- [x] Original README, page HTML and page CSS archived byte-for-byte at `ab7d58fc`.
- [x] Desktop/mobile visual and link checks complete.
- [x] GitHub main and GitHub Pages publication verified.

All experimental source, results, original diagrams, manuscript, video and prior inspection release are preserved. This is a read-only rendering of existing evidence, not a new experiment or a new causal finding.

[Diagram explanations](../../assets/learning-allocation/explainers/README.md) · [Counts and source hashes](../../assets/learning-allocation/explainers/clear-update-counts.json) · [Preservation map](preservation.json)

The page keeps the existing academic template and palette. Dense SVG diagrams provide a keyboard-focusable horizontal viewport on small screens and direct full-size links. Text alternatives and captions preserve the explanation outside the images. The video and PDFs retain their existing versions.

## Build and verify

```sh
python3 tools/publication/build_explainers.py
python3 tools/publication/verify_explainers.py
```

Use the existing presentation NumPy/Matplotlib environment. Neither command runs a learner. The first checks stored traces and regenerates the four figures; the second checks links, source preservation and asset consistency, writing only this update's verification record. Earlier checkpoint records are not rewritten.

[Verification record](verification.json) · [Browser checks](browser-checks.json) · [Visual review](visual-review.json) · [Live publication](publication.json)
