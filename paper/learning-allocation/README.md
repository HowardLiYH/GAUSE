# Learning Allocation: editorial revision 2

**Yuhao Li · 1 December 2026 · Technical report / author-review draft**

[Paper PDF](output/pdf/learning-allocation-paper.pdf) · [One-page brief](output/pdf/learning-allocation-brief.pdf) · [Project page](https://HowardLiYH.github.io/learning-allocation/)

This revision adds authorship, foregrounds the two allocation observations, moves historical mechanism details to the appendix and removes audit tags from the narrative. The complete CLEAR tables, statistical conclusions, limitations and scientific evidence are unchanged. No new experiments were conducted.

The [original Stage 9B manuscript](../../research/adaptive_modular_gause_stage9b/MANUSCRIPT.md), PDF and build system remain unchanged. [Traceability](TRACEABILITY.md) retains the original tagged paragraphs; [the claim matrix](../../research/adaptive_modular_gause_stage9b/CLAIM_EVIDENCE.md) contains exact pinned scientific sources. This manuscript is a public technical report, not an accepted or externally peer-reviewed paper.

## Portable build

Requires Python 3.11+, Pandoc with citeproc and XeLaTeX (TeX Live, including TeX Gyre fonts).

```sh
python3 tools/publication/build_manuscript.py
```

Run from the repository root. This command only builds documents. For a small, dependency-free inspection of the key saved summaries, use the [lightweight package](../../lightweight/README.md). Full experimental reproduction remains governed by the historical pinned environments.
