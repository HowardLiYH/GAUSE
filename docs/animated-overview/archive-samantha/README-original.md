# Learning Allocation — animated overview

**Yuhao Li · 2 December 2026 · 58 seconds**

[Watch on the project page](https://howardliyh.github.io/learning-allocation/#video) · [Captioned MP4](../../site/static/media/learning-allocation-animation-captioned.mp4) · [English captions](../../site/static/media/animation-en.vtt) · [Transcript](../../site/static/media/animation-transcript.md)

This presentation replaces the main page's slide overview with a 1920 × 1080, 30 fps animation. It follows an input through sparse prediction, distinguishes prediction from subsequent learning, illustrates batch-union eligibility, and presents two previously reported observations. It does not run experiments or modify scientific results.

## Presentation checklist

- [x] Script and six-scene storyboard restricted to existing supported findings.
- [x] Original 2:42 video, narration transcript, captions, slides and builders preserved.
- [x] Moving routes, expert highlights, batch-union diagram and CLEAR update-map reveal implemented.
- [x] Synthetic narration and sentence-timed English captions prepared.
- [x] Clean and embedded-caption videos rendered and checked.
- [x] Project page checked on desktop and mobile; README links and thumbnail updated.
- [x] Source preservation, media decoding, caption timing and local links checked.
- [x] GitHub main and GitHub Pages published and verified.

## Visual reference and original assets

The user's reference was [Xingyu Dang's Training-Time Testing animation](https://x.com/xingyudang/status/2121024085165531554). Its off-white canvas, restrained blue/orange accents, compact diagrams, moving information and numbered stages informed the visual direction. These scenes, diagrams, script and narration were created specifically for Learning Allocation. No reference footage, audio, logo or source code is included; no endorsement is implied.

The narration uses the installed macOS Samantha voice and is explicitly labeled synthetic. It is not Yuhao Li's recorded voice. The website offers a clean MP4 with default-on, switchable WebVTT captions and a second MP4 with captions embedded in the picture for sharing. Both use identical audio and timing. Caption boundaries match independently measured sentence recordings; there is no guessed word-level alignment. No music competes with the explanation.

## Storyboard and scientific boundaries

| Scene | What moves | What it means |
|---|---|---|
| Question | Four expert cards enter; selected networks highlight | Introduces the research question, not a new method claim |
| Predict, then learn | Input travels through selected experts; feedback appears later | An illustrative causal sequence; exact allocation/protection contracts remain architecture-specific |
| Batch union | Two different pairs populate the four-expert union | A toy example, not an observed trace or a model fitted to the 96.1% measurement |
| Synthetic observation | Illustrative pairs alternate; the aggregate bar fills | **G + A-GEM:** 96.1% mean expert eligibility per batch; not actual parameter change or forgetting |
| CLEAR observation | Twenty episode columns reveal nonzero changes in E0/E1 only | **C:** all 48 trajectories; 12 orders × 2 initializations × 2 update rules on one fixed dataset |
| Takeaway | Separate prediction, change and retention indicators | Useful contributions occurred, but no prospectively specified overall-benefit criterion passed |

The two empirical scenes have different architectures, inputs and feedback contracts. They are not a matched causal comparison. The reason for CLEAR's allocation pattern remains unresolved. The abstract neural glyphs do not depict exact hidden-layer widths or count parameters. Neither module highlighting nor the change animation asserts semantic specialization, useful reuse or retained competence.

### Claim traceability

- **96.1%:** `g_diagnostics`, rule `agem`, `mean_batch_union_opportunity_fraction = 0.9606912878787878` in the preserved [synthetic summary](../../lightweight/data/synthetic_descriptives.json), copied from the [Stage 7B descriptive analysis](../../research/adaptive_modular_gause_stage7b_execution/analysis/report_descriptives.json).
- **48/48 and the update map:** [saved-trace counts and hashes](../../assets/learning-allocation/explainers/clear-update-counts.json), reconstructed previously from 95,664 updates, and the original [CLEAR allocation analysis](../../research/adaptive_modular_gause_stage9a_resolution/analysis/allocation.json). Both SGD and A-GEM have the same nonzero-change pattern in all twenty episodes.
- **Useful contributions, bounded benefit:** the completed [architecture report](../../research/adaptive_modular_gause_stage7a_execution/REPORT.md), [learned-routing report](../../research/adaptive_modular_gause_stage7b_execution/REPORT.md), [CLEAR report](../../research/adaptive_modular_gause_stage9a_resolution/REPORT.md), and [final claim-to-evidence matrix](../../research/adaptive_modular_gause_stage9b/CLAIM_EVIDENCE.md).

## Build

The renderer uses Python, Pillow, macOS `say` (Samantha), the installed Avenir Next font and FFmpeg/ffprobe. Fonts and voice binaries are not redistributed. Exact environment, font, narration and source hashes are recorded in `build.json`; voice or encoder upgrades may change rebuilt bytes.

```sh
python3 tools/publication/build_animation.py --prepare --preview
python3 tools/publication/build_animation.py --render both
python3 tools/publication/verify_animation.py
```

The builder writes only the new animation media and this directory's build records. Scratch narration and scene previews live in `/private/tmp/learning-allocation-animation`. The [script](script.json) and [timeline](timeline.json) remain editable, versioned text. The legacy `build_media.py` still builds the original longer presentation.

## Preservation and publication

The previous README and page HTML are copied byte-for-byte under [archive-715770a5](archive-715770a5/README.md). All other files present at `715770a5028d3692b2598f9def7c4a1a89720c8b`, including scientific sources, raw results, PDFs, earlier videos and verification records, remain unchanged.

GitHub Pages continues to serve the site's contents from `gh-pages`; the full scientific repository is not copied into the deployment. No new research stage or algorithm release is introduced.

[Media and preservation checks](verification.json) · [Browser checks](browser-checks.json) · [Motion checks](motion-checks.json) · [Visual/audio review](visual-audio-review.json) · [Live publication record](publication.json)
