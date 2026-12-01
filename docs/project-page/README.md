# Academic project page and editorial package

**Yuhao Li · Learning Allocation · 1 December 2026**

[Published project page](https://HowardLiYH.github.io/learning-allocation/) · [Paper and brief](../../paper/learning-allocation/README.md) · [Video](../../site/static/media/learning-allocation-overview.mp4) · [Lightweight package](../../lightweight/README.md) · [GitHub release](https://github.com/HowardLiYH/learning-allocation/releases/tag/presentation-2026-12)

## Scope

This is a presentation-only update. It does not train learners, change algorithms, reopen research stages or alter any experimental result. The public page uses Yuhao Li's name and GitHub profile only, as requested. Synthetic video narration remains labeled to distinguish it from the author's voice.

The requested editorial improvements guided the revised paper, brief, lightweight release and reproduction entry point. No review rating is presented as an independent endorsement or admissions prediction, and no suggested future project was initiated. [Interview preparation](INTERVIEW_GUIDE.md) provides bounded wording and questions to understand before using this as an application writing sample.

## Deliverables

- [x] Academic page adapted from the requested template, with attribution and pinned source.
- [x] Author name and GitHub profile; no inferred affiliation, email or coauthor.
- [x] Narrative editorial revision 2, retaining all CLEAR tables and conclusions.
- [x] One-page brief and seven-slide presentation.
- [x] Actual H.264/AAC narrated video, sentence-timed English captions and transcript.
- [x] Lightweight inspection ZIP, provenance, hashes and standard-library verification.
- [x] README, citation metadata and research navigation updated.
- [x] Historical scientific files and prior manuscript preserved; six previous navigation documents archived exactly.
- [x] Local visual, browser, download and preservation checks complete.
- [x] GitHub main, GitHub Pages and lightweight release published and verified.

The detailed checks are in [verification/checks.json](verification/checks.json), [browser checks](verification/browser.json) and the [publication record](verification/publication.json). The [preservation map](preservation.json) identifies exact original documents at `8896559`.

## Template and license

The page adapts Eliahu Horwitz's [Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template), commit `d38af1ccae1ce82c3404d2820c4c646afd409f81`. Its hero/publication, video, citation and footer conventions and CSS are retained with research-specific styling. [Source hashes](template-source.json) and [notices](../../site/THIRD_PARTY_NOTICES.md) record provenance. The website adaptation is CC BY-SA 4.0; Bulma retains MIT. Research materials retain their existing license.

## Portable build and preview

For saved-summary inspection only, use Python 3.11+ and `python3 lightweight/verify.py`.

To rebuild presentation assets, install the optional [figure dependencies](../../lightweight/requirements-figures.txt) plus ReportLab, Pandoc/XeLaTeX, Poppler and FFmpeg. Video narration uses macOS `say` with the installed Samantha voice; the script and captions remain portable text. The exact generated media are published for readers on other platforms.

```sh
python3 tools/publication/build_manuscript.py
python3 lightweight/plot.py
python3 tools/publication/build_media.py --video
python3 tools/publication/package_site.py
python3 tools/publication/verify.py
python3 -m http.server 8765 --bind 127.0.0.1 --directory site
```

Open `http://localhost:8765`. If your environment resolves an incompatible Poppler wrapper, set `PDFTOPPM` to a working executable when building media. Website interactions use plain JavaScript; no package install or build service is required. Use the original frozen environments for experimental reproduction, not these presentation dependencies.

## Hosting

The ready-to-serve source lives in `site/` on main. GitHub Pages serves a small dedicated `gh-pages` branch containing only that directory's contents, with `.nojekyll`. The multi-gigabyte experimental archive is not copied into the website deployment. Updates to main do not automatically deploy: after checks, copy `site/` to the existing deployment checkout, commit and push `gh-pages` without force.

The inspection release is an editorial artifact bundle, not a new algorithm release or GAUSE v5. No user analytics, third-party embeds or external web fonts are added.
