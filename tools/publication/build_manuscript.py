#!/usr/bin/env python3
"""Build an editorial revision from the preserved manuscript; never run learners."""
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'research/adaptive_modular_gause_stage9b'
NEW = ROOT / 'paper/learning-allocation'


def main():
    source = (OLD / 'MANUSCRIPT.md').read_text()
    text = source.replace("date: 'Author-review draft · 1 December 2026'",
        "author: 'Yuhao Li'\ndate: 'Technical report · Editorial revision 2 · 1 December 2026'")
    # Preserve exact claim tags outside the narrative paper, with paragraph context.
    audit = ['# Editorial revision 2: claim traceability', '',
        'The original tagged manuscript remains unchanged in the Stage 9B archive.',
        'These paragraphs preserve its exact evidence tags. The scientific tables, endpoints and results are unchanged.', '',
        '[Claim matrix](../../research/adaptive_modular_gause_stage9b/CLAIM_EVIDENCE.md) · '
        '[Literature register](../../research/adaptive_modular_gause_stage9b/RELATED_WORK_VERIFICATION.md)', '']
    for paragraph in source.split('\n\n'):
        if re.search(r'\[(?:E|L)\d', paragraph):
            audit.extend([paragraph, ''])
    (NEW / 'TRACEABILITY.md').write_text('\n'.join(audit))
    text = re.sub(r'\s*\[(?:[EL]\d{2}(?:-[EL]\d{2})?)(?:,[EL]\d{2}(?:-[EL]\d{2})?)*\]', '', text)
    start = text.index('## Why concentration and local protection are insufficient evidence')
    end = text.index('## Fine segmentation and mandatory sharing', start)
    historical = text[start:end].replace('## Why concentration and local protection are insufficient evidence',
        '## Historical mechanism studies')
    text = text[:start] + text[end:]
    text = text.replace('# Synthetic mechanism and MoE findings', '# Synthetic findings: sparse prediction and broad learning exposure')
    text = text.replace('# Independent CLEAR validation', '# Independent validation: available capacity and unused learning paths')
    text = text.replace('It trained exclusively through one module pair, leaving two modules unchanged.',
        'All 48 fine-grained reporting trajectories trained exclusively through one module pair, leaving two modules unchanged.')
    text = text.replace('Every C update in every reporting trajectory trains modules 0 and 1;',
        'All 48 C trajectories (24 per update rule) train exclusively through modules 0 and 1;')
    text = text.replace('7A: ', 'Architecture: ').replace('7B: ', 'Learned routing: ')
    text = text.replace('Stage 7A also retains', 'The architecture study also retains')
    text = text.replace('Stage 7A result', 'architecture-study result')
    text = text.replace('frozen Stage 9A result', 'frozen CLEAR result')
    text = text.replace('The experimental program is concluded; the manuscript is submitted for author review, with no superiority, priority or completed-theory claim.',
        'The experimental program is concluded. This technical report presents the supported empirical contribution without a superiority, priority or new-theory claim.')
    text = text.replace('Evidence tags E01-E22 and L01-L16 identify matrix rows recording exact paths and commit URLs, conditions, comparisons, uncertainty, resources, evidence type and limitations.',
        'The companion claim matrix and editorial traceability document retain the original E01-E22 and L01-L16 tags, with exact sources, uncertainty, resources and limitations. Audit identifiers are omitted from the narrative text.')
    text = text.replace('## Exact CLEAR aggregation and stopping rules', historical + '## Exact CLEAR aggregation and stopping rules')
    contact = ('**Author and materials.** Yuhao Li. Public profile: [github.com/HowardLiYH](https://github.com/HowardLiYH). '
        'Project page: [Learning Allocation](https://HowardLiYH.github.io/learning-allocation/). '
        'This is an editorial revision of the preserved Stage 9B technical report, not a new experimental release.\n\n')
    text = text.replace('# Abstract {.unnumbered}', contact + '# Abstract {.unnumbered}')
    (NEW / 'MANUSCRIPT.md').write_text(text)
    metadata = (OLD / 'pdf_metadata.yaml').read_text().replace('Author-review draft}', 'Technical report / v2}')
    # Slightly more compact leading offsets the explicit author/disclosure without shrinking type.
    metadata = metadata.replace('linestretch: 1.06', 'linestretch: 1.00')
    (NEW / 'pdf_metadata.yaml').write_text(metadata)
    out = NEW / 'output/pdf'
    out.mkdir(parents=True, exist_ok=True)
    args = ['pandoc', 'MANUSCRIPT.md', '--standalone', '--citeproc',
        '--metadata-file=pdf_metadata.yaml', '--number-sections']
    subprocess.run(args + ['--to=latex', '-o', 'MANUSCRIPT.tex'], cwd=NEW, check=True)
    subprocess.run(args + ['--pdf-engine=xelatex', '-o', str(out / 'learning-allocation-paper.pdf')], cwd=NEW, check=True)
    shutil.copy2(out / 'learning-allocation-paper.pdf', ROOT / 'site/downloads/learning-allocation-paper.pdf')
    print('Built editorial revision; historical manuscript unchanged.')


if __name__ == '__main__':
    main()
