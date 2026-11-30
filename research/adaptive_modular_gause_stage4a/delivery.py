"""Seal/check delivery bytes and preservation. Never launches any analysis/training."""
import argparse
import re
from urllib.parse import unquote
from .common import ROOT,HERE,BASE,read,save,sha,charged


def checks():
    hist=read(HERE/'configs/historical_files.json');modified=[]
    for p,digest in hist['files'].items():
        assert (ROOT/p).is_file(),p
        if sha(ROOT/p)!=digest:modified.append(p)
    assert modified==['README.md'],modified
    assert sha(HERE/'archive/README-at-5e44e0c.md')==hist['files']['README.md']
    for p,digest in read(HERE/'configs/analysis_lock.json')['files'].items():assert sha(ROOT/p)==digest,p
    for p,digest in read(HERE/'configs/aggregation_before_figure_revision.json').items():assert sha(HERE/p)==digest,p
    broken=[];links=0
    for p in [ROOT/'README.md',*HERE.glob('*.md')]:
        for target in re.findall(r'\]\(([^\n)]+)\)',p.read_text()):
            if target.startswith(('https:','http:','mailto:','#')):continue
            target=unquote(target.split('#')[0].strip('<>'))
            links+=1
            if not (p.parent/target).exists():broken.append((str(p.relative_to(ROOT)),target))
    assert not broken,broken
    audit=read(BASE/'verification.json');assert audit['status']=='passed'
    assert charged()<7200
    tests=(BASE/'tests_attempt_001.txt').read_text();assert '11 passed' in tests
    return dict(prior_files=len(hist['files']),modified_prior_files=modified,exact_prior_readme_archive=True,
        scientific_source_lock_unchanged=True,aggregation_unchanged_by_figure_revision=True,
        local_links_checked=links,cpu_seconds_charged=charged(),tests_passed=11,
        archived_evaluator_matrices_recomputed=audit['counts']['independently_recomputed_matrices'],
        new_training_trajectories=0,committed_parameter_updates=0,stage4b_started=False)


def main(check):
    result=checks();manifest=HERE/'DELIVERY.json'
    if check:
        for p,digest in read(manifest)['files'].items():assert sha(ROOT/p)==digest,p
        assert read(manifest)['audit']==result
        print('Delivery verified:',result)
    else:
        paths=[ROOT/'README.md',*[p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=manifest]]
        save(manifest,dict(prior_commit=read(HERE/'configs/historical_files.json')['prior_commit'],
            scope='Stage 4A offline package only; no Stage 4B authorization',audit=result,
            files={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)}))
        print('Delivery sealed:',result,'files',len(paths))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true')
    main(parser.parse_args().check)
