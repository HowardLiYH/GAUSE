"""Read-only publication verification (optional preflight writes runtime metadata)."""
import argparse
import hashlib
import json
import platform
import re
import sys
from urllib.parse import unquote

from .common import ROOT, REPO, save


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_contract():
    prior = json.loads((ROOT/'verification/prior_files.json').read_text())['files']
    for name, expected in prior.items():
        path = ROOT/'archive/README-at-4b174dc.md' if name=='README.md' else REPO/name
        assert digest(path)==expected, name
    lock_files = 0
    for lock_path in (ROOT/'configs/source_lock.json', ROOT.parent/'adaptive_modular_gause_stage6a/configs/stage6b_proposal_lock.json'):
        name=lock_path.name
        for path, expected in json.loads(lock_path.read_text())['files'].items():
            assert digest(REPO/path)==expected, (name,path)
            lock_files += 1
    links = 0
    documents = [REPO/'README.md']+[p for p in ROOT.rglob('*.md') if 'archive' not in p.parts and not p.name.startswith('USER_')]
    for path in documents:
        for target in re.findall(r'\[[^\]\n]*\]\(([^)\n]+)\)', path.read_text()):
            target=target.strip().strip('<>')
            if re.match(r'^[a-zA-Z]+:',target) or target.startswith('#'):
                continue
            target=unquote(target.split('#')[0])
            assert (path.parent/target).exists(), (str(path),target)
            links += 1
    return dict(prior_files_preserved=len(prior), locked_files_checked=lock_files, local_document_links_checked=links)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    checks=check_contract()
    if args.preflight:
        import numpy, scipy, pytest
        save(ROOT/'verification/runtime.json', dict(python=sys.version, platform=platform.platform(),
            machine=platform.machine(), numpy=numpy.__version__, scipy=scipy.__version__, pytest=pytest.__version__,
            numerical_threads=1, workers=1, gpu_used=False))
    else:
        manifest=json.loads((ROOT/'verification/artifact_manifest.json').read_text())
        for name, expected in manifest['files'].items():
            assert digest(REPO/name)==expected, name
        checks['artifact_hashes_checked']=len(manifest['files'])
    print(json.dumps(dict(passed=True, **checks)),flush=True)


if __name__=='__main__':
    main()
