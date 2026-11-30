"""Delivery hashes, excluding the self-referential manifest and Python caches."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[1]
ROOT=HERE.parents[1]
MANIFEST=HERE/'DELIVERY_MANIFEST.json'


def content():
    paths=[p for p in HERE.rglob('*') if p.is_file() and p!=MANIFEST and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts]
    paths.append(ROOT/'README.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    files=content()
    if args.check:
        old=json.loads(MANIFEST.read_text());assert old['files']==files, 'Delivery changed: compare recorded hashes'
        print(f'Verified {len(files)} delivery files.')
    else:
        MANIFEST.write_text(json.dumps(dict(files=files,algorithm='sha256',
            excludes=['DELIVERY_MANIFEST.json','__pycache__','.pytest_cache'],
            note='Git commit is supplied by PUBLICATION.md and the repository; a file cannot hash its own final commit.'),indent=2,sort_keys=True)+'\n')
        print(f'Recorded {len(files)} delivery files.')


if __name__=='__main__':main()
