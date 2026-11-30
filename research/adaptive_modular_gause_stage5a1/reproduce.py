"""Optional exact offline reconstruction to a new directory; no training."""
import argparse,gzip,json
from . import scan

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-name',required=True);args=parser.parse_args()
    if not args.output_name.startswith('reproduction_') or '/' in args.output_name or '\\' in args.output_name:raise ValueError('Use reproduction_NAME')
    original=scan.ROOT;destination=original/'results'/args.output_name
    if destination.exists():raise ValueError('Refusing existing output')
    # Keep the original locked input/config root; redirect only output paths through a
    # small Path-like adapter, leaving OLD and REPO unchanged.
    class OutputRoot:
        def __truediv__(self,key):
            if key.startswith('results/'):
                return destination/key.removeprefix('results/')
            return original/key
    destination.mkdir();scan.ROOT=OutputRoot();scan.main()
    for name in ('competence.jsonl.gz','matching.jsonl.gz'):
        with gzip.open(original/'results/raw'/name,'rt') as a,gzip.open(destination/'raw'/name,'rt') as b:assert a.read()==b.read()
    (destination/'comparison.json').write_text(json.dumps(dict(exact_decompressed_match=True,new_updates=0))+'\n')
if __name__=='__main__':main()
