"""Explicit full reproduction entry point; never invoked by Stage 5A analysis."""
import argparse,gzip,json
import numpy as np
from .runner import ROOT,simulate,verify_lock,write_json

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-name',required=True);args=parser.parse_args()
    if not args.output_name.startswith('reproduction_') or '/' in args.output_name or '\\' in args.output_name:
        raise ValueError('Use a new results child named reproduction_NAME')
    out=ROOT/'results'/args.output_name
    if out.exists():raise ValueError('Refusing to overwrite a reproduction')
    verify_lock();cfg=json.loads((ROOT/'configs/protocol.json').read_text());out.mkdir()
    compared=[]
    for env in cfg['environments']:
        for ini in cfg['initializations']:
            for rule in cfg['rules']:
                name=f'e{env}_i{ini}_{rule}';target=out/name;original=ROOT/'results/development'/name
                simulate(env,ini,rule,target)
                with np.load(target/'checkpoints.npz') as a,np.load(original/'checkpoints.npz') as b:
                    assert a.files==b.files
                    for key in a.files:assert np.array_equal(a[key],b[key],equal_nan=True)
                for file in ('trace.jsonl.gz','assessments.jsonl.gz','cached_ledger.jsonl.gz'):
                    with gzip.open(target/file,'rt') as a,gzip.open(original/file,'rt') as b:assert a.read()==b.read()
                assert json.loads((target/'boundaries.json').read_text())==json.loads((original/'boundaries.json').read_text())
                compared.append(name)
    write_json(out/'comparison.json',dict(equal_runs=compared,excluded='Compression headers, timings and process RSS are not numerical outcomes.'))
if __name__=='__main__':main()
