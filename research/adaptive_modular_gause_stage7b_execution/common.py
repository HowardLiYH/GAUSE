"""Paths and immutable approved configuration."""
import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
PROPOSAL=REPO/'research/adaptive_modular_gause_stage7b'
CFG=json.loads((ROOT/'configs/proposal.json').read_text())
LAYOUT=json.loads((ROOT/'configs/memory_layout.json').read_text())
ARCHS=tuple(CFG['architectures'])
RULES=tuple(CFG['rules'])
def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def gzsave(path,data):
    with gzip.open(path,'wt') as f:json.dump(data,f,allow_nan=False)
def gzload(path):
    with gzip.open(path,'rt') as f:return json.load(f)
def lines(path):
    with gzip.open(path,'rt') as f:
        for line in f:yield json.loads(line)
def used_cpu():
    return sum(json.loads(s)['charged_cpu_seconds'] for s in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines())
def check_lock():
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    for name,expected in lock['files'].items():
        if sha(REPO/name)!=expected:raise ValueError('Changed locked source: '+name)
    return lock
