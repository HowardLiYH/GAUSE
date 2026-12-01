import hashlib,json,gzip
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];PRIOR=ROOT.parent/'adaptive_modular_gause_stage5c'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def readlines(p):
    with gzip.open(p,'rt') as f:return [json.loads(x) for x in f]
