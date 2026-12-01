import gzip,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def jsonlines(path):
    with gzip.open(path,'rt') as f:
        for line in f:yield json.loads(line)
def gzjson(path,value):
    with gzip.open(path,'wt') as f:json.dump(value,f,allow_nan=False,separators=(',',':'))
def check_lock():
    lock=json.loads((ROOT/'configs/source_lock.json').read_text())
    amendment=ROOT/'configs/post_report_corrections.json'
    changes=json.loads(amendment.read_text())['changes'] if amendment.exists() else {}
    assert set(changes)<=set(lock['files'])
    for path,h in lock['files'].items():
        if path in changes:
            row=changes[path]
            assert sha(REPO/row['original_snapshot'])==h,path
            assert sha(REPO/path)==row['corrected_sha256'],path
        else:assert sha(REPO/path)==h,path
    return lock
