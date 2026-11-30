"""Archive old-file hashes and audit seed-bearing tracked sources before execution."""
import ast, hashlib, json, re, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    files = subprocess.check_output(['git','ls-files','-z'], cwd=REPO).decode().split('\0')[:-1]
    prior = {p: sha(REPO/p) for p in files}
    (ROOT/'verification/prior_files.json').write_text(json.dumps(dict(commit='da90578774a774f6261acf16596d4c6a8527b9e3', files=prior), indent=2)+'\n')
    values=set(); sources={}; all_integers=set()
    def walk(v, key=''):
        if isinstance(v, dict):
            for k,x in v.items(): walk(x, key+'/'+str(k))
        elif isinstance(v,list):
            for x in v: walk(x,key)
        elif type(v) is int and any(t in key.lower() for t in ('seed','init','environment')): values.add(v)
    for name in files:
        p=REPO/name
        if p.suffix not in ('.json','.jsonl','.py','.md','.yaml','.yml','.csv'): continue
        raw=p.read_text(errors='replace')
        # Conservative lexical union also catches undocumented seeds, ranges,
        # headings and IDs; false positives exclude seeds rather than admit reuse.
        all_integers.update(int(x) for x in re.findall(r'(?<![\w.])\d{1,10}(?![\w.])',raw))
        if 'seed' not in raw.lower(): continue
        sources[name]=prior[name]
        try:
            if p.suffix=='.json': walk(json.loads(raw))
            elif p.suffix=='.jsonl':
                for line in raw.splitlines(): walk(json.loads(line))
        except (ValueError,TypeError): pass
    excluded=values|all_integers
    candidates=[]; k=51001
    while len(candidates)<10:
        if k not in excluded: candidates.append(k)
        k+=1
    cfg=dict(environments=candidates[:6], initializations=candidates[6:8],
             profile_environment=candidates[8], profile_initialization=candidates[9],
             seed_selection='first ten integers >=51001 absent from the conservative union of prior tracked numeric literals and structured seed/environment/init values; first6 development, next2 init, last2 profile',
             schedule=[0,1,2,3,4,1,0,2,3,4,0,1], steps_per_visit=100,
             rules=['sgd','agem'], lr=.03, ema_rate=.2, switch_cost=.1, clip_norm=10.,
             noise=.1, width=16, input_dim=12, train_batch=16, scoring_batch=8,
             discovery_batch=4, audit_batch=4, assessment_every=10,
             probe_size=2048, thresholds=[.25,.5,.75], primary_threshold=.5,
             stale_observation_steps=300, stale_model_updates=0, uncertainty_se_multiplier=2.,
             zero_reference_count=64, cpu_limit=7200, max_workers=2, threads_per_worker=1)
    (ROOT/'configs/protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    audit=dict(seed_bearing_files=sources, structured_values=sorted(values),
               conservative_numeric_union=sorted(all_integers), selected=candidates,
               overlap=sorted(set(candidates)&excluded))
    (ROOT/'configs/seed_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(dict(prior_files=len(prior), seed_bearing_files=len(sources), selected=candidates, overlap=audit['overlap'])))
if __name__=='__main__': main()
