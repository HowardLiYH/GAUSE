"""Reconstruct all development aggregates, rates and memory/access compliance."""
import gzip,hashlib,json
from pathlib import Path
import numpy as np
from data import ROOT,MATRIX

def main():
    folder=ROOT/'results/development';runs=[json.loads(p.read_text()) for p in folder.glob('*.json')]
    expected={(c['id'],lr,o,i) for c in MATRIX for lr in [.01,.03,.1] for o in [801001,801002] for i in [809001,809002]}
    assert {(r['config'],r['lr'],r['order'],r['initialization']) for r in runs}==expected and len(runs)==204
    tapes={};seen=0
    for r in runs:
        assert r['steps']==68 and r['examples']==1056 and len(r['snapshots'])==4
        assert r['scratch_peak_bytes']<=8388608 and r['persistent_bytes']['manager']<=2097152
        current=[]
        for s in r['snapshots']:
            row=next(x for x in s['buckets'] if x['context']==int(s['episode'][:-1])-1)
            p=row['groups']['primary'];current.append(float(np.mean(np.array(p['errors'][row['served_route']])/p['counts'])))
        row=r['snapshots'][1]['buckets'][0];p=row['groups']['primary'];before=float(np.mean(np.array(p['errors'][row['served_route']])/p['counts']))
        score=.5*np.mean(current)+.5*before
        assert abs(score-r['development_score'])<1e-15
        stem=f"{r['config'].replace('+','p')}_o{r['order']}_i{r['initialization']}_lr{r['lr']:g}"
        trace=folder/(stem+'.jsonl.gz');assert hashlib.sha256(trace.read_bytes()).hexdigest()==r['trace_sha256']
        history=set();tape=[];buffer={};n=0
        with gzip.open(trace,'rt') as f:
            for line in f:
                s=json.loads(line);assert s['step']==n
                assert set(s['replay_ids'])<=set(buffer.values()) and len(s['replay_ids'])<=16
                assert not history.intersection(s['ids']);history.update(s['ids'])
                for image,slot in s['insertions']:buffer[slot]=image
                tape.extend(s['insertions']);n+=1
        key=r['order'],r['initialization'];digest=hashlib.sha256(json.dumps(tape).encode()).hexdigest()
        if key in tapes:assert tapes[key]==digest
        tapes[key]=digest
        assert n==68 and len(history)==1056;seen+=n
    selection=json.loads((ROOT/'results/development_selection.json').read_text())
    means={(c['id'],lr):float(np.mean([r['development_score'] for r in runs if r['config']==c['id'] and r['lr']==lr])) for c in MATRIX for lr in [.01,.03,.1]}
    core={lr:np.mean([means[c['id'],lr] for c in MATRIX if c['rule'] in ('sgd','agem')]) for lr in [.01,.03,.1]};common=min(core,key=lambda lr:(core[lr],lr))
    for c in MATRIX:
        expected_lr=common if c['rule'] in ('sgd','agem') else min([.01,.03,.1],key=lambda lr:(means[c['id'],lr],lr))
        assert selection['selected_rates'][c['id']]==expected_lr
    out=dict(passed=True,trajectories=204,verified_update_records=seen,selection_independently_reconstructed=True,all_replay_ids_in_prior_buffer=True,all_17_common_reservoir_tapes_equal=True,selected_rates=selection['selected_rates'])
    (ROOT/'verification/development.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)

if __name__=='__main__':main()
