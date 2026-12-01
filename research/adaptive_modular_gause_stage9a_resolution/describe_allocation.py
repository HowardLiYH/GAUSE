"""Descriptive allocation/exposure audit of existing traces; no new fitting or tests."""
import gzip,json
from collections import Counter
from pathlib import Path
import numpy as np
from data import ROOT,MATRIX

def main():
    rows=[]
    for config in MATRIX:
        runs=[json.loads(p.read_text()) for p in (ROOT/'results/reporting').glob('*.json') if p.name.startswith(config['id'].replace('+','p')+'_o')]
        learn=Counter();serve=Counter();changes=np.zeros(4,dtype=int);exposure=np.zeros(4,dtype=int);switches=0
        for r in runs:
            stem=f"{r['config'].replace('+','p')}_o{r['order']}_i{r['initialization']}_lr{r['lr']:g}"
            with gzip.open(ROOT/'results/reporting'/(stem+'.jsonl.gz'),'rt') as f:
                for line in f:
                    s=json.loads(line)
                    if s['step']>=32:learn[s['learning']]+=len(s['ids']);serve[s['served']]+=len(s['ids']);switches+=s['route_switch']
            changes+=r['actual_changed_batches'];exposure+=r['batch_opportunities']
        rows.append(dict(config=config['id'],postprefix_learning_examples_by_path=dict(learn),postprefix_serving_examples_by_path=dict(serve),
                         postprefix_learning_switches=switches,total_batch_opportunities_by_module=exposure.tolist(),total_changed_batches_by_module=changes.tolist(),
                         padding='arrays reserve four slots; nonexistent module indices are not experts',interpretation='descriptive only; no semantic-specialization or causal attribution test'))
    (ROOT/'analysis/allocation.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:
        if r['config'].startswith(('C_','F_')):print(json.dumps(r),flush=True)

if __name__=='__main__':main()
