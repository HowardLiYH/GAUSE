"""Additional read-only audit, written after source lock; no new estimands."""
import csv,hashlib,json
from collections import defaultdict
import numpy as np
from research.adaptive_modular_gause_stage5c.common import ROOT,save

def main():
    prefixes=defaultdict(set);endpoints=defaultdict(list)
    for path in sorted((ROOT/'results/reporting').iterdir()):
        summary=json.loads((path/'summary.json').read_text());i=summary['identity'];family=i['family']
        cpfile='visit_states.npz' if family=='original' else 'checkpoints.npz';idx=0 if family=='original' else 9
        h=hashlib.sha256()
        with np.load(path/cpfile) as cp:
            for k in sorted(cp.files):h.update(k.encode());h.update(np.asarray(cp[k][idx]).tobytes())
        prefixes[family,i['environment'],i['initialization'],i['condition']].add(h.hexdigest())
        if family!='calibration':continue
        boundaries=json.loads((path/'boundaries.json').read_text());table={(b['visit'],b['when']):b for b in boundaries}
        for kind in ('served','best'):
            suffix='' if kind=='served' else '_best'
            # Construct guards directly from preserved boundary records, independent of unified curves.
            def get(v,when,caps):return float(np.mean(np.asarray(table[v,when][kind])[caps]))
            vals={'A0_after_B':get(1,'after',0),'A0_after_A1':get(4,'after',0),'BCD_after_A1':get(4,'after',[1,2,3]),
                'A0_before_return1':get(6,'before',0),'A0_before_return2':get(10,'before',0),'A1_before_return':get(9,'before',4),
                'BCD_before_returns':sum(get(v,'before',c) for v,c in ((5,1),(7,2),(8,3),(11,1)))/4,
                'final_A0':get(11,'after',0),'final_A1':get(11,'after',4),'final_BCD':get(11,'after',[1,2,3])}
            for k,v in vals.items():endpoints[i['environment'],i['rule'],i['policy'],k+suffix].append(v)
    assert len(prefixes)==72 and all(len(x)==1 for x in prefixes.values())
    with (ROOT/'analysis/environment_metrics.csv').open() as f:rows=list(csv.DictReader(f))
    checked=0
    for r in rows:
        if r['family']!='calibration':continue
        for key,values in endpoints.items():
            e,rule,policy,endpoint=key
            if (e,rule,policy)!=(int(r['environment']),r['rule'],r['policy']):continue
            assert len(values)==2 and np.isclose(float(r[endpoint]),sum(values)/2,rtol=0,atol=1e-13);checked+=1
    assert checked==12*6*20
    save(ROOT/'verification/extra_checks.json',dict(passed=True,full_acquisition_state_groups=72,calibration_environment_endpoints_recomputed_from_boundaries=checked,
        scope='Additional independent read-only audit after prospective source lock; no changed outcomes, thresholds or policies.'))
    print(json.dumps(dict(prefix_groups=72,versioned_endpoints=checked,passed=True)))
if __name__=='__main__':main()
