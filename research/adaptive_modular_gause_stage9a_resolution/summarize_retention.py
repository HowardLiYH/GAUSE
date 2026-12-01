"""Descriptive retention/acquisition and subgroup summaries from frozen snapshots."""
import csv,json
from pathlib import Path
import numpy as np
from data import ROOT,MATRIX

def main():
    runs=[json.loads(p.read_text()) for p in (ROOT/'results/reporting').glob('*.json')];curves=[];subgroups=[]
    for r in runs:
        indices={s['episode']:i for i,s in enumerate(r['snapshots'])}
        for b in range(1,11):
            phases={'acquired':indices[f'{b}a'],'before_return':indices[f'{b}b']-1,'after_return':indices[f'{b}b'],'final':19}
            values={}
            for phase,i in phases.items():
                row=next(x for x in r['snapshots'][i]['buckets'] if x['context']==b-1);route=row['served_route'];g=row['groups']['primary']
                values[phase]=g['macro_error'][route]
                for group,metrics in row['groups'].items():
                    subgroups.append(dict(config=r['config'],order=r['order'],initialization=r['initialization'],bucket=b,phase=phase,group=group,
                                          macro=None if metrics['macro_error'] is None else metrics['macro_error'][route],
                                          errors=sum(metrics['errors'][route]),examples=sum(metrics['counts'])))
            curves.append(dict(config=r['config'],order=r['order'],initialization=r['initialization'],bucket=b,**values,
                               forgetting=values['before_return']-values['acquired'],recovery=values['before_return']-values['after_return']))
    with (ROOT/'analysis/retention_curves.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(curves[0]));w.writeheader();w.writerows(curves)
    summary=[]
    for config in MATRIX:
        for group in ['primary','deduplicated','source_represented','source_absent']:
            rows=[r for r in subgroups if r['config']==config['id'] and r['group']==group and r['phase']=='final']
            assert len(rows)==240
            summary.append(dict(config=config['id'],group=group,final_macro_percent=None if any(r['macro'] is None for r in rows) else 100*float(np.mean([r['macro'] for r in rows])),
                                final_example_error_percent=100*sum(r['errors'] for r in rows)/sum(r['examples'] for r in rows),
                                undefined_bucket=10 if group=='source_absent' else None))
    (ROOT/'analysis/subgroup_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    stats=json.loads((ROOT/'analysis/statistics.json').read_text());guards=[]
    for row in stats['tests']:
        gs=[g for g in stats['guards'] if g['comparison']==row['comparison']];worst=max(gs,key=lambda x:x['difference_pp'])
        guards.append(dict(comparison=row['comparison'],failed_guards=sum(not g['passed'] for g in gs),orders_with_failures=len({g['order'] for g in gs if not g['passed']}),worst_harm_pp=worst['difference_pp'],worst_endpoint=worst['endpoint'],worst_order=worst['order']))
    (ROOT/'analysis/guard_summary.json').write_text(json.dumps(guards,indent=2)+'\n')
    print(json.dumps(dict(guard_summary=guards,subgroup_examples=[r for r in summary if r['config'] in ['C_agem','F_agem','linear-ER']])),flush=True)

if __name__=='__main__':main()
