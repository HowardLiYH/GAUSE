"""Independent consistency/preservation checks; uses only archived states."""
from .common import *
from collections import Counter,defaultdict


def main():
    historical=read(HERE/'configs/historical_files.json');changed=[]
    for name,digest in historical['files'].items():
        if sha(ROOT/name)!=digest:changed.append(name)
    assert set(changed)<= {'README.md'},changed
    assert sha(HERE/'archive/README-at-5e44e0c.md')==historical['files']['README.md']
    lock=read(HERE/'configs/analysis_lock.json')
    for name,digest in lock['files'].items():assert sha(ROOT/name)==digest,name
    counts=Counter();legacy=Counter();ties=Counter();work=Counter()
    for stage in STAGES:
        folder,items=runs(stage)
        hashes=read(BASE/stage/'input_hashes.json')
        for name,digest in hashes.items():assert sha(ROOT/name)==digest
        for row in items:
            _,trace,events,_=load_checkpoint(folder/'runs'/row['run_id']/'checkpoint.npz')
            events=events if isinstance(events,list) else events['evaluations']
            ident=row['identity'];s=old.n.Stream(ident['environment']['seed'],ident['condition']=='changed',old.CFG)
            zero=np.mean(s.ey*s.ey,axis=1)
            snaps=snapshots(events)
            # Independently recompute first and final saved evaluator matrices.
            for e in (snaps[0],snaps[-1]):
                matrix=np.array([[np.mean((old.n.forward(np.asarray(th),s.ez[q],MASK)-s.ey[q])**2) for q in range(5)] for th in e['theta']])
                np.testing.assert_allclose(matrix,e['matrix'],rtol=1e-10,atol=1e-12)
                work['evaluator_forward_examples']+=10*len(s.ey[0])
                counts['independently_recomputed_matrices']+=1
            for e in snaps:
                t=e['t'];ema=trace['ema'][t-1]
                for target in capabilities(s,t):
                    task=target if target<4 else 0
                    tie=np.flatnonzero(ema[:,task]==ema[:,task].min())
                    ties['known_capability_records']+=1;ties['tied']+=len(tie)>1
                    if len(tie)==1:assert e['servers'][task]==e['identities'][int(tie[0])]
            if stage=='stage2':
                for e in events:
                    if e['t']<400:continue
                    for task,target in enumerate(e['targets']):
                        if task==e['regime'] or e['protection'][task]<0:continue
                        loss=np.array(e['matrix'])[:,target]
                        legacy['records']+=1
                        if np.ptp(loss)<=.05*zero[target]:
                            legacy['similar']+=1
                            for frac in FRACTIONS:legacy['similar_adequate_'+str(frac)]+=int(np.all(loss<=frac*zero[target]))
            counts[stage+'_runs']+=1
        for table in ('capabilities','verification','opportunities','episodes'):
            with gzip.open(BASE/stage/(table+'.csv.gz'),'rt') as f:
                n=sum(1 for _ in csv.DictReader(f))
            assert n==read(BASE/stage/'summary.json')['rows'][table]
    assert ties['tied']==0, 'General reliable retrieval must include all adequate tie winners; correct the metric before reporting ties.'
    assert legacy['records']==19872 and legacy['similar']==143
    # Check summary numbers independently from raw records, including zero cells.
    summaries=read(BASE/'aggregate.json')
    for stage in STAGES:
        found=defaultdict(Counter)
        with gzip.open(BASE/stage/'capabilities.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                if r['system']!='matching' or r['rule'] not in ('sgd','agem') or r['inactive']!='True' or r['current_version']!='True':continue
                k=(r['rule'],r['condition'],r['threshold']);found[k]['records']+=1
                found[k]['both_adequate']+=int(r['adequate_count'])==2
                found[k]['any_adequate']+=int(r['adequate_count'])>0
        for row in summaries['capability']:
            if row['stage']!=stage:continue
            c=found[(row['rule'],row['condition'],row['threshold'])]
            for field in ('records','both_adequate','any_adequate'):assert c[field]==row[field]
        found=defaultdict(Counter)
        with gzip.open(BASE/stage/'opportunities.csv.gz','rt') as f:
            for r in csv.DictReader(f):
                k=(r['rule'],r['condition'],r['threshold'],r['capacity'])
                found[k]['obligations']+=1
                both=r['incumbent_adequate']=='True' and r['alternate_adequate']=='True'
                relief=float(r['release_descent_gain'])>=.01
                qualified=both and r['relative_acceptable']=='True' and relief
                actual=qualified and r['receiver_retrievable']=='True'
                assert actual==(r['evaluator_actionable']=='True')
                found[k]['evaluator_actionable']+=actual
                found[k]['absolute_with_relief']+=both and relief
        for row in summaries['opportunities']:
            if row['stage']!=stage:continue
            c=found[(row['rule'],row['condition'],row['threshold'],row['capacity'])]
            for field in ('obligations','evaluator_actionable','absolute_with_relief'):assert c[field]==row[field]
    save(BASE/'verification.json',dict(status='passed',prior_files=len(historical['files']),prior_changed=changed,
        archived_readme_exact=True,analysis_source_lock_matches=True,input_hashes_verified=True,
        counts=counts,work=work,legacy_reproduction=legacy,retrieval_audit=ties,
        new_training_trajectories=0,committed_parameter_updates=0,
        note='Zero EMA ties on every analyzed known capability. Unique-server metric therefore equals realized and all-tie-safe retrieval here; it is not a general definition for ties.'))
    print('Stage 4A verification passed:',dict(counts),dict(legacy),dict(ties),flush=True)


if __name__=='__main__':
    with budget('independent_verification',900):main()
