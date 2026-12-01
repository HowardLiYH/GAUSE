"""Independent static/provenance and saved-state checks; no new router or training."""
import csv,gzip,hashlib,json,resource,time
from pathlib import Path
import numpy as np
from research.adaptive_modular_gause_stage5a.environment import Environment
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parents[1];OLD=REPO/'research/adaptive_modular_gause_stage7a_execution'
def read(p):return json.loads(p.read_text())
def gz(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    start=time.process_time();proposal=read(ROOT/'configs/proposal.json');layout=read(ROOT/'configs/memory_layout.json')
    assert proposal['status']=='proposed_design_only_no_training_authorized'
    assert not proposal['reporting_environment_generation_authorized']
    assert len(proposal['architectures'])*2*12*2==proposal['reporting_trajectories']==384
    assert len(proposal['primary_comparisons'])*2==8 and 8*12*20==proposal['guard_rows']==1920
    for a,s in proposal['architectures'].items():
        assert 14*sum(s['widths'])==s['expert_parameters']
        assert s['expert_parameters']+s['router_parameters']<=448
        assert 8*(s['expert_parameters']+s['router_parameters'])==layout['model_bytes_by_architecture'][a]
    assert proposal['architectures']['G']['router_parameters']==4*(12+1)==52
    for fields,size in [(layout['capability_fields'],192),(layout['global_fields'],496)]:
        cover=np.zeros(size,dtype=int)
        for f in fields:
            assert np.dtype('<'+f['type']).itemsize*f['count']==f['bytes']
            cover[f['offset']:f['offset']+f['bytes']]+=1
        assert np.all(cover==1)
    assert sum(b['bytes'] for b in layout['blocks'])==14336 and 35+35*4==layout['extended_metadata_bytes']==175
    # All original occupied offsets retain exact definitions, not just total size.
    oldlayout=read(OLD/'configs/memory_layout.json')
    for key in ('capability_fields','global_fields'):
        lookup={f['name']:f for f in layout[key]}
        for f in oldlayout[key]:
            if f['name']!='reserved':assert lookup[f['name']]==f
    seed=read(ROOT/'verification/seed_exclusion.json')
    assert seed['status']=='passed' and not seed['environment_generated'] and not seed['performance_observed']
    assert seed['final_environment_seeds']==proposal['environments'] and seed['final_initialization_seeds']==proposal['initializations']
    prior=read(ROOT/'verification/prior_files_sha256.json');changed=[]
    for n,h in prior.items():
        if sha(REPO/n)!=h:changed.append(n)
    assert changed in ([],['README.md']),changed
    assert sha(ROOT/'archive/README-at-2ea33c1.md')==prior['README.md']
    lock=read(ROOT/'configs/diagnosis_lock.json')
    for n,h in lock['files'].items():assert sha(REPO/n)==h,n
    raw=gz(ROOT/'analysis/input_opportunity.json.gz')
    assert len(raw)==3168 and len({(r['environment'],r['initialization'],r['architecture'],r['rule']) for r in raw})==96
    for r in raw:
        for key in ('noisy','conditional_mean'):
            d=r[key];assert d['oracle']<=d['two_route_oracle']+1e-12<=d['fixed']+1e-12
            assert abs(sum(d['winner_shares'])-1)<1e-12
            assert abs(min(d['route_means'])-d['fixed'])<1e-12
            assert d['dominant_share']==max(d['winner_shares'])
        assert r['noise_selection_excess']>=-1e-12
    # Twelve independent explicit tanh calculations, one per original environment.
    audit=[]
    for e in range(413001,413013):
        r=next(r for r in raw if r['environment']==e and r['initialization']==419001 and r['architecture']=='C' and r['rule']=='agem' and r['visit']==11 and r['updates']==100 and r['capability']==0)
        path=OLD/f'results/reporting/e{e}_i419001_C_agem'
        with np.load(path/'checkpoints.npz') as cp:theta=cp['theta'][np.flatnonzero(cp['times']==1200)[0]].copy()
        z,y=Environment(e).probes(2048)[0];mu=Environment(e).means(z[:,:7])[:,0]
        outputs=[]
        for i in range(4):
            t=theta[i*112:(i+1)*112];w=t[:96].reshape(8,12);b=t[96:104];v=t[104:]
            outputs.append(np.tanh(z@w.T+b)@v)
        pred=np.column_stack([outputs[i]+outputs[j] for i,j in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]])
        err=(pred-mu[:,None])**2
        np.testing.assert_allclose(err.mean(axis=0),r['conditional_mean']['route_means'],atol=2e-12,rtol=0)
        assert abs(err.min(axis=1).mean()-r['conditional_mean']['oracle'])<2e-12
        audit.append(e)
    # Recompute published summary rows through the independent trajectory hierarchy.
    summaries=list(csv.DictReader((ROOT/'analysis/opportunity_summary.csv').open()))
    first={'first_acquisition':lambda r:r['updates']==100 and r['visit']<5 and r['capability']==r['visit'],
           'before_recurrence':lambda r:r['updates']==0 and r['recurrence'],
           'final':lambda r:r['updates']==100 and r['visit']==11,'all_33_states':lambda r:True}
    for s in summaries:
        selected=[r for r in raw if r['architecture']==s['architecture'] and r['rule']==s['rule'] and first[s['phase']](r)]
        for outkey,key in [('fixed_mean','fixed'),('oracle_mean','oracle'),('two_route_mean','two_route_oracle')]:
            env=[]
            for e in range(413001,413013):
                init=[np.mean([r['conditional_mean'][key] for r in selected if r['environment']==e and r['initialization']==i]) for i in (419001,419001+1)]
                env.append(np.mean(init))
            assert abs(np.mean(env)-float(s[outkey]))<1e-12
    decomp=list(csv.DictReader((ROOT/'analysis/guard_decomposition.csv').open()))
    envs={(r['architecture'],r['rule'],r['environment']):r for r in read(OLD/'analysis/environments.json')}
    assert len(decomp)==480
    for r in decomp:
        _,_,ref,rule=r['comparison'].split('_');e=int(r['environment']);key=r['endpoint'];c=envs['C',rule,e];f=envs[ref,rule,e]
        assert abs(float(r['served_difference'])-(c[key]-f[key]))<1e-12
        assert abs(float(r['served_difference'])-float(r['fixed_path_difference'])-float(r['retrieval_gap_difference']))<1e-12
        assert (c[key+'_best']-f[key]<=max(.01,.1*f[key]))==(r['candidate_fixed_oracle_vs_reference_served_pass']=='True')
    output=dict(status='passed',prior_files=len(prior),changed_prior=changed,source_input_lock_files=len(lock['files']),
        diagnostic_records=3168,independent_explicit_forward_checks=len(audit),independent_summary_rows=len(summaries),
        guard_decomposition_rows=480,proposed_reporting_trajectories=384,model_capacity_and_layout_verified=True,
        new_neural_training_steps=0,candidate_router_implemented=False,reporting_environments_generated=False,
        scope='Static proposal and saved-state evidence only; no candidate runtime, gradient or empirical preflight certification',
        cpu_seconds=time.process_time()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (ROOT/'verification/design_checks.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps(output),flush=True)
if __name__=='__main__':main()
