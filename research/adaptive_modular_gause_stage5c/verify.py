"""Read-only raw-artifact audit and independent result recomputation."""
import csv,gzip,json,math
from collections import defaultdict,Counter
import numpy as np
from scipy import stats
from research.assignment_followup.core import load_checkpoint
from research.adaptive_modular_gause_stage5a.state import Evidence
from research.adaptive_modular_gause_stage5a.environment import SCHEDULE,PARENTS
from .common import ROOT,REPO,sha,save,jsonlines,check_lock
from .allocator import MAPS
from .preflight import original_resume,calibration_resume

def main():
    check_lock();cfg=json.loads((ROOT/'configs/protocol.json').read_text());paths=sorted((ROOT/'results/reporting').iterdir());assert len(paths)==432
    raw={};prefixes=defaultdict(set);hashes=0;steps=0;version_states=0;continuations=0;recorded_cpu=0.
    for path in paths:
        s=json.loads((path/'summary.json').read_text());i=s['identity'];recorded_cpu+=s['cpu_seconds']
        for name,h in s['files'].items():assert sha(path/name)==h,(path,name);hashes+=1
        p=i['policy'];rule=i['rule'];family=i['family'];expected=900 if family=='original' else 1200
        assert s['commits']==s['resources']['commits']==expected and s['parameter_count']==448 and s['finite']
        assert s['memory_payload_bytes']==14336
        assert s['resources']['assignment_calls']==expected-100
        assert s['resources']['map_cost_evaluations']==(expected-100)*len(MAPS[p])
        prefixes[family,i['environment'],i['initialization'],i['condition']].add(s['prefix_digest'])
        if family=='original':
            state,tr,ev,_=load_checkpoint(path/'checkpoint.npz');loss=tr['loss'];owners=tr['declared_map'];winner=tr['winner_id']
            assert state['theta'].shape==(2,224) and state['memory_z'].shape==(4,32,12)
            assert state['t']==900 and np.all(tr['counts'][:,0]==np.arange(1,901))
            for t in range(900):
                ids=tr['sample_ids'][t];ids=ids[ids>=0];assert np.all(ids<t*16)
                assert np.all(tr['sample_tasks'][t][tr['sample_ids'][t]>=0]!=[0,1,2,3,0,1,2,3,0][t//100])
            if i['environment']==cfg['original_environments'][0]['seed'] and i['initialization']==cfg['initializations'][0] and i['condition']=='unchanged':original_resume(path);continuations+=1
        else:
            rr=list(jsonlines(path/'trace.jsonl.gz'));assert len(rr)==1200
            loss=np.array([r['served_loss'] for r in rr]);owners=np.array([r['owner'] for r in rr]);winner=np.array([r['winner'] for r in rr])
            pointers=[0,1,2,3];protection=[-1]*5;history=[];previous=-1
            for t,r in enumerate(rr):
                cap=SCHEDULE[t//100]
                if cap!=previous:
                    if previous>=0:
                        h=history[-50:];count=Counter(h);high=max(count.values());protection[previous]=next(k for k in reversed(h) if count[k]==high)
                    history=[];previous=cap
                pointers[PARENTS[cap]]=cap
                assert r['t']==t+1 and r['capability']==cap and r['pointers']==pointers and r['protection']==protection
                assert all(sid//64<t and sid%64<16 for sid in r['sample_ids'])
                assert all(k!=cap and protection[k]==r['winner'] for k in r['sample_capabilities'])
                if rule=='sgd':assert not r['sample_ids'] and not r['projected']
                assert r['projection_constraint']>=-1e-8
                history.append(r['winner'])
            with np.load(path/'checkpoints.npz') as cp:
                assert cp['theta'].shape==(120,2,224) and cp['evidence'].shape==(120,14336)
                for j,e in enumerate(cp['evidence']):
                    evidence=Evidence(e);evidence.validate();assert int(evidence.g['t'])==(j+1)*10;version_states+=1
                    assert int(cp['counts'][j,-1])==(j+1)*10
            if i['environment']==cfg['calibration_environments'][0] and i['initialization']==cfg['initializations'][0]:calibration_resume(path);continuations+=1
        assert all(tuple(m) in MAPS[p] for m in owners)
        assert np.all(winner[:100]==0)
        parents=np.repeat([0,1,2,3,0,1,2,3,0],100) if family=='original' else np.repeat(PARENTS[np.array(SCHEDULE)],100)
        assert np.array_equal(winner[100:],owners[np.arange(100,expected),parents[100:]])
        key=(family,i['condition'],rule,p,i['environment'],i['initialization'])
        assert key not in raw;raw[key]=float(np.mean(loss[100:]));steps+=expected
        assert raw[key]==s['metrics']['mse_primary']
    assert all(len(v)==1 for v in prefixes.values()) and len(prefixes)==72
    # Independently average initializations and reconstruct all paired primary effects.
    byenv=defaultdict(list)
    for k,v in raw.items():byenv[k[:-1]].append(v)
    assert all(len(v)==2 for v in byenv.values())
    means={k:sum(v)/2 for k,v in byenv.items()}
    comps=json.loads((ROOT/'analysis/comparisons.json').read_text());pvalues=defaultdict(list)
    for idx,c in enumerate(comps):
        environments=cfg['calibration_environments'] if c['family']=='calibration' else [x['seed'] for x in cfg['original_environments']]
        a=np.array([means[c['family'],c['condition'],c['rule'],c['candidate'],e] for e in environments]);b=np.array([means[c['family'],c['condition'],c['rule'],c['reference'],e] for e in environments]);effects=(a-b)/b
        test=stats.ttest_1samp(effects,0);ci=test.confidence_interval(.95)
        assert math.isclose(c['mean'],effects.mean(),abs_tol=1e-13)
        assert np.allclose([c['lower'],c['upper']],[ci.low,ci.high],atol=1e-13,rtol=0)
        assert math.isclose(c['p'],test.pvalue,abs_tol=1e-12)
        assert c['improving_environments']==int(np.sum(effects<0))
        pvalues[c['comparison_family']].append((idx,float(test.pvalue)))
    for vals in pvalues.values():
        running=0
        for rank,(idx,p) in enumerate(sorted(vals,key=lambda x:x[1])):
            running=max(running,min(1.,p*(len(vals)-rank)));assert math.isclose(comps[idx]['holm_p'],running,abs_tol=1e-12)
    with gzip.open(ROOT/'analysis/retention_guards.csv.gz','rt') as f:guards=list(csv.DictReader(f))
    for g in guards:
        a,b,d,tol=map(float,(g['candidate_loss'],g['reference_loss'],g['difference'],g['tolerance']))
        assert math.isclose(a-b,d,abs_tol=1e-12) and tol==max(.01,.1*b)
        assert (g['passed']=='True')==(d<=tol)
    for c in comps:
        gg=[g for g in guards if all(g[k]==c[k] for k in ('family','condition','rule','candidate','reference'))]
        assert len(gg)==12*(6 if c['family']=='original' else 20)
        bad={g['environment'] for g in gg if g['passed']=='False'}
        assert c['retention_failed_environments']==len(bad)
        assert c['joint_success']==(c['mean']<=-.1 and c['upper']<0 and c['holm_p']<.05 and c['improving_environments']>=8 and all(v<0 for v in c['stratum_means'].values()) and not bad)
    prior=json.loads((ROOT/'verification/prior_files.json').read_text())
    # Only the public README may change; its exact previous bytes are archived.
    files=prior.get('files',prior);unchanged=0
    for rel,h in files.items():
        target=ROOT/'archive/README-at-5aa2a58.md' if rel=='README.md' else REPO/rel
        assert sha(target)==h,rel;unchanged+=1
    ledger=[json.loads(line) for line in (ROOT/'results/resource_ledger.jsonl').read_text().splitlines()]
    assert all(r.get('workers',1)<=2 and r.get('numerical_threads',1)==1 for r in ledger)
    assert sum(r['charged_cpu_seconds'] for r in ledger)<7200
    save(ROOT/'verification/final_checks.json',dict(passed=True,reporting_trajectories=len(paths),committed_reporting_updates=steps,raw_file_hashes_verified=hashes,
        common_prefix_groups=len(prefixes),balanced_full_parity_runs=6,preflight_checkpoint_continuations=18,reporting_checkpoint_continuations=continuations,
        packed_version_states_verified=version_states,paired_contrasts_recomputed=len(comps),retention_guard_rows_verified=len(guards),
        prior_files_preserved=unchanged,reporting_cpu_from_run_summaries=recorded_cpu,source_lock_intact=True,unit_tests=13))
    print(json.dumps(dict(verified_runs=len(paths),commits=steps,prior_files=unchanged,passed=True)),flush=True)
if __name__=='__main__':main()
